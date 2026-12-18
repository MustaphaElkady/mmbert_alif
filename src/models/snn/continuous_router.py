"""Matched Continuous Token Router Control (`Top-k MLP / Gumbel-Sigmoid`).

Placed at the exact same `split_layer = 11` with identical `protected_mask`, packed RoPE
gathering, Residual Bypass, and target keep-rate `target_tau`, with trainable parameter
count automatically matched within +/-2% of `BiALIFTokenRouter`.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from src.models.snn.bialif_router import BiALIFTokenRouter, select_and_pack_tokens

logger = logging.getLogger(__name__)


def _count_trainable_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def assert_router_param_parity(
    alif_router: nn.Module,
    mlp_router: nn.Module,
    tol: float = 0.02,
) -> Dict[str, Any]:
    """Assert strict +/-2% trainable parameter parity between Bi-ALIF and Top-k MLP routers."""
    alif_p = _count_trainable_params(alif_router)
    mlp_p = _count_trainable_params(mlp_router)
    rel_diff = abs(mlp_p - alif_p) / max(1, alif_p)
    report = {
        "alif_router_params": alif_p,
        "mlp_router_params": mlp_p,
        "abs_diff": abs(mlp_p - alif_p),
        "rel_diff_pct": round(rel_diff * 100.0, 3),
        "tolerance_pct": round(tol * 100.0, 2),
        "within_tolerance": rel_diff <= tol,
    }
    if rel_diff > tol:
        raise AssertionError(
            f"Router parameter parity violated: Top-k MLP ({mlp_p:,}) vs Bi-ALIF ({alif_p:,}) "
            f"differs by {rel_diff * 100:.2f}% > {tol * 100:.1f}%."
        )
    return report


def find_matched_mlp_hidden_dim(target_params: int, hidden_size: int) -> int:
    """Find `mlp_hidden_dim` for 2-layer MLP router matching `target_params` within +/-2%."""
    best_h = 16
    best_diff = float("inf")
    for h in range(8, 1025):
        # LayerNorm(D) + Linear(D, h) + LayerNorm(h) + Linear(h, h) + Linear(h, 1)
        total = (2 * hidden_size) + (hidden_size * h + h) + (2 * h) + (h * h + h) + (h + 1)
        diff = abs(total - target_params)
        if diff < best_diff:
            best_diff = diff
            best_h = h
        if total > target_params * 1.15:
            break
    return best_h


class TopKMLPRouter(nn.Module):
    """Parameter-matched continuous Top-k MLP / Gumbel-Sigmoid token router control."""

    def __init__(
        self,
        hidden_size: int,
        mlp_hidden_dim: Optional[int] = None,
        ref_router_hidden_dim: int = 128,
        target_tau: float = 0.6,
        lambda_rate: float = 0.5,
        gumbel_noise_std: float = 0.1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.target_tau = float(target_tau)
        self.lambda_rate = float(lambda_rate)
        self.gumbel_noise_std = float(gumbel_noise_std)

        if mlp_hidden_dim is None:
            ref = BiALIFTokenRouter(
                hidden_size=hidden_size,
                router_hidden_dim=ref_router_hidden_dim,
                static_threshold=False,
                use_jit=False,
            )
            mlp_hidden_dim = find_matched_mlp_hidden_dim(_count_trainable_params(ref), hidden_size)

        self.mlp_hidden_dim = int(mlp_hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, self.mlp_hidden_dim)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.mid_norm = nn.LayerNorm(self.mlp_hidden_dim)
        self.fc2 = nn.Linear(self.mlp_hidden_dim, self.mlp_hidden_dim)
        self.act2 = nn.GELU()
        self.score_proj = nn.Linear(self.mlp_hidden_dim, 1)

        self.register_buffer("rate_loss_scale", torch.tensor(1.0, dtype=torch.float32), persistent=False)

    def set_rate_loss_scale(self, scale: float) -> None:
        self.rate_loss_scale.fill_(float(scale))

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        protected_mask: Optional[torch.Tensor] = None,
        target_tau: Optional[float] = None,
        routing_mode: str = "packed",
    ) -> Dict[str, Any]:
        tau = float(self.target_tau if target_tau is None else target_tau)
        x = self.input_norm(hidden_states.float())
        h = self.drop1(self.act1(self.fc1(x)))
        h = self.act2(self.fc2(self.mid_norm(h)))
        scores = self.score_proj(h).squeeze(-1)  # [B, N]

        # Optional Gumbel/logistic noise during training for exploration
        if self.training and self.gumbel_noise_std > 0.0:
            u = torch.rand_like(scores).clamp(1e-5, 1.0 - 1e-5)
            logistic_noise = torch.log(u) - torch.log(1.0 - u)
            scores = scores + self.gumbel_noise_std * logistic_noise

        sel = select_and_pack_tokens(
            scores=scores,
            attention_mask=attention_mask,
            protected_mask=protected_mask,
            target_tau=tau,
            routing_mode=routing_mode,
        )

        valid_mask = (
            attention_mask.bool()
            if attention_mask is not None
            else torch.ones_like(scores, dtype=torch.bool)
        )
        budget_mask = (
            (valid_mask & ~protected_mask.bool()).float()
            if protected_mask is not None
            else valid_mask.float()
        )
        soft_keep_rate = (sel["probs"] * budget_mask).sum() / budget_mask.sum().clamp_min(1.0)
        eff_lambda = self.lambda_rate * float(self.rate_loss_scale.item())
        rate_loss = eff_lambda * (soft_keep_rate - tau).pow(2)

        return {
            **sel,
            "scores": scores,
            "soft_keep_rate": soft_keep_rate,
            "rate_loss": rate_loss,
            "router_firing_rate": sel["empirical_keep_rate"],
            "router_dead_neuron_pct": torch.tensor(0.0, device=scores.device),
        }


def find_matched_bigru_router_hidden_dim(target_params: int, hidden_size: int) -> int:
    """Find `gru_hidden_dim` for a 1-layer Bi-GRU router matching `target_params` within +/-2%."""
    best_h = 8
    best_diff = float("inf")
    for h in range(4, 513):
        # LayerNorm(D) + BiGRU(D, h) + LayerNorm(2h) + Linear(2h, 1)
        gru_p = 2 * (3 * h * hidden_size + 3 * h * h + 6 * h)
        total = (2 * hidden_size) + gru_p + (4 * h) + (2 * h + 1)
        diff = abs(total - target_params)
        if diff < best_diff:
            best_diff = diff
            best_h = h
        if total > target_params * 1.2:
            break
    return best_h


class BiGRURouter(nn.Module):
    """Parameter-matched continuous recurrent Bi-GRU token router control.

    Isolates whether mid-network routing gains come from spiking dynamics (Bi-ALIF / Bi-LIF)
    or purely from continuous bidirectional recurrence over the sequence.
    """

    def __init__(
        self,
        hidden_size: int,
        gru_hidden_dim: Optional[int] = None,
        ref_router_hidden_dim: int = 128,
        target_tau: float = 0.6,
        lambda_rate: float = 0.5,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.target_tau = float(target_tau)
        self.lambda_rate = float(lambda_rate)

        if gru_hidden_dim is None:
            ref = BiALIFTokenRouter(
                hidden_size=hidden_size,
                router_hidden_dim=ref_router_hidden_dim,
                static_threshold=False,
                use_jit=False,
            )
            gru_hidden_dim = find_matched_bigru_router_hidden_dim(_count_trainable_params(ref), hidden_size)

        self.gru_hidden_dim = int(gru_hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_size)
        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=self.gru_hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.score_norm = nn.LayerNorm(2 * self.gru_hidden_dim)
        self.score_proj = nn.Linear(2 * self.gru_hidden_dim, 1)
        self.register_buffer("rate_loss_scale", torch.tensor(1.0, dtype=torch.float32), persistent=False)

    def set_rate_loss_scale(self, scale: float) -> None:
        self.rate_loss_scale.fill_(float(scale))

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        protected_mask: Optional[torch.Tensor] = None,
        target_tau: Optional[float] = None,
        routing_mode: str = "packed",
    ) -> Dict[str, Any]:
        tau = float(self.target_tau if target_tau is None else target_tau)
        x = self.input_norm(hidden_states.float())
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            if attention_mask is not None:
                lengths = attention_mask.long().sum(dim=1).clamp_min(1).cpu()
                packed = nn.utils.rnn.pack_padded_sequence(
                    x, lengths, batch_first=True, enforce_sorted=False
                )
                packed_out, _ = self.gru(packed)
                h, _ = nn.utils.rnn.pad_packed_sequence(
                    packed_out, batch_first=True, total_length=x.size(1)
                )
                h = h * attention_mask.float().unsqueeze(-1)
            else:
                h, _ = self.gru(x)
            scores = self.score_proj(self.score_norm(h)).squeeze(-1)

        sel = select_and_pack_tokens(
            scores=scores,
            attention_mask=attention_mask,
            protected_mask=protected_mask,
            target_tau=tau,
            routing_mode=routing_mode,
        )

        valid_mask = (
            attention_mask.bool()
            if attention_mask is not None
            else torch.ones_like(scores, dtype=torch.bool)
        )
        budget_mask = (
            (valid_mask & ~protected_mask.bool()).float()
            if protected_mask is not None
            else valid_mask.float()
        )
        soft_keep_rate = (sel["probs"] * budget_mask).sum() / budget_mask.sum().clamp_min(1.0)
        eff_lambda = self.lambda_rate * float(self.rate_loss_scale.item())
        rate_loss = eff_lambda * (soft_keep_rate - tau).pow(2)

        return {
            **sel,
            "scores": scores,
            "soft_keep_rate": soft_keep_rate,
            "rate_loss": rate_loss,
            "router_firing_rate": sel["empirical_keep_rate"],
            "router_dead_neuron_pct": torch.tensor(0.0, device=scores.device),
        }
