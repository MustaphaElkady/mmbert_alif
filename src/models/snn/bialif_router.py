"""Stage 3 Mid-Network Bidirectional ALIF Spike-Driven Token Router & Residual Bypass.

Implements:
- `BiALIFTokenRouter`: Sweeps intermediate hidden states `H_mid [B, N, D]` forward and
  backward with FP32-safe Bidirectional ALIF dynamics (or static `Bi-LIF` when
  `static_threshold=True`), emitting routing scores and binary token selections.
- Always preserves `protected_mask` tokens (`[CLS]`, `[SEP]`, and QA question tokens).
- Supports:
  1. Fixed-budget batch packing (`routing_mode="packed"`, Guardrail §3.5): selects exact
     `M = ceil(target_tau * N)` tokens per sample (sorted to preserve temporal order for RoPE)
     with Straight-Through Estimator (STE) gradients.
  2. Dynamic threshold routing (`routing_mode="dynamic"` at `batch_size=1` inference).
  3. Debug soft-mask mode (`routing_mode="soft_mask"`).
- Spike-rate budget loss: `L_rate = lambda_rate * (mean_keep_rate - target_tau)^2`.
- `ResidualBypassModule`: Lightweight LayerNorm + residual skip for pruned tokens (`m_i == 0`).
- `compute_token_adjacency_rate`: Measures spatial clustering vs. dispersion of selected tokens
  to quantify ALIF's refractoriness advantage over `Top-k MLP` and static `Bi-LIF`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from src.models.snn.alif_layers import BidirectionalALIFLayer


def compute_token_adjacency_rate(
    keep_mask: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute fraction of selected tokens whose right neighbor (t + 1) is also selected.

    Lower adjacency rate at the same keep-rate `tau` indicates better spatial dispersion
    (less clumping / redundant burst selection), demonstrating ALIF refractoriness.
    """
    with torch.no_grad():
        km = keep_mask.float()
        if attention_mask is not None:
            km = km * attention_mask.float()
        if km.size(1) <= 1:
            return torch.tensor(0.0, device=km.device)
        adjacent_pairs = (km[:, :-1] * km[:, 1:]).sum()
        total_selected = km[:, :-1].sum().clamp_min(1.0)
        return adjacent_pairs / total_selected


class ResidualBypassModule(nn.Module):
    """Lightweight residual bypass for pruned tokens (`m_i == 0`) around upper layers 12-22."""

    def __init__(self, hidden_size: int, bottleneck_ratio: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        bottleneck = max(16, hidden_size // bottleneck_ratio)
        self.norm = nn.LayerNorm(hidden_size)
        self.proj = nn.Sequential(
            nn.Linear(hidden_size, bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, hidden_size),
        )
        # Initialize last linear near zero so bypass starts as clean identity skip
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + self.proj(self.norm(hidden_states))


def select_and_pack_tokens(
    scores: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    protected_mask: Optional[torch.Tensor],
    target_tau: float,
    routing_mode: str = "packed",
) -> Dict[str, torch.Tensor]:
    """Select tokens under `packed` (fixed-budget STE), `dynamic` (bsz=1), or `soft_mask` mode.

    Args:
        scores: `[B, N]` continuous routing scores (ALIF adaptive margin or MLP logits).
        attention_mask: `[B, N]` (1 for valid tokens, 0 for padding).
        protected_mask: `[B, N]` (1 for tokens that MUST be kept, e.g., `[CLS]`, question).
        target_tau: Target keep ratio in `(0, 1]`.
        routing_mode: `"packed"`, `"dynamic"`, or `"soft_mask"`.

    Returns dict with:
        - `keep_mask`: `[B, N]` binary float mask `{0.0, 1.0}`
        - `probs`: `[B, N]` differentiable sigmoid probabilities
        - `selected_indices`: `[B, M]` sorted original token indices (None in `soft_mask`)
        - `selected_ste_weights`: `[B, M]` STE weights = 1.0 forward, `d(probs)` backward
        - `soft_ste_mask`: `[B, N]` full-sequence STE mask
        - `empirical_keep_rate`: scalar tensor (mean fraction of valid tokens kept)
        - `adjacency_rate`: scalar tensor (spatial clustering rate)
    """
    bsz, seq_len = scores.shape
    device = scores.device
    valid_mask = (
        attention_mask.bool()
        if attention_mask is not None
        else torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
    )
    prot_mask = (
        (protected_mask.bool() & valid_mask)
        if protected_mask is not None
        else torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
    )
    unprot_valid = valid_mask & (~prot_mask)

    probs = torch.sigmoid(scores.float())  # [B, N] in (0, 1)

    # Ranking score: protected tokens get +1e4 so they are ALWAYS selected first; padding gets -1e4
    rank_scores = scores.float().clone()
    rank_scores = rank_scores.masked_fill(prot_mask, 1e4)
    rank_scores = rank_scores.masked_fill(~valid_mask, -1e4)

    def _keep_rate_stats(kf: torch.Tensor) -> Dict[str, torch.Tensor]:
        total_valid = valid_mask.float().sum().clamp_min(1.0)
        unprot_total = unprot_valid.float().sum().clamp_min(1.0)
        ctx_kr = (kf * unprot_valid.float()).sum() / unprot_total
        prot_r = prot_mask.float().sum() / total_valid
        tot_kr = (kf * valid_mask.float()).sum() / total_valid
        return {
            "empirical_keep_rate": tot_kr,
            "total_valid_keep_rate": tot_kr,
            "context_keep_rate": ctx_kr,
            "protected_token_rate": prot_r,
        }

    if routing_mode == "soft_mask":
        hard_mask = ((scores.float() >= 0.0) | prot_mask) & valid_mask
        hard_f = hard_mask.float()
        soft_ste = hard_f.detach() + (probs - probs.detach())
        soft_ste = torch.where(prot_mask, torch.ones_like(soft_ste), soft_ste)
        soft_ste = soft_ste * valid_mask.float()
        adj = compute_token_adjacency_rate(hard_f, valid_mask)
        return {
            "keep_mask": hard_f,
            "probs": probs,
            "selected_indices": None,
            "selected_ste_weights": None,
            "soft_ste_mask": soft_ste,
            "adjacency_rate": adj,
            **_keep_rate_stats(hard_f),
        }

    if routing_mode == "dynamic" and bsz == 1:
        # Dynamic threshold routing at batch_size = 1 (inference)
        dyn_keep = ((scores.float() >= 0.0) | prot_mask) & valid_mask
        if dyn_keep.sum().item() == 0:
            dyn_keep[0, 0] = True
        idx = torch.nonzero(dyn_keep[0], as_tuple=False).squeeze(-1).unsqueeze(0)  # [1, M]
        packed_active_mask = torch.ones_like(idx, dtype=torch.bool)
        per_sample_budget = torch.tensor([idx.size(1)], dtype=torch.long, device=device)
        keep_f = dyn_keep.float()
    else:
        # Strict per-sample context-aware budget packing:
        # B_i = P_i + ceil(tau * (N_i - P_i)), M = max_i B_i
        # Shorter samples keep ONLY their top B_i tokens; excess (M - B_i) slots are masked out
        # in upper attention, STE weights, and residual bypass scatter-merge.
        n_prot_b = prot_mask.sum(dim=1)
        n_unprot_b = unprot_valid.sum(dim=1)
        per_sample_budget = (
            n_prot_b + torch.ceil(float(target_tau) * n_unprot_b.float()).long()
        ).clamp(min=1, max=seq_len)
        budget_m = max(1, int(per_sample_budget.max().item()))
        budget_m = min(seq_len, budget_m)

        # sorted=True returns descending rank order so rank < B_i selects exact per-sample budget
        topk_idx = torch.topk(rank_scores, k=budget_m, dim=1, largest=True, sorted=True).indices
        rank_positions = torch.arange(budget_m, device=device, dtype=torch.long).unsqueeze(0)
        active_by_rank = rank_positions < per_sample_budget.unsqueeze(1)  # [B, M] bool

        # Sort selected indices ascending to preserve original temporal order for RoPE & sliding window
        idx, sort_perm = torch.sort(topk_idx, dim=1)  # [B, M]
        packed_active_mask = torch.gather(active_by_rank, dim=1, index=sort_perm)
        packed_active_mask = packed_active_mask & torch.gather(valid_mask, dim=1, index=idx)

        keep_f = torch.zeros((bsz, seq_len), dtype=torch.float32, device=device)
        keep_f.scatter_(1, idx, packed_active_mask.float())
        keep_f = keep_f * valid_mask.float()

    # Straight-Through Estimator (STE) weights on selected tokens:
    # Active positions: 1.0 forward, grad through probs; Protected: constant 1.0; Excess (> B_i): 0.0
    sel_probs = probs.gather(1, idx)  # [B, M]
    sel_prot = prot_mask.gather(1, idx)
    active_f = packed_active_mask.float()
    sel_ste = active_f + (sel_probs - sel_probs.detach()) * active_f
    sel_ste = torch.where(sel_prot & packed_active_mask, torch.ones_like(sel_ste), sel_ste)
    sel_ste = sel_ste * active_f

    soft_ste = keep_f.detach() + (probs - probs.detach())
    soft_ste = torch.where(prot_mask, torch.ones_like(soft_ste), soft_ste)
    soft_ste = soft_ste * valid_mask.float()

    adj = compute_token_adjacency_rate(keep_f, valid_mask)

    return {
        "keep_mask": keep_f,
        "probs": probs,
        "selected_indices": idx,
        "packed_active_mask": packed_active_mask,
        "per_sample_budget": per_sample_budget,
        "selected_ste_weights": sel_ste,
        "soft_ste_mask": soft_ste,
        "adjacency_rate": adj,
        **_keep_rate_stats(keep_f),
    }


class BiALIFTokenRouter(nn.Module):
    """Bidirectional ALIF (or static Bi-LIF) mid-network spike-driven token router."""

    def __init__(
        self,
        hidden_size: int,
        router_hidden_dim: int = 128,
        beta_init_range: Tuple[float, float] = (0.4, 0.85),
        rho_init: float = 0.85,
        theta_0_init: float = 0.35,
        gamma_init: float = 0.30,
        static_threshold: bool = False,
        surrogate_type: str = "atan",
        surrogate_alpha: float = 2.0,
        chunk_size: int = 64,
        parallel_chunks: bool = True,
        chunk_overlap: int = 16,
        target_tau: float = 0.6,
        lambda_rate: float = 0.5,
        spike_mode: str = "hard",
        readout_mode: str = "both",
        use_jit: bool = True,
    ) -> None:
        super().__init__()
        if readout_mode not in ("both", "spikes_only"):
            raise ValueError(f"Unsupported readout_mode '{readout_mode}'. Use 'both' or 'spikes_only'.")
        self.hidden_size = hidden_size
        self.router_hidden_dim = router_hidden_dim
        self.static_threshold = static_threshold
        self.target_tau = float(target_tau)
        self.lambda_rate = float(lambda_rate)
        self.spike_mode = str(spike_mode)
        self.readout_mode = str(readout_mode)

        self.bi_alif = BidirectionalALIFLayer(
            input_size=hidden_size,
            hidden_size=router_hidden_dim,
            beta_init_range=beta_init_range,
            rho_init=rho_init,
            theta_0_init=theta_0_init,
            gamma_init=gamma_init,
            static_threshold=static_threshold,
            surrogate_type=surrogate_type,
            surrogate_alpha=surrogate_alpha,
            chunk_size=chunk_size,
            parallel_chunks=parallel_chunks,
            chunk_overlap=chunk_overlap,
            spike_mode=spike_mode,
            use_jit=use_jit,
        )

        # Combine bidirectional spikes + adaptive margins [s_fwd, s_bwd, m_fwd, m_bwd] -> scalar score
        feat_dim = 4 * router_hidden_dim
        self.score_norm = nn.LayerNorm(feat_dim)
        self.score_proj = nn.Linear(feat_dim, 1)

        # Runtime warmup multiplier for lambda_rate (annealed during epoch 1)
        self.register_buffer("rate_loss_scale", torch.tensor(1.0, dtype=torch.float32), persistent=False)

    def set_gamma_scale(self, scale: float) -> None:
        self.bi_alif.set_gamma_scale(scale)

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
        alif_out = self.bi_alif(hidden_states, attention_mask=attention_mask)

        # Fuse spikes and adaptive margins (U_t - theta_t) into per-token routing score.
        # In `spikes_only` falsification mode, zero out continuous margins while keeping exact param count.
        margins_feat = torch.zeros_like(alif_out["margins"]) if self.readout_mode == "spikes_only" else alif_out["margins"]
        router_feats = torch.cat([alif_out["spikes"], margins_feat], dim=-1)  # [B, N, 4H]
        scores = self.score_proj(self.score_norm(router_feats.float())).squeeze(-1)  # [B, N]

        sel = select_and_pack_tokens(
            scores=scores,
            attention_mask=attention_mask,
            protected_mask=protected_mask,
            target_tau=tau,
            routing_mode=routing_mode,
        )

        # Spike-rate budget loss over valid unprotected tokens
        valid_mask = (
            attention_mask.bool()
            if attention_mask is not None
            else torch.ones_like(scores, dtype=torch.bool)
        )
        if protected_mask is not None:
            budget_mask = (valid_mask & ~protected_mask.bool()).float()
        else:
            budget_mask = valid_mask.float()

        soft_keep_rate = (sel["probs"] * budget_mask).sum() / budget_mask.sum().clamp_min(1.0)
        eff_lambda = self.lambda_rate * float(self.rate_loss_scale.item())
        rate_loss = eff_lambda * (soft_keep_rate - tau).pow(2)

        return {
            **sel,
            "scores": scores,
            "soft_keep_rate": soft_keep_rate,
            "rate_loss": rate_loss,
            "router_firing_rate": alif_out["firing_rate"],
            "router_dead_neuron_pct": alif_out["dead_neuron_pct"],
        }
