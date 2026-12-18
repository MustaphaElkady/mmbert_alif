"""Mandatory Stage 2 Matched Controls & Unified Stage 2 Wrapper.

Implements:
1. Control A — Parameter-Matched `Dual-GRU` Head (`DualGRUNERHead`, `DualGRUQAHead`):
   Two parallel BiGRUs with `gru_hidden_dim` automatically matched so total trainable head
   parameters stay within +/-2% of `MultiTimescaleALIFNERHead` / `MultiTimescaleALIFQAHead`.
2. Control B — Static-Threshold `Multi-Timescale LIF` Ablation (`MultiTimescaleLIFNERHead`,
   `MultiTimescaleLIFQAHead`): identical architecture with `gamma = 0` frozen.
3. Parameter parity utilities: `count_trainable_params()` and `assert_param_parity()`.
4. Unified `MmBertStage2Model` supporting `--head_type {linear, dual_gru, multi_lif, multi_alif}`.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.heads.multitimescale_alif_head import (
    MultiTimescaleALIFNERHead,
    MultiTimescaleALIFQAHead,
    binary_focal_loss_with_logits,
)

logger = logging.getLogger(__name__)


def count_trainable_params(module: nn.Module) -> int:
    """Return total number of trainable (`requires_grad=True`) parameters in `module`."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def assert_param_parity(
    alif_head: nn.Module,
    gru_head: nn.Module,
    tol: float = 0.02,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Print and assert strict trainable parameter parity within `+/-tol` (default 2%)."""
    alif_params = count_trainable_params(alif_head)
    gru_params = count_trainable_params(gru_head)
    rel_diff = abs(gru_params - alif_params) / max(1, alif_params)

    report = {
        "alif_trainable_params": alif_params,
        "dual_gru_trainable_params": gru_params,
        "abs_diff": abs(gru_params - alif_params),
        "rel_diff_pct": round(rel_diff * 100.0, 3),
        "tolerance_pct": round(tol * 100.0, 2),
        "within_tolerance": rel_diff <= tol,
    }
    if verbose:
        msg = (
            f"Parameter Parity Check | Multi-ALIF: {alif_params:,} vs Dual-GRU: {gru_params:,} "
            f"| diff={report['rel_diff_pct']:.2f}% (limit +/-{report['tolerance_pct']:.1f}%)"
        )
        logger.info(msg)
        print(msg)

    if rel_diff > tol:
        raise AssertionError(
            f"Parameter parity violated: Dual-GRU ({gru_params:,}) differs from "
            f"Multi-ALIF ({alif_params:,}) by {rel_diff * 100:.2f}% > {tol * 100:.1f}%."
        )
    return report


class DualGRUCore(nn.Module):
    """Two parallel BiGRUs (Control A) with identical fusion & normalization to Multi-ALIF."""

    def __init__(
        self,
        input_dim: int,
        gru_hidden_dim: int,
        fused_dim: int = 384,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.gru_hidden_dim = gru_hidden_dim
        self.fused_dim = fused_dim

        self.input_norm = nn.LayerNorm(input_dim)
        self.fast_gru = nn.GRU(
            input_size=input_dim,
            hidden_size=gru_hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.slow_gru = nn.GRU(
            input_size=input_dim,
            hidden_size=gru_hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        # Concatenate both bidirectional branches: [h_fast, h_slow] -> width 4 * gru_hidden_dim
        concat_dim = 4 * gru_hidden_dim
        self.fusion_norm = nn.LayerNorm(concat_dim)
        self.fusion_proj = nn.Sequential(
            nn.Linear(concat_dim, fused_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(fused_dim),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        x = self.input_norm(hidden_states)
        h_fast, _ = self.fast_gru(x)  # [B, N, 2*H]
        h_slow, _ = self.slow_gru(x)  # [B, N, 2*H]

        if attention_mask is not None:
            mask_f = attention_mask.to(h_fast.dtype).unsqueeze(-1)
            h_fast = h_fast * mask_f
            h_slow = h_slow * mask_f

        fused = self.fusion_proj(self.fusion_norm(torch.cat([h_fast, h_slow], dim=-1)))
        return {
            "fused": fused,
            "h_fast": h_fast,
            "h_slow": h_slow,
        }


class DualGRUNERHead(nn.Module):
    """Parameter-matched non-spiking Dual-GRU control head for Wojood Flat & Nested NER."""

    def __init__(
        self,
        input_dim: int,
        num_labels: int,
        ner_mode: str = "nested",
        gru_hidden_dim: int = 96,
        fused_dim: int = 384,
        dropout: float = 0.1,
        pos_weight: float = 2.0,
        focal_gamma: float = 1.0,
    ) -> None:
        super().__init__()
        self.ner_mode = ner_mode
        self.num_labels = num_labels
        self.focal_gamma = float(focal_gamma)

        self.core = DualGRUCore(
            input_dim=input_dim,
            gru_hidden_dim=gru_hidden_dim,
            fused_dim=fused_dim,
            dropout=dropout,
        )
        self.classifier = nn.Linear(fused_dim, num_labels)
        self.register_buffer(
            "pos_weight_tensor",
            torch.full((num_labels,), float(pos_weight), dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        core_out = self.core(hidden_states, attention_mask=attention_mask)
        logits = self.classifier(core_out["fused"])

        loss = None
        if labels is not None:
            if self.ner_mode == "nested":
                pw = self.pos_weight_tensor.to(device=logits.device, dtype=torch.float32)
                elem_loss = binary_focal_loss_with_logits(
                    logits, labels, pos_weight=pw, focal_gamma=self.focal_gamma
                )
                if loss_mask is not None:
                    mask = loss_mask.float().unsqueeze(-1)
                    denom = mask.sum().clamp_min(1.0) * self.num_labels
                    loss = (elem_loss * mask).sum() / denom
                else:
                    loss = elem_loss.mean()
            else:
                loss = F.cross_entropy(
                    logits.float().view(-1, self.num_labels),
                    labels.long().view(-1),
                    ignore_index=-100,
                )

        return {"loss": loss, "logits": logits}


class DualGRUQAHead(nn.Module):
    """Parameter-matched non-spiking Dual-GRU control head for Extractive QA + NoAns."""

    def __init__(
        self,
        input_dim: int,
        gru_hidden_dim: int = 96,
        fused_dim: int = 384,
        dropout: float = 0.1,
        no_ans_loss_weight: float = 1.0,
        no_ans_pos_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.no_ans_loss_weight = float(no_ans_loss_weight)

        self.core = DualGRUCore(
            input_dim=input_dim,
            gru_hidden_dim=gru_hidden_dim,
            fused_dim=fused_dim,
            dropout=dropout,
        )
        self.qa_outputs = nn.Linear(fused_dim, 2)
        no_ans_in = 2 * gru_hidden_dim + fused_dim
        self.no_ans_head = nn.Sequential(
            nn.LayerNorm(no_ans_in),
            nn.Dropout(dropout),
            nn.Linear(no_ans_in, 1),
        )
        self.register_buffer(
            "no_ans_pos_weight_tensor",
            torch.tensor([float(no_ans_pos_weight)], dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        start_positions: Optional[torch.Tensor] = None,
        end_positions: Optional[torch.Tensor] = None,
        is_impossible: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        core_out = self.core(hidden_states, attention_mask=attention_mask)
        fused = core_out["fused"]
        h_slow = core_out["h_slow"]

        span_logits = self.qa_outputs(fused)
        start_logits, end_logits = span_logits.split(1, dim=-1)
        start_logits = start_logits.squeeze(-1)
        end_logits = end_logits.squeeze(-1)

        if attention_mask is not None:
            masked_slow = h_slow.float().masked_fill(attention_mask.unsqueeze(-1) == 0, -1e4)
            max_slow = masked_slow.max(dim=1).values.to(fused.dtype)
        else:
            max_slow = h_slow.max(dim=1).values

        cls_fused = fused[:, 0, :]
        no_ans_logit = self.no_ans_head(torch.cat([max_slow, cls_fused], dim=-1)).squeeze(-1)

        loss = None
        span_loss = None
        no_ans_loss = None
        if start_positions is not None and end_positions is not None:
            seq_len = start_logits.size(1)
            s_pos = start_positions.clamp(0, seq_len - 1)
            e_pos = end_positions.clamp(0, seq_len - 1)
            span_loss = 0.5 * (
                F.cross_entropy(start_logits.float(), s_pos)
                + F.cross_entropy(end_logits.float(), e_pos)
            )
            loss = span_loss
            if is_impossible is not None:
                no_ans_loss = F.binary_cross_entropy_with_logits(
                    no_ans_logit.float(),
                    is_impossible.float(),
                    pos_weight=self.no_ans_pos_weight_tensor.to(
                        device=no_ans_logit.device, dtype=torch.float32
                    ),
                )
                loss = span_loss + self.no_ans_loss_weight * no_ans_loss

        return {
            "loss": loss,
            "span_loss": span_loss,
            "no_ans_loss": no_ans_loss,
            "start_logits": start_logits,
            "end_logits": end_logits,
            "no_ans_logit": no_ans_logit,
        }


def find_matched_gru_hidden_dim(
    target_params: int,
    input_dim: int,
    fused_dim: int,
    task_type: str = "ner",
    num_labels: int = 42,
) -> int:
    """Analytically/iteratively find `gru_hidden_dim` matching `target_params` within +/-2%."""
    best_h = 4
    best_diff = float("inf")

    for h in range(4, 513):
        # Exact param count for 2 parallel BiGRUs (each 2 directions * 3 gates) + LayerNorm + fusion + head
        gru_params = 2 * 2 * (3 * h * input_dim + 3 * h * h + 6 * h)
        norm_in = 2 * input_dim
        fusion_norm = 2 * (4 * h)
        fusion_proj = (4 * h * fused_dim + fused_dim) + 2 * fused_dim
        if task_type == "ner":
            task_params = fused_dim * num_labels + num_labels
        else:
            no_ans_in = 2 * h + fused_dim
            task_params = (fused_dim * 2 + 2) + (2 * no_ans_in) + (no_ans_in + 1)

        total = gru_params + norm_in + fusion_norm + fusion_proj + task_params
        diff = abs(total - target_params)
        if diff < best_diff:
            best_diff = diff
            best_h = h
        if total > target_params * 1.15:
            break

    return best_h


def build_stage2_ner_head(
    head_type: str,
    input_dim: int,
    num_labels: int,
    ner_mode: str = "nested",
    branch_hidden_dim: int = 192,
    fused_dim: int = 384,
    surrogate_type: str = "atan",
    surrogate_alpha: float = 2.0,
    chunk_size: int = 256,
    dropout: float = 0.1,
    pos_weight: float = 2.0,
    focal_gamma: float = 1.0,
    use_jit: bool = True,
    spike_mode: str = "hard",
    readout_mode: str = "both",
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Factory for Stage 2 NER heads (`linear`, `dual_gru`, `multi_lif`, `multi_alif`)."""
    if head_type == "multi_alif":
        head = MultiTimescaleALIFNERHead(
            input_dim=input_dim,
            num_labels=num_labels,
            ner_mode=ner_mode,
            branch_hidden_dim=branch_hidden_dim,
            fused_dim=fused_dim,
            static_threshold=False,
            surrogate_type=surrogate_type,
            surrogate_alpha=surrogate_alpha,
            chunk_size=chunk_size,
            dropout=dropout,
            pos_weight=pos_weight,
            focal_gamma=focal_gamma,
            use_jit=use_jit,
            spike_mode=spike_mode,
            readout_mode=readout_mode,
        )
        return head, {
            "head_type": head_type,
            "spike_mode": spike_mode,
            "readout_mode": readout_mode,
            "trainable_params": count_trainable_params(head),
        }

    if head_type == "multi_lif":
        head = MultiTimescaleALIFNERHead(
            input_dim=input_dim,
            num_labels=num_labels,
            ner_mode=ner_mode,
            branch_hidden_dim=branch_hidden_dim,
            fused_dim=fused_dim,
            static_threshold=True,
            surrogate_type=surrogate_type,
            surrogate_alpha=surrogate_alpha,
            chunk_size=chunk_size,
            dropout=dropout,
            pos_weight=pos_weight,
            focal_gamma=focal_gamma,
            use_jit=use_jit,
            spike_mode=spike_mode,
            readout_mode=readout_mode,
        )
        return head, {
            "head_type": head_type,
            "spike_mode": spike_mode,
            "readout_mode": readout_mode,
            "trainable_params": count_trainable_params(head),
        }

    if head_type == "dual_gru":
        ref_alif = MultiTimescaleALIFNERHead(
            input_dim=input_dim,
            num_labels=num_labels,
            ner_mode=ner_mode,
            branch_hidden_dim=branch_hidden_dim,
            fused_dim=fused_dim,
            static_threshold=False,
            use_jit=False,
        )
        target_p = count_trainable_params(ref_alif)
        matched_h = find_matched_gru_hidden_dim(
            target_params=target_p,
            input_dim=input_dim,
            fused_dim=fused_dim,
            task_type="ner",
            num_labels=num_labels,
        )
        head = DualGRUNERHead(
            input_dim=input_dim,
            num_labels=num_labels,
            ner_mode=ner_mode,
            gru_hidden_dim=matched_h,
            fused_dim=fused_dim,
            dropout=dropout,
            pos_weight=pos_weight,
            focal_gamma=focal_gamma,
        )
        parity = assert_param_parity(ref_alif, head, tol=0.02, verbose=False)
        return head, {"head_type": head_type, "gru_hidden_dim": matched_h, **parity}

    raise ValueError(f"Unsupported Stage 2 NER head_type '{head_type}'.")


def build_stage2_qa_head(
    head_type: str,
    input_dim: int,
    branch_hidden_dim: int = 192,
    fused_dim: int = 384,
    surrogate_type: str = "atan",
    surrogate_alpha: float = 2.0,
    chunk_size: int = 256,
    dropout: float = 0.1,
    no_ans_loss_weight: float = 1.0,
    no_ans_pos_weight: float = 1.0,
    use_jit: bool = True,
    spike_mode: str = "hard",
    readout_mode: str = "both",
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Factory for Stage 2 QA heads (`dual_gru`, `multi_lif`, `multi_alif`)."""
    if head_type == "multi_alif":
        head = MultiTimescaleALIFQAHead(
            input_dim=input_dim,
            branch_hidden_dim=branch_hidden_dim,
            fused_dim=fused_dim,
            static_threshold=False,
            surrogate_type=surrogate_type,
            surrogate_alpha=surrogate_alpha,
            chunk_size=chunk_size,
            dropout=dropout,
            no_ans_loss_weight=no_ans_loss_weight,
            no_ans_pos_weight=no_ans_pos_weight,
            use_jit=use_jit,
            spike_mode=spike_mode,
            readout_mode=readout_mode,
        )
        return head, {
            "head_type": head_type,
            "spike_mode": spike_mode,
            "readout_mode": readout_mode,
            "trainable_params": count_trainable_params(head),
        }

    if head_type == "multi_lif":
        head = MultiTimescaleALIFQAHead(
            input_dim=input_dim,
            branch_hidden_dim=branch_hidden_dim,
            fused_dim=fused_dim,
            static_threshold=True,
            surrogate_type=surrogate_type,
            surrogate_alpha=surrogate_alpha,
            chunk_size=chunk_size,
            dropout=dropout,
            no_ans_loss_weight=no_ans_loss_weight,
            no_ans_pos_weight=no_ans_pos_weight,
            use_jit=use_jit,
            spike_mode=spike_mode,
            readout_mode=readout_mode,
        )
        return head, {
            "head_type": head_type,
            "spike_mode": spike_mode,
            "readout_mode": readout_mode,
            "trainable_params": count_trainable_params(head),
        }

    if head_type == "dual_gru":
        ref_alif = MultiTimescaleALIFQAHead(
            input_dim=input_dim,
            branch_hidden_dim=branch_hidden_dim,
            fused_dim=fused_dim,
            static_threshold=False,
            use_jit=False,
        )
        target_p = count_trainable_params(ref_alif)
        matched_h = find_matched_gru_hidden_dim(
            target_params=target_p,
            input_dim=input_dim,
            fused_dim=fused_dim,
            task_type="qa",
        )
        head = DualGRUQAHead(
            input_dim=input_dim,
            gru_hidden_dim=matched_h,
            fused_dim=fused_dim,
            dropout=dropout,
            no_ans_loss_weight=no_ans_loss_weight,
            no_ans_pos_weight=no_ans_pos_weight,
        )
        parity = assert_param_parity(ref_alif, head, tol=0.02, verbose=False)
        return head, {"head_type": head_type, "gru_hidden_dim": matched_h, **parity}

    raise ValueError(f"Unsupported Stage 2 QA head_type '{head_type}'.")


class MmBertStage2Model(nn.Module):
    """Unified Stage 2 wrapper pairing `mmbert-base` with any NER or QA head."""

    def __init__(self, backbone: nn.Module, head: nn.Module, task_type: str) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.task_type = task_type  # "ner" or "qa"

    def set_gamma_scale(self, scale: float) -> None:
        if hasattr(self.head, "set_gamma_scale"):
            self.head.set_gamma_scale(scale)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state
        head_out = self.head(hidden_states=hidden_states, attention_mask=attention_mask, **kwargs)
        head_out["last_hidden_state"] = hidden_states
        return head_out
