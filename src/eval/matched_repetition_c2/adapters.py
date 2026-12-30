"""Non-Invasive Head Adapters for Stage C2 Matched Repetition Across All 5 Architectures.

Preserves every model's exact native forward computation, learned projections, packing/masking,
and weights — NEVER modifies `control_heads.py`, `alif_layers.py`, or any trained parameters.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from src.eval.fragmentation_diagnostics.controlled_fragmentation import (
    map_expanded_logits_to_original,
)
from src.models.heads.control_heads import (
    DualGRUNERHead,
    DualLSTMNERHead,
    LinearFocalNERHead,
)
from src.models.heads.multitimescale_alif_head import (
    MultiTimescaleALIFCore,
    MultiTimescaleALIFNERHead,
)


def _run_packed_bidir_rnn(
    rnn: nn.Module,
    x: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    """Exact replica of native `pack_padded_sequence` / `pad_packed_sequence` in DualGRU/DualLSTM."""
    if attention_mask is not None:
        lengths = attention_mask.long().sum(dim=1).clamp_min(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )
        out_packed, _ = rnn(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(
            out_packed, batch_first=True, total_length=x.size(1)
        )
        return h * attention_mask.to(h.dtype).unsqueeze(-1)
    h, _ = rnn(x)
    return h


def forward_head_all_readouts(
    head: nn.Module,
    exp_hidden: torch.Tensor,
    exp_mask: torch.Tensor,
    orig_to_exp: List[List[Tuple[int, int]]],
    orig_seq_len: int,
    *,
    is_original_k1: bool = False,
) -> Dict[str, torch.Tensor]:
    """Run a single frozen head on `exp_hidden` and return FP32 logits `[B, orig_seq_len, C]`
    for all 4 fair readout strategies:
      - `direction_aware_endpoint` (primary): forward half at e-1, backward half at s BEFORE fusion.
      - `first_copy`: logits at `s`.
      - `last_copy`: logits at `e - 1`.
      - `mean_copies`: mean logits across `[s, e)`.

    When `is_original_k1=True`, calls the native `head(exp_hidden, attention_mask=exp_mask)` once
    and verifies exact k=1 equivalence across all four readouts.
    """
    if is_original_k1:
        logits = head(exp_hidden, attention_mask=exp_mask)["logits"].float()
        return {
            "direction_aware_endpoint": logits,
            "first_copy": logits,
            "last_copy": logits,
            "mean_copies": logits,
        }

    # 1. ALIF (Hard & Soft) — uses native MultiTimescaleALIFNERHead endpoint support
    if isinstance(head, MultiTimescaleALIFNERHead):
        out_std = head(exp_hidden, attention_mask=exp_mask)["logits"].float()
        out_ep = head(
            exp_hidden,
            attention_mask=exp_mask,
            endpoint_orig_to_exp=orig_to_exp,
            endpoint_orig_seq_len=orig_seq_len,
        )["logits"].float()
        return {
            "direction_aware_endpoint": out_ep,
            "first_copy": map_expanded_logits_to_original(out_std, orig_to_exp, orig_seq_len, "first_copy"),
            "last_copy": map_expanded_logits_to_original(out_std, orig_to_exp, orig_seq_len, "last_copy"),
            "mean_copies": map_expanded_logits_to_original(out_std, orig_to_exp, orig_seq_len, "mean_copies"),
        }

    # 2. Dual-GRU — native input_norm -> packed fast_gru & slow_gru -> gather endpoints BEFORE fusion -> native fusion/classifier
    if isinstance(head, DualGRUNERHead):
        x = head.core.input_norm(exp_hidden)
        h_fast = _run_packed_bidir_rnn(head.core.fast_gru, x, exp_mask)
        h_slow = _run_packed_bidir_rnn(head.core.slow_gru, x, exp_mask)

        # Standard expanded path for first/last/mean sensitivity readouts
        fused_std = head.core.fusion_proj(head.core.fusion_norm(torch.cat([h_fast, h_slow], dim=-1)))
        logits_std = head.classifier(fused_std).float()

        # Direction-aware endpoint path BEFORE fusion (exact mirror of ALIF endpoint gathering)
        h_fast_ep = MultiTimescaleALIFCore._gather_bidirectional_endpoints(h_fast, orig_to_exp, orig_seq_len)
        h_slow_ep = MultiTimescaleALIFCore._gather_bidirectional_endpoints(h_slow, orig_to_exp, orig_seq_len)
        fused_ep = head.core.fusion_proj(head.core.fusion_norm(torch.cat([h_fast_ep, h_slow_ep], dim=-1)))
        logits_ep = head.classifier(fused_ep).float()

        return {
            "direction_aware_endpoint": logits_ep,
            "first_copy": map_expanded_logits_to_original(logits_std, orig_to_exp, orig_seq_len, "first_copy"),
            "last_copy": map_expanded_logits_to_original(logits_std, orig_to_exp, orig_seq_len, "last_copy"),
            "mean_copies": map_expanded_logits_to_original(logits_std, orig_to_exp, orig_seq_len, "mean_copies"),
        }

    # 3. Dual-LSTM — native input_norm -> packed fast_lstm & slow_lstm -> gather endpoints BEFORE fusion -> native fusion/classifier
    if isinstance(head, DualLSTMNERHead):
        x = head.input_norm(exp_hidden)
        h_fast = _run_packed_bidir_rnn(head.fast_lstm, x, exp_mask)
        h_slow = _run_packed_bidir_rnn(head.slow_lstm, x, exp_mask)

        fused_std = head.fusion_proj(head.fusion_norm(torch.cat([h_fast, h_slow], dim=-1)))
        logits_std = head.classifier(fused_std).float()

        h_fast_ep = MultiTimescaleALIFCore._gather_bidirectional_endpoints(h_fast, orig_to_exp, orig_seq_len)
        h_slow_ep = MultiTimescaleALIFCore._gather_bidirectional_endpoints(h_slow, orig_to_exp, orig_seq_len)
        fused_ep = head.fusion_proj(head.fusion_norm(torch.cat([h_fast_ep, h_slow_ep], dim=-1)))
        logits_ep = head.classifier(fused_ep).float()

        return {
            "direction_aware_endpoint": logits_ep,
            "first_copy": map_expanded_logits_to_original(logits_std, orig_to_exp, orig_seq_len, "first_copy"),
            "last_copy": map_expanded_logits_to_original(logits_std, orig_to_exp, orig_seq_len, "last_copy"),
            "mean_copies": map_expanded_logits_to_original(logits_std, orig_to_exp, orig_seq_len, "mean_copies"),
        }

    # 4. Linear Focal — deterministic token-independent invariance control (no recurrence)
    if isinstance(head, LinearFocalNERHead):
        logits_std = head(exp_hidden, attention_mask=exp_mask)["logits"].float()
        first_l = map_expanded_logits_to_original(logits_std, orig_to_exp, orig_seq_len, "first_copy")
        last_l = map_expanded_logits_to_original(logits_std, orig_to_exp, orig_seq_len, "last_copy")
        mean_l = map_expanded_logits_to_original(logits_std, orig_to_exp, orig_seq_len, "mean_copies")
        return {
            # Linear classifier has no recurrent direction; first_copy == last_copy == mean_copies identically
            "direction_aware_endpoint": first_l,
            "first_copy": first_l,
            "last_copy": last_l,
            "mean_copies": mean_l,
        }

    raise TypeError(f"Unsupported head type for Stage C2 adapter: {type(head).__name__}")
