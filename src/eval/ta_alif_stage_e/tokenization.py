"""Natural Tokenization `k_map` Construction, Direction-Aware Word Readout, and Truncation Audit.

Zero new trainable parameters; zero modification to tokenizer, backbone, ALIF equations,
cross-scale interactions, or `decode_multilabel_bio_to_spans`.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.data.wojood_loader import WojoodExample
from src.models.heads.multitimescale_alif_head import MultiTimescaleALIFCore, MultiTimescaleALIFNERHead


def build_natural_k_map(
    word_ids: Sequence[Sequence[int]],
    attention_mask: torch.Tensor,
    num_words: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Build per-subword natural fragmentation factor `k_map [B, L]` (float32).

    For each sample `b`, counts how many valid (`attention_mask[b, t] == 1` and
    `word_ids[b][t] >= 0`) subword tokens belong to each linguistic word `w`, and assigns
    that exact count `k_w` to every subword of word `w`.
    Special tokens (`word_id < 0`) and padding tokens (`attention_mask == 0`) strictly keep `k = 1.0`.

    Example:
        word_ids = [-1, 0, 1, 1, 1, 2, 2, -1], attention_mask = [1]*8
        -> k_map = [ 1, 1, 3, 3, 3, 2, 2,  1]
    """
    bsz, seq_len = attention_mask.shape
    k_map = torch.ones((bsz, seq_len), dtype=torch.float32, device=attention_mask.device)
    att_cpu = attention_mask.detach().cpu().tolist()

    for b in range(bsz):
        wids = word_ids[b]
        att = att_cpu[b]
        n_w = int(num_words[b]) if num_words is not None else None
        counts: Dict[int, int] = defaultdict(int)
        for t in range(min(seq_len, len(wids))):
            w = int(wids[t])
            if att[t] and w >= 0 and (n_w is None or w < n_w):
                counts[w] += 1
        for t in range(min(seq_len, len(wids))):
            w = int(wids[t])
            if att[t] and w >= 0 and w in counts:
                k_map[b, t] = float(counts[w])
    return k_map


def build_word_endpoint_ranges(
    word_ids: Sequence[Sequence[int]],
    attention_mask: torch.Tensor,
    num_words: Optional[Sequence[int]] = None,
) -> List[List[Tuple[int, int]]]:
    """Build per-position `[s, e)` ranges so `MultiTimescaleALIFCore._gather_bidirectional_endpoints`
    extracts each word's direction-aware endpoints right at its FIRST subword slot `P_w[0]`:
    - Forward half `[0:H]` gathered from word's LAST valid subword `P_w[-1]` (`e - 1`).
    - Backward half `[H:2H]` gathered from word's FIRST valid subword `P_w[0]` (`s`).
    - For single-subword words (`k_w == 1`), `P_w[0] == P_w[-1]`, yielding exact original identity.
    - Non-first subwords, special tokens, and padding keep `(t, t + 1)` (unchanged).
    """
    bsz, seq_len = attention_mask.shape
    att_cpu = attention_mask.detach().cpu().tolist()
    all_ranges: List[List[Tuple[int, int]]] = []

    for b in range(bsz):
        wids = word_ids[b]
        att = att_cpu[b]
        n_w = int(num_words[b]) if num_words is not None else None
        positions: Dict[int, List[int]] = defaultdict(list)
        for t in range(min(seq_len, len(wids))):
            w = int(wids[t])
            if att[t] and w >= 0 and (n_w is None or w < n_w):
                positions[w].append(t)

        row: List[Tuple[int, int]] = [(t, t + 1) for t in range(seq_len)]
        for pos_list in positions.values():
            first_t = pos_list[0]
            last_t = pos_list[-1]
            row[first_t] = (first_t, last_t + 1)
        all_ranges.append(row)

    return all_ranges


def fuse_head_from_core_states(
    head: MultiTimescaleALIFNERHead,
    core_out: Dict[str, torch.Tensor],
    endpoint_ranges: Optional[List[List[Tuple[int, int]]]] = None,
    orig_seq_len: Optional[int] = None,
) -> torch.Tensor:
    """Apply the head's EXACT native `fusion_norm -> fusion_proj -> classifier` to precomputed
    ALIF branch outputs (`s_fast`, `u_fast`, `s_slow`, `u_slow`).

    - When `endpoint_ranges is None`: exact original subword readout (`E0_ORIGINAL` / `E2_TEMPORAL`).
    - When `endpoint_ranges` is provided: applies direction-aware word endpoint gathering BEFORE
      fusion consistently to all four tensors (`s_fast`, `u_fast`, `s_slow`, `u_slow`) without
      modifying cross-scale interactions, dimensions, or learned parameters (`E1_READOUT` / `E3_TA_ALIF`).
    """
    s_fast = core_out["s_fast"]
    u_fast = core_out["u_fast"]
    s_slow = core_out["s_slow"]
    u_slow = core_out["u_slow"]

    if endpoint_ranges is not None:
        seq_len = int(orig_seq_len) if orig_seq_len is not None else int(s_fast.size(1))
        gather = MultiTimescaleALIFCore._gather_bidirectional_endpoints
        s_fast_r = gather(s_fast, endpoint_ranges, seq_len)
        u_fast_r = gather(u_fast, endpoint_ranges, seq_len)
        s_slow_r = gather(s_slow, endpoint_ranges, seq_len)
        u_slow_r = gather(u_slow, endpoint_ranges, seq_len)
    else:
        s_fast_r, u_fast_r, s_slow_r, u_slow_r = s_fast, u_fast, s_slow, u_slow

    core = head.core
    if core.readout_mode == "spikes_only":
        fused_in = torch.cat(
            [s_fast_r, torch.zeros_like(u_fast_r), s_slow_r, torch.zeros_like(u_slow_r)], dim=-1
        )
    else:
        fused_in = torch.cat([s_fast_r, u_fast_r, s_slow_r, u_slow_r], dim=-1)
    fused = core.fusion_proj(core.fusion_norm(fused_in))
    return head.classifier(fused).float()


def frag_bucket_label(k_val: int) -> str:
    if k_val <= 1:
        return "1"
    if k_val == 2:
        return "2"
    if k_val == 3:
        return "3"
    return "4+"


def audit_examples_tokenization(
    examples: Sequence[WojoodExample],
    tokenizer: Any,
    max_length: int = 512,
) -> Dict[str, Any]:
    """Compute exact per-word subword fragmentation distribution & truncation audit."""
    sw_counts: List[int] = []
    hist: Dict[str, int] = {"1": 0, "2": 0, "3": 0, "4+": 0}
    total_words = 0
    truncated_words = 0
    truncated_entities = 0
    truncated_sentences = 0
    total_entities = 0

    for ex in examples:
        enc = tokenizer(
            list(ex.tokens),
            is_split_into_words=True,
            truncation=True,
            max_length=max_length,
            return_attention_mask=False,
        )
        wids = enc.word_ids() if hasattr(enc, "word_ids") else [None] + list(range(len(ex.tokens))) + [None]
        counts = [0] * len(ex.tokens)
        for w in wids:
            if w is not None and 0 <= w < len(ex.tokens):
                counts[w] += 1

        sent_trunc = False
        for c in counts:
            total_words += 1
            if c == 0:
                truncated_words += 1
                sent_trunc = True
            else:
                sw_counts.append(c)
                hist[frag_bucket_label(c)] += 1
        if sent_trunc:
            truncated_sentences += 1

        for s_idx, e_idx, _ in ex.gold_spans:
            total_entities += 1
            if any(counts[wi] == 0 for wi in range(max(0, int(s_idx)), min(len(counts), int(e_idx)))):
                truncated_entities += 1

    return {
        "n_sentences": len(examples),
        "total_words": int(total_words),
        "valid_untruncated_words": len(sw_counts),
        "mean_subwords_per_word": round(float(np.mean(sw_counts)), 4) if sw_counts else 0.0,
        "median_subwords_per_word": round(float(np.median(sw_counts)), 4) if sw_counts else 0.0,
        "max_subwords_per_word": int(max(sw_counts)) if sw_counts else 0,
        "fragmentation_histogram": hist,
        "truncated_sentences": int(truncated_sentences),
        "truncated_words": int(truncated_words),
        "total_entities": int(total_entities),
        "truncated_entities": int(truncated_entities),
    }


def compute_fragmentation_change_vs_clean(
    clean_examples: Sequence[WojoodExample],
    noisy_examples: Sequence[WojoodExample],
    tokenizer: Any,
    max_length: int = 512,
) -> Dict[str, Any]:
    """Compare clean vs noisy word- and entity-level subword counts independently."""
    word_delta_hist: Dict[str, int] = {"decreased": 0, "unchanged": 0, "+1": 0, "+2": 0, "+3": 0, "+4+": 0}
    entity_delta_hist: Dict[str, int] = {"decreased": 0, "unchanged": 0, "+1": 0, "+2": 0, "+3": 0, "+4+": 0}
    total_w = 0
    total_e = 0

    def _bucket(d: int) -> str:
        if d < 0:
            return "decreased"
        if d == 0:
            return "unchanged"
        if d == 1:
            return "+1"
        if d == 2:
            return "+2"
        if d == 3:
            return "+3"
        return "+4+"

    def _counts(toks: Sequence[str]) -> List[int]:
        enc = tokenizer(
            list(toks), is_split_into_words=True, truncation=True, max_length=max_length, return_attention_mask=False
        )
        wids = enc.word_ids() if hasattr(enc, "word_ids") else [None] + list(range(len(toks))) + [None]
        c = [0] * len(toks)
        for w in wids:
            if w is not None and 0 <= w < len(toks):
                c[w] += 1
        return c

    for c_ex, n_ex in zip(clean_examples, noisy_examples):
        cc = _counts(c_ex.tokens)
        nc = _counts(n_ex.tokens)
        for cv, nv in zip(cc, nc):
            if cv > 0 and nv > 0:
                word_delta_hist[_bucket(nv - cv)] += 1
                total_w += 1
        for s_idx, e_idx, _ in c_ex.gold_spans:
            lo, hi = max(0, int(s_idx)), min(len(cc), int(e_idx))
            if hi > lo and all(cc[i] > 0 and nc[i] > 0 for i in range(lo, hi)):
                entity_delta_hist[_bucket(sum(nc[i] - cc[i] for i in range(lo, hi)))] += 1
                total_e += 1

    return {
        "compared_valid_words": int(total_w),
        "compared_valid_entities": int(total_e),
        "word_fragmentation_change_hist": word_delta_hist,
        "entity_fragmentation_change_hist": entity_delta_hist,
    }
