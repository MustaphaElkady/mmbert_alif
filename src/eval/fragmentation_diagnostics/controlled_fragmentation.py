"""Phase E — Inference-Only Controlled Artificial Fragmentation Intervention (D0–D5).

Isolates pure temporal state-transition distortion at the `mmBERT -> ALIF head` interface
with ALL model parameters strictly frozen (verified via pre/post SHA-256 checksum):

- D0: Original hidden representations and original ALIF head (k=1).
- D1: Artificially repeat selected content-token representations for k in {2, 3, 4} steps
      (original head dynamics, no time normalization).
- D2: Same repetition with per-step decay normalization: beta_step = beta^(1/k).
- D3: Same repetition with decay + current normalization:
      beta_step = beta^(1/k), current_scale = (1 - beta_step) / (1 - beta),
      applied to the total projected synaptic current (including cross-scale modulation).
- D4: Negative control — same repetition, but `step_k` counts are deterministically shuffled
      across content positions so normalization no longer aligns with true repetition counts.
- D5: Global-beta control — globally increased beta (`beta^(1/k_mean)`) applied uniformly
      to every token to separate general memory retention from word-aware normalization.

Primary alignment (pre-registered): `first_copy` (matches Wojood `label_all_tokens=False`).
Secondary readouts reported alongside: `last_copy` and `mean_copies`.
Artificial copies are strictly excluded from all NER evaluation denominators.
"""

from __future__ import annotations

import hashlib
from functools import partial
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.wojood_loader import (
    WojoodDataset,
    WojoodExample,
    WojoodLabelSchema,
    decode_multilabel_bio_to_spans,
    wojood_collate_fn,
)
from src.eval.fragmentation_diagnostics.ner_error_analysis import analyze_ner_errors
from src.metrics.arabic_metrics import Span
from src.train_baseline import get_amp_autocast


def model_weights_sha256(model: nn.Module) -> str:
    """Compute exact SHA-256 over all parameter tensors to prove zero parameter mutation."""
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def expand_hidden_sequence(
    hidden: torch.Tensor,
    attention_mask: torch.Tensor,
    word_ids: Sequence[Sequence[int]],
    repeat_k: int,
    *,
    per_token_k_override: Optional[List[List[int]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[List[Tuple[int, int]]]]:
    """Expand `[B, L, D]` contextual representations by repeating content tokens.

    - Supports either uniform `repeat_k` OR heterogeneous `per_token_k_override[b][t]` per token
      (used for non-degenerate D4 shuffled fragmentation control).
    - Special tokens (`word_id < 0` with `attention_mask == 1`, i.e. `[CLS]`/`[SEP]`) stay at `k = 1`.
    - Padding tokens (`attention_mask == 0`) are never repeated.
    """
    bsz, seq_len, dim = hidden.shape
    device = hidden.device
    dtype = hidden.dtype

    exp_seqs: List[torch.Tensor] = []
    exp_content_flags: List[List[bool]] = []
    exp_k_lists: List[List[float]] = []
    orig_to_exp: List[List[Tuple[int, int]]] = []

    for b in range(bsz):
        valid_len = int(attention_mask[b].sum().item())
        wids = word_ids[b]
        seq_parts: List[torch.Tensor] = []
        c_flags: List[bool] = []
        k_vals: List[float] = []
        ranges: List[Tuple[int, int]] = []
        cur = 0

        for t in range(valid_len):
            is_content = (t < len(wids)) and (wids[t] >= 0)
            if per_token_k_override is not None and is_content:
                k_t = max(1, int(per_token_k_override[b][t]))
            else:
                k_t = int(repeat_k) if (is_content and repeat_k > 1) else 1
            tok_vec = hidden[b, t : t + 1, :]  # [1, D]
            if k_t == 1:
                seq_parts.append(tok_vec)
            else:
                seq_parts.append(tok_vec.expand(k_t, dim))
            c_flags.extend([is_content] * k_t)
            k_vals.extend([float(k_t)] * k_t)
            ranges.append((cur, cur + k_t))
            cur += k_t

        exp_seqs.append(torch.cat(seq_parts, dim=0) if seq_parts else hidden[b, :1, :])
        exp_content_flags.append(c_flags if c_flags else [False])
        exp_k_lists.append(k_vals if k_vals else [1.0])
        orig_to_exp.append(ranges)

    max_l = max(s.size(0) for s in exp_seqs)
    exp_hidden = torch.zeros((bsz, max_l, dim), dtype=dtype, device=device)
    exp_mask = torch.zeros((bsz, max_l), dtype=attention_mask.dtype, device=device)
    exp_content = torch.zeros((bsz, max_l), dtype=torch.bool, device=device)
    exp_step_k = torch.ones((bsz, max_l), dtype=torch.float32, device=device)

    for b in range(bsz):
        L = exp_seqs[b].size(0)
        exp_hidden[b, :L] = exp_seqs[b]
        exp_mask[b, :L] = 1
        exp_content[b, :L] = torch.tensor(exp_content_flags[b], dtype=torch.bool, device=device)
        exp_step_k[b, :L] = torch.tensor(exp_k_lists[b], dtype=torch.float32, device=device)

    return exp_hidden, exp_mask, exp_content, exp_step_k, orig_to_exp


def build_heterogeneous_k_plan(
    attention_mask: torch.Tensor,
    word_ids: Sequence[Sequence[int]],
    k_pool: Sequence[int] = (1, 2, 3, 4),
    rng: Optional[np.random.Generator] = None,
) -> List[List[int]]:
    """Assign heterogeneous expansion counts `k_t in k_pool` to content tokens within each sentence."""
    r = rng if rng is not None else np.random.default_rng(2026)
    bsz, seq_len = attention_mask.shape
    plan: List[List[int]] = []
    for b in range(bsz):
        valid_len = int(attention_mask[b].sum().item())
        wids = word_ids[b]
        row = [1] * seq_len
        c_positions = [t for t in range(valid_len) if t < len(wids) and wids[t] >= 0]
        # Deterministic heterogeneous assignment covering all values in k_pool when len >= len(k_pool)
        assigned = [int(k_pool[i % len(k_pool)]) for i in range(len(c_positions))]
        r.shuffle(assigned)
        for pos, kv in zip(c_positions, assigned):
            row[pos] = kv
        plan.append(row)
    return plan


def shuffle_step_k_preserving_distribution(
    exp_step_k: torch.Tensor,
    exp_content_mask: torch.Tensor,
    rng: np.random.Generator,
) -> torch.Tensor:
    """Non-degenerate D4 negative control: permute `exp_step_k` across valid content positions
    within each sentence, strictly preserving the exact marginal distribution/multiset of `k`
    values while changing assignments (guaranteed non-identity whenever >=2 distinct values exist).
    """
    out = exp_step_k.clone()
    for b in range(exp_step_k.size(0)):
        idx = torch.nonzero(exp_content_mask[b], as_tuple=False).squeeze(-1)
        if idx.numel() < 2:
            continue
        vals = out[b, idx].detach().cpu().numpy().copy()
        if np.unique(vals).size < 2:
            continue
        perm_vals = vals.copy()
        for _ in range(16):
            rng.shuffle(perm_vals)
            if not np.array_equal(perm_vals, vals):
                break
        if np.array_equal(perm_vals, vals):
            perm_vals = np.roll(vals, 1)
        out[b, idx] = torch.tensor(perm_vals, dtype=out.dtype, device=out.device)
    return out


def map_expanded_logits_to_original(
    exp_logits: torch.Tensor,
    orig_to_exp: List[List[Tuple[int, int]]],
    orig_seq_len: int,
    readout: str = "first_copy",
) -> torch.Tensor:
    """Map `[B, L_exp, C]` logits back to `[B, orig_seq_len, C]` excluding artificial copies."""
    bsz, _, num_c = exp_logits.shape
    out = torch.zeros((bsz, orig_seq_len, num_c), dtype=exp_logits.dtype, device=exp_logits.device)
    for b, ranges in enumerate(orig_to_exp):
        for t, (s, e) in enumerate(ranges):
            if t >= orig_seq_len:
                break
            if readout == "first_copy":
                out[b, t] = exp_logits[b, s]
            elif readout == "last_copy":
                out[b, t] = exp_logits[b, e - 1]
            elif readout == "mean_copies":
                out[b, t] = exp_logits[b, s:e].mean(dim=0)
            else:
                raise ValueError(f"Unknown readout '{readout}'. Use 'first_copy', 'last_copy', or 'mean_copies'.")
    return out


@torch.no_grad()
def run_controlled_fragmentation_suite(
    model: nn.Module,
    examples: Sequence[WojoodExample],
    tokenizer: Any,
    schema: WojoodLabelSchema,
    *,
    max_length: int = 512,
    eval_batch_size: int = 16,
    device: torch.device = torch.device("cpu"),
    use_fp16: bool = False,
    pred_threshold: float = 0.5,
    repeat_ks: Sequence[int] = (2, 3, 4),
    shuffle_seed: int = 2026,
) -> Dict[str, Any]:
    """Execute Phase E D0–D5 controlled artificial fragmentation on a frozen ALIF model."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    pre_sha = model_weights_sha256(model)

    ds = WojoodDataset(examples, tokenizer, schema, max_length=max_length, label_all_tokens=False)
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    loader = DataLoader(
        ds, batch_size=eval_batch_size, shuffle=False, num_workers=0,
        collate_fn=partial(wojood_collate_fn, pad_token_id=pad_id),
    )

    gold_all = [ex.gold_spans for ex in examples]
    sent_ids = [ex.example_id for ex in examples]

    # Build experiment specs: D0 + uniform (D1, D2, D3, D5) x repeat_ks + non-degenerate heterogeneous (D1..D5)
    specs: List[Dict[str, Any]] = [
        {"name": "D0_original", "family": "D0", "k": 1, "hetero": False, "time_norm_mode": "none", "shuffle_k": False, "global_beta": False}
    ]
    for k in repeat_ks:
        specs.append({"name": f"D1_repeat_k{k}", "family": "D1", "k": int(k), "hetero": False, "time_norm_mode": "none", "shuffle_k": False, "global_beta": False})
        specs.append({"name": f"D2_decay_only_k{k}", "family": "D2", "k": int(k), "hetero": False, "time_norm_mode": "decay_only", "shuffle_k": False, "global_beta": False})
        specs.append({"name": f"D3_decay_current_k{k}", "family": "D3", "k": int(k), "hetero": False, "time_norm_mode": "decay_and_current", "shuffle_k": False, "global_beta": False})
        specs.append({"name": f"D5_global_beta_ctrl_k{k}", "family": "D5", "k": int(k), "hetero": False, "time_norm_mode": "decay_only", "shuffle_k": False, "global_beta": True})
    # Heterogeneous within-sentence expansion suite (guarantees non-degenerate distribution-preserving D4!)
    specs.extend([
        {"name": "D1_hetero_repeat", "family": "D1", "k": 0, "hetero": True, "time_norm_mode": "none", "shuffle_k": False, "global_beta": False},
        {"name": "D2_hetero_decay_only", "family": "D2", "k": 0, "hetero": True, "time_norm_mode": "decay_only", "shuffle_k": False, "global_beta": False},
        {"name": "D3_hetero_decay_current", "family": "D3", "k": 0, "hetero": True, "time_norm_mode": "decay_and_current", "shuffle_k": False, "global_beta": False},
        {"name": "D4_hetero_shuffled_negctrl", "family": "D4", "k": 0, "hetero": True, "time_norm_mode": "decay_and_current", "shuffle_k": True, "global_beta": False},
        {"name": "D5_hetero_global_beta_ctrl", "family": "D5", "k": 0, "hetero": True, "time_norm_mode": "decay_only", "shuffle_k": False, "global_beta": True},
    ])

    all_readouts = ("direction_aware_endpoint", "first_copy", "last_copy", "mean_copies")
    preds_by_spec: Dict[str, Dict[str, List[List[Span]]]] = {
        sp["name"]: {r: [] for r in all_readouts} for sp in specs
    }
    drift_l2_by_spec: Dict[str, List[float]] = {sp["name"]: [] for sp in specs}
    flip_rate_by_spec: Dict[str, List[float]] = {sp["name"]: [] for sp in specs}
    diag_by_spec: Dict[str, Dict[str, List[float]]] = {
        sp["name"]: {"fast_fr": [], "slow_fr": [], "fast_u": [], "slow_u": [], "fast_post_u": [], "slow_post_u": []}
        for sp in specs
    }

    rng_plan = np.random.default_rng(shuffle_seed)
    rng_shuf = np.random.default_rng(shuffle_seed + 1009)

    for batch in loader:
        in_ids = batch["input_ids"].to(device, non_blocking=True)
        att_m = batch["attention_mask"].to(device, non_blocking=True)
        wids_batch = batch["word_ids"]
        orig_seq_len = in_ids.size(1)

        # Compute mmBERT contextual representations ONCE per batch (exact same H across D0..D5!)
        with get_amp_autocast(device, use_fp16):
            bb_out = model.backbone(input_ids=in_ids, attention_mask=att_m)
            hidden = bb_out.last_hidden_state if hasattr(bb_out, "last_hidden_state") else bb_out[0]

        # D0 reference logits
        wids_t = torch.tensor(wids_batch, dtype=torch.long, device=device)
        d0_content = (wids_t >= 0) & att_m.bool()
        with get_amp_autocast(device, use_fp16):
            d0_out = model.head(hidden, attention_mask=att_m, stats_mask=d0_content)
        d0_logits = d0_out["logits"].float()
        d0_bin = (torch.sigmoid(d0_logits) >= pred_threshold)

        # Precompute expanded tensors per unique uniform k + heterogeneous expansion
        exp_cache: Dict[Any, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[List[Tuple[int, int]]]]] = {}
        for k in repeat_ks:
            exp_cache[int(k)] = expand_hidden_sequence(hidden, att_m, wids_batch, repeat_k=int(k))
        h_plan = build_heterogeneous_k_plan(att_m, wids_batch, k_pool=(1, 2, 3, 4), rng=rng_plan)
        exp_cache["hetero"] = expand_hidden_sequence(hidden, att_m, wids_batch, repeat_k=1, per_token_k_override=h_plan)
        hetero_mean_k = float(exp_cache["hetero"][3][exp_cache["hetero"][2]].mean().item()) if exp_cache["hetero"][2].any() else 2.5

        for sp in specs:
            name = sp["name"]
            k = sp["k"]
            if not sp["hetero"] and k == 1:
                out = d0_out
                mapped = {r: d0_logits for r in all_readouts}
            else:
                exp_h, exp_m, exp_c, exp_k, o2e = exp_cache["hetero" if sp["hetero"] else k]
                step_k_arg = exp_k
                global_bp = None
                if sp["shuffle_k"]:
                    # Non-degenerate D4: preserves exact expanded sequence exp_h & marginal k distribution, shuffles assignments
                    step_k_arg = shuffle_step_k_preserving_distribution(exp_k, exp_c, rng_shuf)
                elif sp["global_beta"]:
                    step_k_arg = None
                    global_bp = float(hetero_mean_k if sp["hetero"] else k)

                # Standard expanded forward for first_copy / last_copy / mean_copies sensitivity readouts
                with get_amp_autocast(device, use_fp16):
                    out = model.head(
                        exp_h,
                        attention_mask=exp_m,
                        stats_mask=exp_c,
                        step_k=step_k_arg,
                        time_norm_mode=sp["time_norm_mode"],
                        global_beta_power=global_bp,
                    )
                    # Direction-aware endpoint readout BEFORE fusion (forward at e-1, backward at s)
                    out_ep = model.head(
                        exp_h,
                        attention_mask=exp_m,
                        stats_mask=exp_c,
                        step_k=step_k_arg,
                        time_norm_mode=sp["time_norm_mode"],
                        global_beta_power=global_bp,
                        endpoint_orig_to_exp=o2e,
                        endpoint_orig_seq_len=orig_seq_len,
                    )
                exp_logits = out["logits"].float()
                mapped = {
                    "direction_aware_endpoint": out_ep["logits"].float(),
                    "first_copy": map_expanded_logits_to_original(exp_logits, o2e, orig_seq_len, readout="first_copy"),
                    "last_copy": map_expanded_logits_to_original(exp_logits, o2e, orig_seq_len, readout="last_copy"),
                    "mean_copies": map_expanded_logits_to_original(exp_logits, o2e, orig_seq_len, readout="mean_copies"),
                }

            # State drift & prediction flip rate vs D0 on valid content tokens (primary: direction_aware_endpoint)
            valid_c = d0_content
            if valid_c.any():
                diff = mapped["direction_aware_endpoint"][valid_c] - d0_logits[valid_c]
                drift_l2_by_spec[name].append(float(torch.linalg.norm(diff, dim=-1).mean().item()))
                cur_bin = torch.sigmoid(mapped["direction_aware_endpoint"][valid_c]) >= pred_threshold
                flip_rate_by_spec[name].append(float((cur_bin != d0_bin[valid_c]).float().mean().item()))

            # Neuronal stats
            diag_by_spec[name]["fast_fr"].append(float(out["fast_firing_rate"].item()))
            diag_by_spec[name]["slow_fr"].append(float(out["slow_firing_rate"].item()))
            diag_by_spec[name]["fast_u"].append(float(out["fast_diagnostics"]["membrane_mean"]))
            diag_by_spec[name]["slow_u"].append(float(out["slow_diagnostics"]["membrane_mean"]))
            if out["fast_diagnostics"].get("post_spike_u_mean") is not None:
                diag_by_spec[name]["fast_post_u"].append(float(out["fast_diagnostics"]["post_spike_u_mean"]))
            if out["slow_diagnostics"].get("post_spike_u_mean") is not None:
                diag_by_spec[name]["slow_post_u"].append(float(out["slow_diagnostics"]["post_spike_u_mean"]))

            # Decode original-position spans for each readout
            for r in all_readouts:
                probs_r = torch.sigmoid(mapped[r]).cpu()
                for b in range(probs_r.size(0)):
                    preds_by_spec[name][r].append(
                        decode_multilabel_bio_to_spans(
                            probs_r[b], wids_batch[b], int(batch["num_words"][b]), schema.id2label, threshold=pred_threshold
                        )
                    )

    post_sha = model_weights_sha256(model)
    assert pre_sha == post_sha, "Model parameters mutated during inference-only controlled fragmentation!"

    results: Dict[str, Any] = {}
    for sp in specs:
        name = sp["name"]
        ep_err = analyze_ner_errors(gold_all, preds_by_spec[name]["direction_aware_endpoint"], sent_ids)
        first_err = analyze_ner_errors(gold_all, preds_by_spec[name]["first_copy"], sent_ids)
        last_err = analyze_ner_errors(gold_all, preds_by_spec[name]["last_copy"], sent_ids)
        mean_err = analyze_ner_errors(gold_all, preds_by_spec[name]["mean_copies"], sent_ids)
        d = diag_by_spec[name]
        results[name] = {
            "spec": sp,
            "primary_readout": "direction_aware_endpoint",
            "metrics_direction_aware_endpoint": ep_err["metrics"],
            "metrics_first_copy": first_err["metrics"],
            "metrics_last_copy": last_err["metrics"],
            "metrics_mean_copies": mean_err["metrics"],
            "inner_decomposition_endpoint": ep_err["inner_entity_decomposition"],
            "error_categories_endpoint": ep_err["error_categories"],
            "logit_l2_drift_vs_D0": round(float(np.mean(drift_l2_by_spec[name])), 6) if drift_l2_by_spec[name] else 0.0,
            "prediction_flip_rate_vs_D0": round(float(np.mean(flip_rate_by_spec[name])), 6) if flip_rate_by_spec[name] else 0.0,
            "neuronal_summary": {
                "fast_firing_rate": round(float(np.mean(d["fast_fr"])), 6),
                "slow_firing_rate": round(float(np.mean(d["slow_fr"])), 6),
                "fast_membrane_mean": round(float(np.mean(d["fast_u"])), 6),
                "slow_membrane_mean": round(float(np.mean(d["slow_u"])), 6),
                "fast_post_spike_u_mean": round(float(np.mean(d["fast_post_u"])), 6) if d["fast_post_u"] else None,
                "slow_post_spike_u_mean": round(float(np.mean(d["slow_post_u"])), 6) if d["slow_post_u"] else None,
            },
            "paired_counts_endpoint": ep_err["paired_counts"],
            "paired_counts_first_copy": first_err["paired_counts"],
        }

    return {
        "disclaimer": (
            "Artificial repetition simultaneously alters THREE coupled neuronal effects: "
            "(1) number of temporal state transitions / passive decay steps, "
            "(2) cumulative synaptic input integration, and "
            "(3) repeated spike-firing & threshold-adaptation opportunities. "
            "D1 therefore does NOT isolate passive decay alone, and artificial repetition is NOT "
            "equivalent to natural tokenizer fragmentation (which also alters subword identity and mmBERT representations)."
        ),
        "primary_alignment_strategy": (
            "direction_aware_endpoint before fusion (forward half sampled at last copy e-1; "
            "backward half sampled at first copy s in original order); first_copy, last_copy, "
            "and mean_copies are reported alongside as sensitivity analyses."
        ),
        "artificial_copies_excluded_from_denominators": True,
        "parameters_frozen_and_verified_unchanged": pre_sha == post_sha,
        "weights_sha256": pre_sha,
        "experiments": results,
    }
