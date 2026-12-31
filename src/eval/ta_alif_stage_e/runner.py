"""Stage E — Tokenization-Aware ALIF (TA-ALIF) Natural Tokenization Inference-Only Runner.

Evaluates a strict 2x2 factorial screening on Wojood 1.1 `val.csv` ONLY (`seed=42` default;
supports `102`, `202`) across `hard_carry` and `soft_carry`:
- `E0_ORIGINAL`: original temporal dynamics + original first-subword readout
- `E1_READOUT`:  original temporal dynamics + direction-aware word endpoint readout
- `E2_TEMPORAL`: natural `k_map` time normalization (`beta^(1/k)`, `(1-beta^(1/k))/(1-beta)`) + original readout
- `E3_TA_ALIF`:  natural `k_map` time normalization + direction-aware word endpoint readout

Guarantees:
- Zero new trainable parameters; zero modification to `alif_layers.py`, `multitimescale_alif_head.py`,
  noise algorithm, tokenizer, or backbone weights (SHA-256 verified pre/post).
- Strict validation-only loader (`load_wojood_single_split("validation")` — NEVER accesses train/test).
- Pinned historical recovery revision `8ee056257edcedf7c2f0fd2f47cb752fc2d91e48` (never falls back to main).
- Strict SHA-256 verification of clean and noisy validation suites against archived Stage B hashes.
- Refuses to overwrite existing `experiment_manifest.json` unless `--overwrite` is explicitly passed.
- Zero HF uploads.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.simple_tokenizer import SimpleArabicTokenizer
from src.data.wojood_loader import (
    WojoodDataset,
    WojoodExample,
    WojoodLabelSchema,
    create_synthetic_wojood_examples,
    decode_multilabel_bio_to_spans,
    load_wojood_single_split,
    wojood_collate_fn,
)
from src.eval.arabic_robustness import perturb_wojood_examples
from src.eval.diagnose_wojood_alif_noise import (
    hash_examples_text,
    validate_wojood_checkpoint_integrity,
)
from src.eval.fragmentation_diagnostics.controlled_fragmentation import model_weights_sha256
from src.eval.fragmentation_diagnostics.ner_error_analysis import analyze_ner_errors
from src.eval.ta_alif_stage_e import (
    ALIF_ARMS,
    CONDITIONS,
    DEFAULT_NOISE_PROBS,
    DEFAULT_NOISE_SEEDS,
    DEFAULT_STAGE_E_ROOT,
    EXPECTED_STAGE_B_HASHES,
    EXPECTED_STAGE_B_SEED42_F1,
    PRIMARY_ARM,
    PRIMARY_CONTRAST,
    PRIMARY_NOISE_PROB,
    RECOVERY_HF_REPO,
    RECOVERY_HF_REVISION,
)
from src.eval.ta_alif_stage_e.stats_and_plots import (
    compute_stage_e_statistics,
    write_stage_e_outputs_and_figures,
)
from src.eval.ta_alif_stage_e.tokenization import (
    audit_examples_tokenization,
    build_natural_k_map,
    build_word_endpoint_ranges,
    compute_fragmentation_change_vs_clean,
    frag_bucket_label,
    fuse_head_from_core_states,
)
from src.eval.wojood_confirmatory_ft import _collect_dependency_versions, _get_git_commit
from src.metrics.arabic_metrics import Span, filter_inner_nested_spans
from src.models.heads.control_heads import MmBertStage2Model, build_pilot_ner_head
from src.models.mmbert_baseline import TinyModernBertBackbone, load_mmbert_backbone
from src.train_baseline import get_amp_autocast, str2bool
from src.utils.hf_checkpoint import (
    load_compact_trainable_state,
    resolve_checkpoint_with_metadata,
)

logger = logging.getLogger("stage_e_ta_alif")

_DIAG_MEAN_KEYS = (
    "membrane_mean",
    "membrane_std",
    "threshold_mean",
    "threshold_std",
    "post_spike_u_mean",
    "post_spike_u_neg_frac",
    "activity_weighted_post_u_mean",
    "reset_eta_mean",
)
_DIAG_MAX_KEYS = ("membrane_max", "threshold_max")
_DIAG_MIN_KEYS = ("membrane_min",)
_ERROR_CAT_KEYS = (
    "exact_match",
    "nested_structure_error",
    "missing_entity",
    "wrong_entity_type",
    "incorrect_start_boundary",
    "incorrect_end_boundary",
    "incorrect_both_boundaries",
    "spurious_entity",
)
_INNER_DECOMP_KEYS = (
    "total_gold_inner",
    "inner_fully_recovered_with_outer",
    "inner_recognized_but_outer_missed",
    "inner_genuinely_missed",
)
_METRIC_KEYS = (
    "nested_precision",
    "nested_recall",
    "nested_micro_f1",
    "inner_entity_precision",
    "inner_entity_recall",
    "inner_entity_f1",
    "outer_entity_precision",
    "outer_entity_recall",
    "outer_entity_f1",
    "gold_inner_span_recall",
    "nested_structure_recall",
    "boundary_precision",
    "boundary_recall",
    "boundary_f1",
)
_FRAG_BUCKETS = ("1", "2", "3", "4+")


def _init_diag_acc() -> Dict[str, Dict[str, List[float]]]:
    return {
        "fast": defaultdict(list),
        "slow": defaultdict(list),
    }


def _update_diag_acc(
    acc: Dict[str, Dict[str, List[float]]],
    post_counts: Dict[str, int],
    core_out: Dict[str, Any],
) -> None:
    for br in ("fast", "slow"):
        fr = core_out.get(f"{br}_firing_rate")
        dn = core_out.get(f"{br}_dead_neuron_pct")
        if fr is not None:
            acc[br]["firing_rate"].append(float(fr.item() if torch.is_tensor(fr) else fr))
        if dn is not None:
            acc[br]["dead_neuron_pct"].append(float(dn.item() if torch.is_tensor(dn) else dn))
        diag = core_out.get(f"{br}_diagnostics") or {}
        post_counts[br] += int(diag.get("post_spike_count", 0))
        for k in _DIAG_MEAN_KEYS + _DIAG_MAX_KEYS + _DIAG_MIN_KEYS:
            v = diag.get(k)
            if v is not None:
                acc[br][k].append(float(v))


def _finalize_diag_acc(
    acc: Dict[str, Dict[str, List[float]]],
    post_counts: Dict[str, int],
    *,
    total_content_tokens: int,
    n_valid_words: int,
    transitions_per_word: List[int],
    passive_ret_orig: Dict[str, Dict[str, List[float]]],
    passive_ret_norm: Dict[str, Dict[str, List[float]]],
    beta_vecs: Dict[str, Dict[str, np.ndarray]],
    is_normalized: bool,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "token_mask_policy": "content_word_subwords_only (word_id >= 0 and attention_mask == 1; excludes padding and [CLS]/[SEP])",
        "total_content_tokens": int(total_content_tokens),
        "n_valid_words": int(n_valid_words),
        "mean_state_transitions_per_word": round(float(np.mean(transitions_per_word)), 4) if transitions_per_word else 0.0,
        "dynamics_mode": "decay_and_current_natural_k_map" if is_normalized else "original_unnormalized",
    }
    ret_src = passive_ret_norm if is_normalized else passive_ret_orig
    for br in ("fast", "slow"):
        d = acc[br]
        entry: Dict[str, Any] = {
            "firing_rate": round(float(np.mean(d["firing_rate"])), 6) if d["firing_rate"] else None,
            "mean_continuous_activation": round(float(np.mean(d["firing_rate"])), 6) if d["firing_rate"] else None,
            "dead_neuron_pct": round(float(np.mean(d["dead_neuron_pct"])), 4) if d["dead_neuron_pct"] else None,
            "post_spike_count": int(post_counts[br]),
            "mean_cumulative_passive_retention_per_word": round(float(np.mean(ret_src[br]["bidir"])), 6) if n_valid_words else None,
            "passive_retention_fwd_mean": round(float(np.mean(ret_src[br]["fwd"])), 6) if n_valid_words else None,
            "passive_retention_bwd_mean": round(float(np.mean(ret_src[br]["bwd"])), 6) if n_valid_words else None,
            "passive_retention_denominators": {
                "n_valid_words": int(n_valid_words),
                "n_neurons_fwd": int(beta_vecs[br]["fwd"].size),
                "n_neurons_bwd": int(beta_vecs[br]["bwd"].size),
            },
        }
        for k in _DIAG_MEAN_KEYS:
            entry[k] = round(float(np.mean(d[k])), 6) if d[k] else None
        for k in _DIAG_MAX_KEYS:
            entry[k] = round(float(np.max(d[k])), 6) if d[k] else None
        for k in _DIAG_MIN_KEYS:
            entry[k] = round(float(np.min(d[k])), 6) if d[k] else None
        out[br] = entry
    return out


def _stratify_by_natural_frag(
    examples: Sequence[WojoodExample],
    pred_spans_list: Sequence[Sequence[Span]],
    word_sw_counts_all: Sequence[List[int]],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Stratify entity recall (and inner recall) by:
    1. Max subwords of any constituent word in the entity (`1`, `2`, `3`, `4+`).
    2. Total subwords across the entity span (`1`, `2`, `3`, `4+`).
    Truncated entities (any constituent word with `0` valid subwords) are excluded and counted.
    """
    def _empty_tbl() -> Dict[str, Dict[str, int]]:
        return {
            b: {"support": 0, "exact_hits": 0, "inner_support": 0, "inner_exact_hits": 0}
            for b in _FRAG_BUCKETS
        }

    by_max_word = _empty_tbl()
    by_total_ent = _empty_tbl()

    for ex, pred_spans, sw_c in zip(examples, pred_spans_list, word_sw_counts_all):
        p_set = {(int(s[0]), int(s[1]), str(s[2])) for s in pred_spans}
        inner_gold = set(filter_inner_nested_spans(list(ex.gold_spans)))
        n_w = len(sw_c)
        for sp in ex.gold_spans:
            s_idx, e_idx, et = int(sp[0]), int(sp[1]), str(sp[2])
            lo, hi = max(0, s_idx), min(n_w, e_idx)
            if hi <= lo:
                continue
            span_counts = sw_c[lo:hi]
            if any(c <= 0 for c in span_counts):
                continue
            sp_key = (s_idx, e_idx, et)
            hit = int(sp_key in p_set)
            is_in = sp_key in inner_gold

            b_max = frag_bucket_label(max(span_counts))
            b_tot = frag_bucket_label(sum(span_counts))
            for tbl, bk in ((by_max_word, b_max), (by_total_ent, b_tot)):
                tbl[bk]["support"] += 1
                tbl[bk]["exact_hits"] += hit
                if is_in:
                    tbl[bk]["inner_support"] += 1
                    tbl[bk]["inner_exact_hits"] += hit

    def _finalize(tbl: Dict[str, Dict[str, int]]) -> Dict[str, Dict[str, Any]]:
        res: Dict[str, Dict[str, Any]] = {}
        for b in _FRAG_BUCKETS:
            v = tbl[b]
            sup = v["support"]
            isup = v["inner_support"]
            res[b] = {
                "support": int(sup),
                "exact_hits": int(v["exact_hits"]),
                "recall": round(v["exact_hits"] / sup, 6) if sup > 0 else None,
                "inner_support": int(isup),
                "inner_exact_hits": int(v["inner_exact_hits"]),
                "inner_recall": round(v["inner_exact_hits"] / isup, 6) if isup > 0 else None,
            }
        return res

    return _finalize(by_max_word), _finalize(by_total_ent)


def _evaluate_arm_suite_stage_e(
    arm: str,
    model: MmBertStage2Model,
    corrupted_suite: Dict[str, Dict[str, List[WojoodExample]]],
    tokenizer: Any,
    schema: WojoodLabelSchema,
    *,
    max_length: int,
    eval_batch_size: int,
    device: torch.device,
    use_fp16: bool,
    pred_threshold: float = 0.5,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Run 2x2 factorial (`E0`, `E1`, `E2`, `E3`) sharing backbone & ALIF core states strictly
    between `(E0, E1)` and `(E2, E3)` per input batch, with independent `k_map` per input.
    """
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    pre_sha = model_weights_sha256(model)

    # Exact per-neuron betas (FP32) for passive retention reporting
    beta_vecs: Dict[str, Dict[str, np.ndarray]] = {}
    for br in ("fast", "slow"):
        branch = getattr(model.head.core, f"{br}_branch")
        bf, _, _, _ = branch.fwd_alif.get_effective_params()
        bb, _, _, _ = branch.bwd_alif.get_effective_params()
        beta_vecs[br] = {
            "fwd": bf.detach().float().cpu().numpy().reshape(-1),
            "bwd": bb.detach().float().cpu().numpy().reshape(-1),
        }

    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    p_keys = sorted(corrupted_suite.keys(), key=lambda x: float(x))

    by_cond_results: Dict[str, Any] = {c: {"by_noise_prob": {}} for c in CONDITIONS}
    by_cond_neuro: Dict[str, Dict[str, Any]] = {c: {} for c in CONDITIONS}
    by_cond_errors: Dict[str, Dict[str, Any]] = {c: {} for c in CONDITIONS}
    by_cond_paired: Dict[str, Dict[str, Dict[str, Any]]] = {c: {} for c in CONDITIONS}

    for pk in p_keys:
        ns_keys = sorted(corrupted_suite[pk].keys(), key=lambda x: int(x))
        per_seed_err: Dict[str, Dict[str, Dict[str, Any]]] = {c: {} for c in CONDITIONS}
        per_seed_flips: Dict[str, List[float]] = {c: [] for c in CONDITIONS}
        per_seed_strat_max: Dict[str, List[Dict[str, Dict[str, Any]]]] = {c: [] for c in CONDITIONS}
        per_seed_strat_tot: Dict[str, List[Dict[str, Dict[str, Any]]]] = {c: [] for c in CONDITIONS}
        per_seed_neuro_orig: List[Dict[str, Any]] = []
        per_seed_neuro_norm: List[Dict[str, Any]] = []

        by_cond_paired_pk: Dict[str, Dict[str, Any]] = {c: {} for c in CONDITIONS}

        for nsk in ns_keys:
            examples = corrupted_suite[pk][nsk]
            gold_all = [ex.gold_spans for ex in examples]
            sent_ids = [ex.example_id for ex in examples]

            ds = WojoodDataset(examples, tokenizer, schema, max_length=max_length, label_all_tokens=False)
            loader = DataLoader(
                ds,
                batch_size=eval_batch_size,
                shuffle=False,
                num_workers=0,
                collate_fn=partial(wojood_collate_fn, pad_token_id=pad_id),
            )

            preds: Dict[str, List[List[Span]]] = {c: [] for c in CONDITIONS}
            flips_batch: Dict[str, List[float]] = {c: [] for c in CONDITIONS}
            word_sw_counts_all: List[List[int]] = []

            acc_orig = _init_diag_acc()
            acc_norm = _init_diag_acc()
            post_orig = {"fast": 0, "slow": 0}
            post_norm = {"fast": 0, "slow": 0}
            total_content = 0
            transitions_per_word: List[int] = []
            ret_orig: Dict[str, Dict[str, List[float]]] = {
                "fast": {"fwd": [], "bwd": [], "bidir": []},
                "slow": {"fwd": [], "bwd": [], "bidir": []},
            }
            ret_norm: Dict[str, Dict[str, List[float]]] = {
                "fast": {"fwd": [], "bwd": [], "bidir": []},
                "slow": {"fwd": [], "bwd": [], "bidir": []},
            }

            with torch.inference_mode():
                for batch in loader:
                    in_ids = batch["input_ids"].to(device, non_blocking=True)
                    att_m = batch["attention_mask"].to(device, non_blocking=True)
                    wids_batch = batch["word_ids"]
                    num_words_batch = [int(n) for n in batch["num_words"]]
                    orig_seq_len = int(in_ids.size(1))

                    # Strict content-token mask (excludes padding AND [CLS]/[SEP])
                    wids_t = torch.tensor(wids_batch, dtype=torch.long, device=device)
                    content_mask = (wids_t >= 0) & att_m.bool()
                    total_content += int(content_mask.sum().item())

                    # Build natural k_map & direction-aware word endpoint ranges strictly from THIS input
                    k_map = build_natural_k_map(wids_batch, att_m, num_words=num_words_batch)
                    ep_ranges = build_word_endpoint_ranges(wids_batch, att_m, num_words=num_words_batch)

                    # Backbone ONCE per batch (frozen, eval mode)
                    with get_amp_autocast(device, use_fp16):
                        bb_out = model.backbone(input_ids=in_ids, attention_mask=att_m)
                        hidden = bb_out.last_hidden_state if hasattr(bb_out, "last_hidden_state") else bb_out[0]

                        # Original dynamics core pass (shared identically by E0_ORIGINAL & E1_READOUT)
                        core_orig = model.head.core(
                            hidden,
                            attention_mask=att_m,
                            stats_mask=content_mask,
                            step_k=None,
                            time_norm_mode="none",
                        )
                        # Natural time-normalized core pass (shared identically by E2_TEMPORAL & E3_TA_ALIF)
                        core_norm = model.head.core(
                            hidden,
                            attention_mask=att_m,
                            stats_mask=content_mask,
                            step_k=k_map,
                            time_norm_mode="decay_and_current",
                        )

                        logits_map = {
                            "E0_ORIGINAL": fuse_head_from_core_states(model.head, core_orig, None, orig_seq_len),
                            "E1_READOUT": fuse_head_from_core_states(model.head, core_orig, ep_ranges, orig_seq_len),
                            "E2_TEMPORAL": fuse_head_from_core_states(model.head, core_norm, None, orig_seq_len),
                            "E3_TA_ALIF": fuse_head_from_core_states(model.head, core_norm, ep_ranges, orig_seq_len),
                        }

                    _update_diag_acc(acc_orig, post_orig, core_orig)
                    _update_diag_acc(acc_norm, post_norm, core_norm)

                    e0_bin = torch.sigmoid(logits_map["E0_ORIGINAL"]) >= pred_threshold
                    for cond in CONDITIONS:
                        lg = logits_map[cond]
                        if content_mask.any():
                            c_bin = torch.sigmoid(lg[content_mask]) >= pred_threshold
                            flips_batch[cond].append(float((c_bin != e0_bin[content_mask]).float().mean().item()))
                        probs_cpu = torch.sigmoid(lg).cpu()
                        for b in range(probs_cpu.size(0)):
                            preds[cond].append(
                                decode_multilabel_bio_to_spans(
                                    probs_cpu[b], wids_batch[b], num_words_batch[b], schema.id2label, threshold=pred_threshold
                                )
                            )

                    # Word-level subword counts & exact per-neuron passive retention
                    att_cpu = att_m.detach().cpu().tolist()
                    for b in range(len(num_words_batch)):
                        n_w = num_words_batch[b]
                        sw_c = [0] * n_w
                        for t_idx in range(min(orig_seq_len, len(wids_batch[b]))):
                            w_id = int(wids_batch[b][t_idx])
                            if att_cpu[b][t_idx] and 0 <= w_id < n_w:
                                sw_c[w_id] += 1
                        word_sw_counts_all.append(sw_c)
                        for k_w in sw_c:
                            if k_w > 0:
                                transitions_per_word.append(k_w)
                                for br in ("fast", "slow"):
                                    # Original: mean_i(beta_i ** k_w)
                                    rf_o = float(np.mean(beta_vecs[br]["fwd"] ** k_w))
                                    rb_o = float(np.mean(beta_vecs[br]["bwd"] ** k_w))
                                    ret_orig[br]["fwd"].append(rf_o)
                                    ret_orig[br]["bwd"].append(rb_o)
                                    ret_orig[br]["bidir"].append(0.5 * (rf_o + rb_o))
                                    # Time-normalized: ((beta_i ** (1/k_w)) ** k_w) == beta_i
                                    rf_n = float(np.mean(beta_vecs[br]["fwd"]))
                                    rb_n = float(np.mean(beta_vecs[br]["bwd"]))
                                    ret_norm[br]["fwd"].append(rf_n)
                                    ret_norm[br]["bwd"].append(rb_n)
                                    ret_norm[br]["bidir"].append(0.5 * (rf_n + rb_n))

            per_seed_neuro_orig.append(
                _finalize_diag_acc(
                    acc_orig, post_orig,
                    total_content_tokens=total_content,
                    n_valid_words=len(transitions_per_word),
                    transitions_per_word=transitions_per_word,
                    passive_ret_orig=ret_orig,
                    passive_ret_norm=ret_norm,
                    beta_vecs=beta_vecs,
                    is_normalized=False,
                )
            )
            per_seed_neuro_norm.append(
                _finalize_diag_acc(
                    acc_norm, post_norm,
                    total_content_tokens=total_content,
                    n_valid_words=len(transitions_per_word),
                    transitions_per_word=transitions_per_word,
                    passive_ret_orig=ret_orig,
                    passive_ret_norm=ret_norm,
                    beta_vecs=beta_vecs,
                    is_normalized=True,
                )
            )

            for cond in CONDITIONS:
                err = analyze_ner_errors(gold_all, preds[cond], sent_ids)
                per_seed_err[cond][nsk] = {
                    "metrics": err["metrics"],
                    "error_categories": err["error_categories"],
                    "inner_decomposition": err["inner_entity_decomposition"],
                    "per_entity_type": err["per_entity_type"],
                    "per_entity_length": err["per_entity_length"],
                }
                by_cond_paired_pk[cond][nsk] = err["paired_counts"]
                per_seed_flips[cond].append(float(np.mean(flips_batch[cond])) if flips_batch[cond] else 0.0)
                s_max, s_tot = _stratify_by_natural_frag(examples, preds[cond], word_sw_counts_all)
                per_seed_strat_max[cond].append(s_max)
                per_seed_strat_tot[cond].append(s_tot)

        # Aggregate across noise seeds for this p
        def _avg_neuro(items: List[Dict[str, Any]], shared_with: Optional[str]) -> Dict[str, Any]:
            base: Dict[str, Any] = {
                "token_mask_policy": items[0]["token_mask_policy"],
                "dynamics_mode": items[0]["dynamics_mode"],
                "dynamics_shared_with": shared_with,
                "total_content_tokens": int(round(float(np.mean([it["total_content_tokens"] for it in items])))),
                "n_valid_words": int(round(float(np.mean([it["n_valid_words"] for it in items])))),
                "mean_state_transitions_per_word": round(float(np.mean([it["mean_state_transitions_per_word"] for it in items])), 4),
            }
            for br in ("fast", "slow"):
                b_out: Dict[str, Any] = {
                    "post_spike_count": int(round(float(np.mean([it[br]["post_spike_count"] for it in items])))),
                    "passive_retention_denominators": items[0][br]["passive_retention_denominators"],
                }
                for key in (
                    "firing_rate", "mean_continuous_activation", "dead_neuron_pct",
                    "mean_cumulative_passive_retention_per_word", "passive_retention_fwd_mean", "passive_retention_bwd_mean",
                ) + _DIAG_MEAN_KEYS:
                    vals = [it[br][key] for it in items if it[br][key] is not None]
                    b_out[key] = round(float(np.mean(vals)), 6) if vals else None
                for key in _DIAG_MAX_KEYS:
                    vals = [it[br][key] for it in items if it[br][key] is not None]
                    b_out[key] = round(float(np.max(vals)), 6) if vals else None
                for key in _DIAG_MIN_KEYS:
                    vals = [it[br][key] for it in items if it[br][key] is not None]
                    b_out[key] = round(float(np.min(vals)), 6) if vals else None
                base[br] = b_out
            return base

        neuro_orig_avg = _avg_neuro(per_seed_neuro_orig, None)
        neuro_norm_avg = _avg_neuro(per_seed_neuro_norm, None)
        by_cond_neuro["E0_ORIGINAL"][pk] = neuro_orig_avg
        by_cond_neuro["E1_READOUT"][pk] = dict(neuro_orig_avg, dynamics_shared_with="E0_ORIGINAL")
        by_cond_neuro["E2_TEMPORAL"][pk] = neuro_norm_avg
        by_cond_neuro["E3_TA_ALIF"][pk] = dict(neuro_norm_avg, dynamics_shared_with="E2_TEMPORAL")

        def _avg_strat(items: List[Dict[str, Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
            out: Dict[str, Dict[str, Any]] = {}
            for b in _FRAG_BUCKETS:
                sup_mean = float(np.mean([it[b]["support"] for it in items]))
                hit_mean = float(np.mean([it[b]["exact_hits"] for it in items]))
                recs = [it[b]["recall"] for it in items if it[b]["recall"] is not None]
                isup_mean = float(np.mean([it[b]["inner_support"] for it in items]))
                ihit_mean = float(np.mean([it[b]["inner_exact_hits"] for it in items]))
                irecs = [it[b]["inner_recall"] for it in items if it[b]["inner_recall"] is not None]
                out[b] = {
                    "support": round(sup_mean, 2),
                    "exact_hits": round(hit_mean, 2),
                    "recall": round(float(np.mean(recs)), 6) if recs else None,
                    "inner_support": round(isup_mean, 2),
                    "inner_exact_hits": round(ihit_mean, 2),
                    "inner_recall": round(float(np.mean(irecs)), 6) if irecs else None,
                }
            return out

        for cond in CONDITIONS:
            seed_errs = per_seed_err[cond]
            mean_metrics = {
                mk: round(float(np.mean([seed_errs[ns]["metrics"][mk] for ns in ns_keys])), 6)
                for mk in _METRIC_KEYS
            }
            mean_fp = float(np.mean([sum(by_cond_paired_pk[cond][ns]["fp"]) for ns in ns_keys]))
            mean_fn = float(np.mean([sum(by_cond_paired_pk[cond][ns]["fn"]) for ns in ns_keys]))
            mean_flip = round(float(np.mean(per_seed_flips[cond])), 6) if per_seed_flips[cond] else 0.0

            by_cond_results[cond]["by_noise_prob"][pk] = {
                "mean_metrics": mean_metrics,
                "mean_fp": round(mean_fp, 2),
                "mean_fn": round(mean_fn, 2),
                "mean_prediction_flip_rate_vs_e0": mean_flip,
                "by_natural_fragmentation": _avg_strat(per_seed_strat_max[cond]),
                "by_total_entity_subwords": _avg_strat(per_seed_strat_tot[cond]),
                "by_noise_seed": {
                    ns: {
                        "metrics": seed_errs[ns]["metrics"],
                        "tp": int(sum(by_cond_paired_pk[cond][ns]["tp"])),
                        "fp": int(sum(by_cond_paired_pk[cond][ns]["fp"])),
                        "fn": int(sum(by_cond_paired_pk[cond][ns]["fn"])),
                    }
                    for ns in ns_keys
                },
            }

            by_cond_errors[cond][pk] = {
                "mean_error_categories": {
                    ek: round(float(np.mean([seed_errs[ns]["error_categories"][ek] for ns in ns_keys])), 2)
                    for ek in _ERROR_CAT_KEYS
                },
                "mean_inner_decomposition": {
                    ik: round(float(np.mean([seed_errs[ns]["inner_decomposition"][ik] for ns in ns_keys])), 2)
                    for ik in _INNER_DECOMP_KEYS
                },
                "by_noise_seed": {
                    ns: {
                        "error_categories": seed_errs[ns]["error_categories"],
                        "inner_decomposition": seed_errs[ns]["inner_decomposition"],
                        "per_entity_type": seed_errs[ns]["per_entity_type"],
                        "per_entity_length": seed_errs[ns]["per_entity_length"],
                    }
                    for ns in ns_keys
                },
            }
            by_cond_paired[cond][pk] = by_cond_paired_pk[cond]

    post_sha = model_weights_sha256(model)
    assert pre_sha == post_sha, f"Model parameters mutated during inference-only Stage E ({arm})!"

    arm_res = {
        "arm": arm,
        "parameters_frozen_and_verified_unchanged": pre_sha == post_sha,
        "weights_sha256": pre_sha,
        "by_condition": by_cond_results,
    }
    return arm_res, by_cond_neuro, by_cond_errors, by_cond_paired


def run_stage_e(args: argparse.Namespace) -> Dict[str, Any]:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S", force=True
    )
    t_total = time.perf_counter()
    out_dir = Path(args.output_root) / f"seed{int(args.seed)}"
    manifest_path = out_dir / "experiment_manifest.json"
    if manifest_path.exists() and not bool(args.overwrite):
        raise FileExistsError(
            f"Refusing to overwrite existing Stage E results at '{out_dir}'. Pass --overwrite True explicitly to override."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(args.fp16) and device.type == "cuda"
    max_len = 64 if args.tiny_dummy_model else int(args.max_length)

    if args.tiny_dummy_model:
        tokenizer = SimpleArabicTokenizer(vocab_size=2048)
        val_ex, schema = create_synthetic_wojood_examples(12, ner_mode="nested")
        val_path_str = None
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
        # Strict validation-only loader: NEVER accesses train.csv or test.csv
        val_ex, schema, val_path = load_wojood_single_split(
            "validation", data_dir=args.data_dir, ner_mode="nested"
        )
        val_path_str = str(val_path)

    # Pre-generate clean & corrupted validation suites ONCE and verify exact Stage B SHA-256 hashes
    corrupted_suite: Dict[str, Dict[str, List[WojoodExample]]] = {}
    suite_hashes: Dict[str, Dict[str, str]] = {}
    hash_verification: Dict[str, Dict[str, Dict[str, Any]]] = {}
    tok_audit_by_p: Dict[str, Any] = {}

    for p in args.noise_probs:
        pk = f"{float(p):.2f}"
        corrupted_suite[pk] = {}
        suite_hashes[pk] = {}
        hash_verification[pk] = {}

        if float(p) == 0.0:
            corrupted_suite[pk]["0"] = list(val_ex)
            h_actual = hash_examples_text(val_ex)
            suite_hashes[pk]["0"] = h_actual
            h_exp = EXPECTED_STAGE_B_HASHES.get(pk, {}).get("0")
            matched = (h_actual == h_exp) if h_exp is not None else None
            hash_verification[pk]["0"] = {"actual": h_actual, "expected": h_exp, "matched": matched}
            if not args.tiny_dummy_model and h_exp is not None and not matched:
                raise RuntimeError(
                    f"Clean validation hash mismatch vs Stage B archive! actual={h_actual} expected={h_exp}"
                )
            tok_audit_by_p[pk] = {
                "clean_audit": audit_examples_tokenization(val_ex, tokenizer, max_length=max_len),
            }
        else:
            seed_audits: Dict[str, Any] = {}
            seed_changes: Dict[str, Any] = {}
            for ns in args.noise_seeds:
                nsk = str(int(ns))
                nex = perturb_wojood_examples(val_ex, noise_prob=float(p), seed=int(ns))
                corrupted_suite[pk][nsk] = nex
                h_actual = hash_examples_text(nex)
                suite_hashes[pk][nsk] = h_actual
                h_exp = EXPECTED_STAGE_B_HASHES.get(pk, {}).get(nsk)
                matched = (h_actual == h_exp) if h_exp is not None else None
                hash_verification[pk][nsk] = {"actual": h_actual, "expected": h_exp, "matched": matched}
                if not args.tiny_dummy_model and h_exp is not None and not matched:
                    raise RuntimeError(
                        f"Noisy validation hash mismatch at p={pk}, seed={nsk}! actual={h_actual} expected={h_exp}"
                    )
                seed_audits[nsk] = audit_examples_tokenization(nex, tokenizer, max_length=max_len)
                seed_changes[nsk] = compute_fragmentation_change_vs_clean(val_ex, nex, tokenizer, max_length=max_len)
            tok_audit_by_p[pk] = {
                "mean_subwords_per_word": round(
                    float(np.mean([v["mean_subwords_per_word"] for v in seed_audits.values()])), 4
                ),
                "by_noise_seed": seed_audits,
                "change_vs_clean_by_noise_seed": seed_changes,
            }

    manifest = {
        "phase": "wojood_ta_alif_stage_e_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "dependency_versions": _collect_dependency_versions(),
        "hf_repo": args.hf_repo,
        "checkpoint_revision": args.checkpoint_revision,
        "train_seed": int(args.seed),
        "arms": list(args.arms),
        "conditions": list(CONDITIONS),
        "noise_probs": [float(p) for p in args.noise_probs],
        "noise_seeds": [int(ns) for ns in args.noise_seeds],
        "validation_file_loaded": val_path_str,
        "val_size": len(val_ex),
        "max_length": int(max_len),
        "eval_batch_size": int(args.eval_batch_size),
        "fp16": bool(use_fp16),
        "n_bootstrap": int(args.n_bootstrap),
        "predeclared_primary_comparison": {
            "arm": PRIMARY_ARM,
            "noise_prob": PRIMARY_NOISE_PROB,
            "contrast": list(PRIMARY_CONTRAST),
        },
        "suite_hashes": suite_hashes,
        "stage_b_hash_verification": hash_verification,
        "train_split_accessed": False,
        "test_split_accessed": False,
        "test_opened": False,
        "hf_upload_attempted": False,
        "new_trainable_parameters": 0,
        "modulatory_current_note": (
            "In MultiTimescaleALIFCore slow branch, current_scale multiplies total synaptic current "
            "(I_t + modulatory_current), matching Stage C D3. cross_scale_alpha and cross_scale_gate(s_fast) remain untouched."
        ),
        "passive_invariance_scope_note": (
            "beta_step = beta^(1/k), current_scale = (1 - beta_step)/(1 - beta) guarantees exact invariance ONLY "
            "for passive linear integration under constant input without spikes, resets, or threshold adaptation."
        ),
    }

    tok_audit_json = {
        "phase": "wojood_ta_alif_stage_e_v1",
        "max_length": int(max_len),
        "by_noise_prob": tok_audit_by_p,
        "clean_vs_noisy_isolation_note": "Natural k_map and word endpoint ranges are computed independently per input batch.",
    }

    integrity_out: Dict[str, Any] = {}
    repro_out: Dict[str, Any] = {}
    runs_out: Dict[str, Any] = {}
    neuro_runs: Dict[str, Any] = {}
    error_runs: Dict[str, Any] = {}
    paired_counts_all: Dict[str, Any] = {}
    mismatch_failures: List[str] = []

    for arm in args.arms:
        if arm not in ALIF_ARMS:
            raise ValueError(f"Unsupported Stage E arm '{arm}'. Use one of {ALIF_ARMS}.")
        t_arm = time.perf_counter()
        if args.tiny_dummy_model:
            backbone = TinyModernBertBackbone(vocab_size=2048, hidden_size=128, num_hidden_layers=2).to(device)
            branch_h, fused_d = 32, 64
        else:
            backbone, _ = load_mmbert_backbone(
                model_name_or_path=args.model_name_or_path,
                attn_implementation="sdpa",
                freeze_embeddings=True,
                gradient_checkpointing=False,
            )
            backbone = backbone.to(device)
            branch_h, fused_d = 192, 384

        head, _ = build_pilot_ner_head(
            arm_name=arm,
            input_dim=int(backbone.config.hidden_size),
            num_labels=schema.num_labels,
            ner_mode="nested",
            branch_hidden_dim=branch_h,
            fused_dim=fused_d,
            use_jit=not args.tiny_dummy_model,
        )
        model = MmBertStage2Model(backbone=backbone, head=head, task_type="ner").to(device)

        if args.tiny_dummy_model:
            prov, integ = None, {"verified": True, "arm_name": arm, "enforce_full_size": False}
        else:
            if not args.checkpoint_revision:
                raise ValueError("Refusing unpinned HF checkpoint download: pass explicit --checkpoint_revision.")
            uri = f"hf://{args.hf_repo}/confirmatory_wojood_v2/{arm}_seed{int(args.seed)}/best_trainable_fp16.pt"
            ckpt_path, prov = resolve_checkpoint_with_metadata(uri, revision=args.checkpoint_revision)
            payload = torch.load(str(ckpt_path), map_location=device, weights_only=False)
            integ = validate_wojood_checkpoint_integrity(
                payload, model, arm_name=arm, expected_backbone_dim=768, expected_alif_dim=192,
                expected_fused_dim=384, expected_num_labels=42, enforce_full_size=True,
            )
            load_compact_trainable_state(model, payload, map_location=device, strict_trainable=True)
            if hasattr(model, "set_gamma_scale"):
                model.set_gamma_scale(1.0)

        integrity_out[f"{arm}_seed{int(args.seed)}"] = {"provenance": prov, "integrity": integ}

        arm_res, arm_neuro, arm_err, arm_paired = _evaluate_arm_suite_stage_e(
            arm, model, corrupted_suite, tokenizer, schema,
            max_length=max_len, eval_batch_size=int(args.eval_batch_size), device=device, use_fp16=use_fp16,
        )
        arm_res["seed"] = int(args.seed)
        arm_res["elapsed_sec"] = round(time.perf_counter() - t_arm, 2)
        runs_out[arm] = arm_res
        neuro_runs[arm] = arm_neuro
        error_runs[arm] = arm_err
        paired_counts_all[arm] = arm_paired

        # Regression verification against archived Stage B seed-42 F1 (verification ONLY)
        arm_repro: Dict[str, Any] = {}
        for pk, p_data in arm_res["by_condition"]["E0_ORIGINAL"]["by_noise_prob"].items():
            meas_pts = round(p_data["mean_metrics"]["nested_micro_f1"] * 100.0, 4)
            exp_pts = EXPECTED_STAGE_B_SEED42_F1.get(arm, {}).get(pk) if int(args.seed) == 42 else None
            diff_pts = round(abs(meas_pts - exp_pts), 4) if exp_pts is not None else None
            flag = bool(diff_pts > 0.05) if diff_pts is not None else None
            arm_repro[pk] = {
                "measured_E0_f1_pts": meas_pts,
                "expected_stage_b_f1_pts": exp_pts,
                "abs_diff_pts": diff_pts,
                "exceeds_0p05_pts": flag,
            }
            if flag and not args.tiny_dummy_model:
                mismatch_failures.append(f"{arm} p={pk}: measured={meas_pts:.4f} expected={exp_pts:.4f} diff={diff_pts:.4f}")
        repro_out[f"{arm}_seed{int(args.seed)}"] = arm_repro

        logger.info(
            "[%s|seed=%d] Done in %.1fs | E0@0.00=%.2f%% E3@0.00=%.2f%% | E0@0.20=%.2f%% E3@0.20=%.2f%%",
            arm, int(args.seed), arm_res["elapsed_sec"],
            arm_res["by_condition"]["E0_ORIGINAL"]["by_noise_prob"].get("0.00", {"mean_metrics": {"nested_micro_f1": 0.0}})["mean_metrics"]["nested_micro_f1"] * 100.0,
            arm_res["by_condition"]["E3_TA_ALIF"]["by_noise_prob"].get("0.00", {"mean_metrics": {"nested_micro_f1": 0.0}})["mean_metrics"]["nested_micro_f1"] * 100.0,
            arm_res["by_condition"]["E0_ORIGINAL"]["by_noise_prob"].get("0.20", {"mean_metrics": {"nested_micro_f1": 0.0}})["mean_metrics"]["nested_micro_f1"] * 100.0,
            arm_res["by_condition"]["E3_TA_ALIF"]["by_noise_prob"].get("0.20", {"mean_metrics": {"nested_micro_f1": 0.0}})["mean_metrics"]["nested_micro_f1"] * 100.0,
        )

    # Save audit/integrity/reproduction early so mismatch failures preserve full forensic evidence
    (out_dir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "checkpoint_integrity.json").write_text(json.dumps(integrity_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "tokenization_audit.json").write_text(json.dumps(tok_audit_json, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "baseline_reproduction.json").write_text(
        json.dumps({"tolerance_pts": 0.05, "mismatches": mismatch_failures, "runs": repro_out}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if mismatch_failures and not bool(args.allow_baseline_mismatch):
        raise RuntimeError(
            f"Stage B baseline reproduction check FAILED (>0.05 pts): {'; '.join(mismatch_failures)}. "
            "Stopped comparison to investigate discrepancy (pass --allow_baseline_mismatch True only if explained)."
        )

    results_json = {
        "phase": "wojood_ta_alif_stage_e_v1",
        "train_seed": int(args.seed),
        "total_elapsed_sec": round(time.perf_counter() - t_total, 2),
        "runs": runs_out,
    }
    neuro_json = {
        "phase": "wojood_ta_alif_stage_e_v1",
        "train_seed": int(args.seed),
        "runs": neuro_runs,
    }
    error_json = {
        "phase": "wojood_ta_alif_stage_e_v1",
        "train_seed": int(args.seed),
        "runs": error_runs,
    }
    stats_json = compute_stage_e_statistics(
        paired_counts_all, train_seed=int(args.seed), n_bootstrap=int(args.n_bootstrap), rng_seed=2026
    )

    (out_dir / "natural_fragmentation_results.json").write_text(json.dumps(results_json, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "neuronal_diagnostics.json").write_text(json.dumps(neuro_json, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "error_analysis.json").write_text(json.dumps(error_json, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "statistical_analysis.json").write_text(json.dumps(stats_json, indent=2, ensure_ascii=False), encoding="utf-8")
    with gzip.open(out_dir / "paired_counts.json.gz", "wt", encoding="utf-8") as gz:
        json.dump(paired_counts_all, gz)

    generated_figs = write_stage_e_outputs_and_figures(out_dir, results_json, neuro_json, error_json, stats_json)
    logger.info("Stage E completed in %.1fs | output=%s | figures=%d files", results_json["total_elapsed_sec"], out_dir, len(generated_figs))

    return {
        "manifest": manifest,
        "reproduction": repro_out,
        "results": results_json,
        "neuro": neuro_json,
        "errors": error_json,
        "stats": stats_json,
        "figures": generated_figs,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage E TA-ALIF Natural Tokenization Inference-Only Screening (Val ONLY)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--arms", type=str, nargs="+", default=list(ALIF_ARMS))
    p.add_argument("--noise_probs", type=float, nargs="+", default=list(DEFAULT_NOISE_PROBS))
    p.add_argument("--noise_seeds", type=int, nargs="+", default=list(DEFAULT_NOISE_SEEDS))
    p.add_argument("--data_dir", type=str, default="data/wojood")
    p.add_argument("--model_name_or_path", type=str, default="jhu-clsp/mmbert-base")
    p.add_argument("--hf_repo", type=str, default=RECOVERY_HF_REPO)
    p.add_argument("--checkpoint_revision", type=str, default=RECOVERY_HF_REVISION)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--fp16", type=str2bool, default=True)
    p.add_argument("--n_bootstrap", type=int, default=5000)
    p.add_argument("--output_root", type=str, default=DEFAULT_STAGE_E_ROOT)
    p.add_argument("--overwrite", type=str2bool, default=False)
    p.add_argument("--allow_baseline_mismatch", type=str2bool, default=False)
    p.add_argument("--tiny_dummy_model", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_stage_e(parse_args())
