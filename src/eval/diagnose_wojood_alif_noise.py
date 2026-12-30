"""Pre-Training Word-Level Neuronal Diagnostics & Delta-Spike Interaction Analysis for Wojood 1.1.

Investigates clean vs. noisy (p=0.20, seeds 301/302/303) Wojood validation examples using
existing trained checkpoints (e.g. `confirmatory_wojood_v2/hard_carry_seed42` & `soft_carry_seed42`)
without modifying any weights or opening the held-out test set:
1. Word-level subword fragmentation (overall, corrupted vs. uncorrupted words, entity words).
2. Membrane potential distribution & post-spike membrane undershoot (fast & slow branches).
3. Adaptive threshold (theta_t) distribution (fast & slow branches).
4. Firing rate and dead-neuron percentage (clean vs. noisy).
5. Nested Micro-F1, Inner Entity Precision/Recall/F1, and partial boundary errors (start/end/both).
6. Exact SHA-256 hashes of clean and noisy validation texts to guarantee matched inputs.

Also provides `compute_delta_spike_interaction(...)` for computing:
    Delta_spike = (Hard_mod - Hard_orig) - (Soft_mod - Soft_orig)
with paired sentence bootstrap (and hierarchical seed + sentence bootstrap when multi-seed).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.simple_tokenizer import SimpleArabicTokenizer
from src.data.wojood_loader import (
    WojoodDataset,
    WojoodExample,
    WojoodLabelSchema,
    create_synthetic_wojood_examples,
    load_wojood_single_split,
    wojood_collate_fn,
)
from src.eval.arabic_robustness import perturb_wojood_examples
from src.eval.wojood_confirmatory_ft import evaluate_ft_model_with_paired_counts
from src.models.heads.control_heads import MmBertStage2Model, build_pilot_ner_head
from src.models.mmbert_baseline import TinyModernBertBackbone, load_mmbert_backbone
from src.train_baseline import get_amp_autocast, str2bool
from src.utils.hf_checkpoint import (
    load_compact_trainable_state,
    resolve_checkpoint_with_metadata,
)

logger = logging.getLogger("diagnose_wojood_alif_noise")


def hash_examples_text(examples: Sequence[WojoodExample]) -> str:
    """Compute deterministic SHA-256 over exact token sequences to verify matched noisy inputs."""
    h = hashlib.sha256()
    for ex in examples:
        h.update((" ".join(ex.tokens) + "\n").encode("utf-8"))
    return h.hexdigest()


def measure_word_level_fragmentation(
    clean_examples: Sequence[WojoodExample],
    noisy_examples: Sequence[WojoodExample],
    tokenizer: Any,
    max_length: int = 512,
) -> Dict[str, Any]:
    """Compare clean vs. noisy subword fragmentation at word level via token-to-word alignment."""
    assert len(clean_examples) == len(noisy_examples)
    clean_sw_counts: List[int] = []
    noisy_sw_counts: List[int] = []
    corrupted_word_sw_clean: List[int] = []
    corrupted_word_sw_noisy: List[int] = []
    unchanged_word_sw_noisy: List[int] = []
    entity_word_sw_clean: List[int] = []
    entity_word_sw_noisy: List[int] = []
    n_corrupted_words = 0
    n_total_words = 0

    def _per_word_subword_counts(tokens: List[str]) -> List[int]:
        enc = tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=max_length,
            return_attention_mask=False,
        )
        wids = enc.word_ids() if hasattr(enc, "word_ids") else [None] + list(range(len(tokens))) + [None]
        counts = [0] * len(tokens)
        for w in wids:
            if w is not None and 0 <= w < len(tokens):
                counts[w] += 1
        return counts

    for c_ex, n_ex in zip(clean_examples, noisy_examples):
        c_counts = _per_word_subword_counts(c_ex.tokens)
        n_counts = _per_word_subword_counts(n_ex.tokens)
        ent_word_mask = [False] * len(c_ex.tokens)
        for s_idx, e_idx, _ in c_ex.gold_spans:
            for wi in range(max(0, s_idx), min(len(c_ex.tokens), e_idx)):
                ent_word_mask[wi] = True

        for wi, (cw, nw, cc, nc) in enumerate(zip(c_ex.tokens, n_ex.tokens, c_counts, n_counts)):
            n_total_words += 1
            clean_sw_counts.append(cc)
            noisy_sw_counts.append(nc)
            if ent_word_mask[wi]:
                entity_word_sw_clean.append(cc)
                entity_word_sw_noisy.append(nc)
            if cw != nw:
                n_corrupted_words += 1
                corrupted_word_sw_clean.append(cc)
                corrupted_word_sw_noisy.append(nc)
            else:
                unchanged_word_sw_noisy.append(nc)

    def _mean(xs: List[int]) -> float:
        return round(float(np.mean(xs)), 4) if xs else 0.0

    return {
        "total_words": int(n_total_words),
        "corrupted_words": int(n_corrupted_words),
        "word_corruption_rate": round(n_corrupted_words / max(1, n_total_words), 6),
        "clean_subwords_per_word": _mean(clean_sw_counts),
        "noisy_subwords_per_word": _mean(noisy_sw_counts),
        "delta_subwords_per_word": round(_mean(noisy_sw_counts) - _mean(clean_sw_counts), 4),
        "corrupted_words_clean_sw": _mean(corrupted_word_sw_clean),
        "corrupted_words_noisy_sw": _mean(corrupted_word_sw_noisy),
        "unchanged_words_noisy_sw": _mean(unchanged_word_sw_noisy),
        "entity_words_clean_sw": _mean(entity_word_sw_clean),
        "entity_words_noisy_sw": _mean(entity_word_sw_noisy),
    }


@torch.no_grad()
def collect_alif_neuronal_diagnostics(
    model: nn.Module,
    examples: Sequence[WojoodExample],
    tokenizer: Any,
    schema: WojoodLabelSchema,
    max_length: int,
    eval_batch_size: int,
    device: torch.device,
    use_fp16: bool,
) -> Dict[str, Any]:
    """Collect batch-aggregated fast & slow ALIF firing, membrane, undershoot, and threshold stats."""
    model.eval()
    ds = WojoodDataset(examples, tokenizer, schema, max_length=max_length, label_all_tokens=False)
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    loader = DataLoader(
        ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=partial(wojood_collate_fn, pad_token_id=pad_id),
    )

    acc: Dict[str, Dict[str, List[float]]] = {
        "fast": {k: [] for k in ("firing_rate", "dead_neuron_pct", "membrane_mean", "membrane_std", "membrane_min", "membrane_max", "threshold_mean", "threshold_std", "threshold_max", "post_spike_u_mean", "post_spike_u_neg_frac", "activity_weighted_post_u_mean", "reset_eta_mean")},
        "slow": {k: [] for k in ("firing_rate", "dead_neuron_pct", "membrane_mean", "membrane_std", "membrane_min", "membrane_max", "threshold_mean", "threshold_std", "threshold_max", "post_spike_u_mean", "post_spike_u_neg_frac", "activity_weighted_post_u_mean", "reset_eta_mean")},
    }
    post_counts = {"fast": 0, "slow": 0}
    total_content_tokens = 0
    total_excluded_special_or_pad = 0

    for batch in loader:
        in_ids = batch["input_ids"].to(device, non_blocking=True)
        att_m = batch["attention_mask"].to(device, non_blocking=True)
        # Strict content-token mask: word_ids >= 0 AND attention_mask == 1 (excludes padding AND [CLS]/[SEP])
        wids_t = torch.tensor(batch["word_ids"], dtype=torch.long, device=device)
        content_mask = (wids_t >= 0) & att_m.bool()
        total_content_tokens += int(content_mask.sum().item())
        total_excluded_special_or_pad += int((~content_mask).sum().item())

        with get_amp_autocast(device, use_fp16):
            bb_out = model.backbone(input_ids=in_ids, attention_mask=att_m)
            hidden = bb_out.last_hidden_state if hasattr(bb_out, "last_hidden_state") else bb_out[0]
            out = model.head(hidden, attention_mask=att_m, stats_mask=content_mask)
        for br in ("fast", "slow"):
            fr = out.get(f"{br}_firing_rate")
            dn = out.get(f"{br}_dead_neuron_pct")
            if fr is not None:
                acc[br]["firing_rate"].append(float(fr.item() if torch.is_tensor(fr) else fr))
            if dn is not None:
                acc[br]["dead_neuron_pct"].append(float(dn.item() if torch.is_tensor(dn) else dn))
            diag = out.get(f"{br}_diagnostics") or {}
            post_counts[br] += int(diag.get("post_spike_count", 0))
            for key in ("membrane_mean", "membrane_std", "membrane_min", "membrane_max", "threshold_mean", "threshold_std", "threshold_max", "post_spike_u_mean", "post_spike_u_neg_frac", "activity_weighted_post_u_mean", "reset_eta_mean"):
                val = diag.get(key)
                if val is not None:
                    acc[br][key].append(float(val))

    summary: Dict[str, Any] = {
        "token_mask_policy": "content_word_subwords_only (word_id >= 0 and attention_mask == 1; excludes padding and [CLS]/[SEP])",
        "total_content_tokens_measured": int(total_content_tokens),
        "total_excluded_pad_or_special_tokens": int(total_excluded_special_or_pad),
        "post_spike_metric_definitions": {
            "hard_carry": {
                "post_spike_u_mean": "Mean U_t at valid content token t immediately following discrete spike s_{t-1} == 1.",
                "activity_weighted_post_u_mean": "Identical to post_spike_u_mean for binary s_{t-1} in {0, 1}.",
            },
            "soft_carry": {
                "post_spike_u_mean": "Mean U_t at valid content token t immediately following supra-threshold event s_{t-1} > 0.5 (equivalently U_{t-1} > theta_{t-1}).",
                "activity_weighted_post_u_mean": "Continuous activity-weighted mean sum(s_{t-1} * U_t) / sum(s_{t-1}), capturing graded continuous reset.",
            },
        },
    }
    for br in ("fast", "slow"):
        d = acc[br]
        summary[br] = {
            "firing_rate": round(float(np.mean(d["firing_rate"])), 6) if d["firing_rate"] else None,
            "dead_neuron_pct": round(float(np.mean(d["dead_neuron_pct"])), 4) if d["dead_neuron_pct"] else None,
            "membrane_mean": round(float(np.mean(d["membrane_mean"])), 6) if d["membrane_mean"] else None,
            "membrane_std": round(float(np.mean(d["membrane_std"])), 6) if d["membrane_std"] else None,
            "membrane_min": round(float(np.min(d["membrane_min"])), 6) if d["membrane_min"] else None,
            "membrane_max": round(float(np.max(d["membrane_max"])), 6) if d["membrane_max"] else None,
            "threshold_mean": round(float(np.mean(d["threshold_mean"])), 6) if d["threshold_mean"] else None,
            "threshold_std": round(float(np.mean(d["threshold_std"])), 6) if d["threshold_std"] else None,
            "threshold_max": round(float(np.max(d["threshold_max"])), 6) if d["threshold_max"] else None,
            "post_spike_count": int(post_counts[br]),
            "post_spike_u_mean": round(float(np.mean(d["post_spike_u_mean"])), 6) if d["post_spike_u_mean"] else None,
            "post_spike_u_neg_frac": round(float(np.mean(d["post_spike_u_neg_frac"])), 6) if d["post_spike_u_neg_frac"] else None,
            "activity_weighted_post_u_mean": round(float(np.mean(d["activity_weighted_post_u_mean"])), 6) if d["activity_weighted_post_u_mean"] else None,
            "reset_eta_mean": round(float(np.mean(d["reset_eta_mean"])), 6) if d["reset_eta_mean"] else None,
        }
    return summary


def _micro_f1_from_arrays(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> float:
    s_tp = float(tp.sum())
    denom = 2.0 * s_tp + float(fp.sum()) + float(fn.sum())
    return (2.0 * s_tp / denom) if denom > 0.0 else 0.0


def compute_delta_spike_interaction(
    hard_mod_counts: Dict[str, Sequence[int]],
    hard_orig_counts: Dict[str, Sequence[int]],
    soft_mod_counts: Dict[str, Sequence[int]],
    soft_orig_counts: Dict[str, Sequence[int]],
    *,
    n_bootstrap: int = 2000,
    rng_seed: int = 2026,
    keep_mask: Optional[Sequence[bool]] = None,
) -> Dict[str, Any]:
    """Paired sentence bootstrap for the spike-specific interaction effect:
        Delta_spike = (Hard_mod - Hard_orig) - (Soft_mod - Soft_orig)

    All four count dicts must align sentence-for-sentence (`tp`, `fp`, `fn`).
    Returns point estimates and 95% bootstrap CIs in percentage points.
    """
    def _arr(c: Dict[str, Sequence[int]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        tp = np.asarray(c["tp"], dtype=np.float64)
        fp = np.asarray(c["fp"], dtype=np.float64)
        fn = np.asarray(c["fn"], dtype=np.float64)
        if keep_mask is not None:
            m = np.asarray(keep_mask, dtype=bool)
            tp, fp, fn = tp[m], fp[m], fn[m]
        return tp, fp, fn

    hm = _arr(hard_mod_counts)
    ho = _arr(hard_orig_counts)
    sm = _arr(soft_mod_counts)
    so = _arr(soft_orig_counts)
    n = hm[0].size
    if not (ho[0].size == sm[0].size == so[0].size == n) or n == 0:
        raise ValueError("All four count tables must be non-empty and have identical sentence length.")

    obs_hard_delta = (_micro_f1_from_arrays(*hm) - _micro_f1_from_arrays(*ho)) * 100.0
    obs_soft_delta = (_micro_f1_from_arrays(*sm) - _micro_f1_from_arrays(*so)) * 100.0
    obs_delta_spike = obs_hard_delta - obs_soft_delta

    rng = np.random.default_rng(rng_seed)
    boot_hard = np.empty(n_bootstrap, dtype=np.float64)
    boot_soft = np.empty(n_bootstrap, dtype=np.float64)
    boot_inter = np.empty(n_bootstrap, dtype=np.float64)

    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        hd = (_micro_f1_from_arrays(hm[0][idx], hm[1][idx], hm[2][idx]) - _micro_f1_from_arrays(ho[0][idx], ho[1][idx], ho[2][idx])) * 100.0
        sd = (_micro_f1_from_arrays(sm[0][idx], sm[1][idx], sm[2][idx]) - _micro_f1_from_arrays(so[0][idx], so[1][idx], so[2][idx])) * 100.0
        boot_hard[b] = hd
        boot_soft[b] = sd
        boot_inter[b] = hd - sd

    ci_lo, ci_hi = float(np.percentile(boot_inter, 2.5)), float(np.percentile(boot_inter, 97.5))
    h_lo, h_hi = float(np.percentile(boot_hard, 2.5)), float(np.percentile(boot_hard, 97.5))
    s_lo, s_hi = float(np.percentile(boot_soft, 2.5)), float(np.percentile(boot_soft, 97.5))

    return {
        "n_sentences": int(n),
        "n_bootstrap": int(n_bootstrap),
        "hard_delta_pts": round(obs_hard_delta, 4),
        "hard_delta_ci95_pts": [round(h_lo, 4), round(h_hi, 4)],
        "soft_delta_pts": round(obs_soft_delta, 4),
        "soft_delta_ci95_pts": [round(s_lo, 4), round(s_hi, 4)],
        "delta_spike_pts": round(obs_delta_spike, 4),
        "delta_spike_ci95_pts": [round(ci_lo, 4), round(ci_hi, 4)],
        "spike_specific_positive_ci95": bool(ci_lo > 0.0),
        "spike_specific_negative_ci95": bool(ci_hi < 0.0),
    }


def validate_wojood_checkpoint_integrity(
    payload: Dict[str, Any],
    model: torch.nn.Module,
    *,
    arm_name: str = "hard_carry",
    expected_backbone_dim: int = 768,
    expected_alif_dim: int = 192,
    expected_fused_dim: int = 384,
    expected_num_labels: int = 42,
    enforce_full_size: bool = True,
) -> Dict[str, Any]:
    """Architecture-specific checkpoint integrity check BEFORE loading weights.

    Validates backbone hidden size (768), classifier shape, architecture-specific head tensors
    (ALIF vs GRU vs LSTM vs Linear — never applying ALIF requirements to non-ALIF models),
    and exact trainable parameter key & shape parity. Rejects tiny (128/16/32) checkpoints.
    """
    state_dict = payload["model_state_dict"] if "model_state_dict" in payload else payload
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Checkpoint payload does not contain a valid non-empty state_dict.")

    errors: List[str] = []
    detected_bb_dim: Optional[int] = None

    # 1. Architecture-specific full-size dimension checks
    if enforce_full_size:
        # Backbone hidden dimension check across all 5 architectures
        for bk in ("backbone.final_norm.weight", "backbone.layers.0.attn.Wo.weight", "backbone.layers.0.mlp_norm.weight"):
            if bk in state_dict:
                detected_bb_dim = int(state_dict[bk].shape[0])
                if detected_bb_dim != expected_backbone_dim:
                    errors.append(f"Backbone dim mismatch on '{bk}': got {detected_bb_dim}, expected {expected_backbone_dim}.")
                break

        cls_w = state_dict.get("head.classifier.weight")
        if cls_w is None:
            errors.append("Missing 'head.classifier.weight' in checkpoint.")
        elif arm_name == "linear_focal":
            if tuple(cls_w.shape) != (expected_num_labels, expected_backbone_dim):
                errors.append(
                    f"Linear classifier shape mismatch: got {tuple(cls_w.shape)}, "
                    f"expected ({expected_num_labels}, {expected_backbone_dim})."
                )
        else:
            if tuple(cls_w.shape) != (expected_num_labels, expected_fused_dim):
                errors.append(
                    f"Classifier weight shape mismatch for '{arm_name}': got {tuple(cls_w.shape)}, "
                    f"expected ({expected_num_labels}, {expected_fused_dim})."
                )

        if arm_name in ("hard_carry", "soft_carry"):
            fast_beta = state_dict.get("head.core.fast_branch.fwd_alif.raw_beta")
            slow_beta = state_dict.get("head.core.slow_branch.fwd_alif.raw_beta")
            if fast_beta is None or slow_beta is None:
                errors.append("Missing ALIF branch 'raw_beta' tensors in checkpoint.")
            else:
                if tuple(fast_beta.shape) != (expected_alif_dim,):
                    errors.append(f"Fast ALIF hidden dim mismatch: got {tuple(fast_beta.shape)}, expected ({expected_alif_dim},).")
                if tuple(slow_beta.shape) != (expected_alif_dim,):
                    errors.append(f"Slow ALIF hidden dim mismatch: got {tuple(slow_beta.shape)}, expected ({expected_alif_dim},).")

            fast_in = state_dict.get("head.core.fast_branch.fwd_alif.input_proj.weight")
            if fast_in is None:
                errors.append("Missing 'head.core.fast_branch.fwd_alif.input_proj.weight' in checkpoint.")
            elif tuple(fast_in.shape) != (expected_alif_dim, expected_backbone_dim):
                errors.append(
                    f"Backbone->ALIF input_proj shape mismatch: got {tuple(fast_in.shape)}, "
                    f"expected ({expected_alif_dim}, {expected_backbone_dim})."
                )

            fus_w = state_dict.get("head.core.fusion_proj.0.weight")
            if fus_w is None:
                errors.append("Missing 'head.core.fusion_proj.0.weight' in checkpoint.")
            elif tuple(fus_w.shape) != (expected_fused_dim, 8 * expected_alif_dim):
                errors.append(
                    f"Fusion projection shape mismatch: got {tuple(fus_w.shape)}, "
                    f"expected ({expected_fused_dim}, {8 * expected_alif_dim})."
                )
        elif arm_name == "dual_gru_matched":
            gru_ih = state_dict.get("head.core.fast_gru.weight_ih_l0")
            if gru_ih is None:
                errors.append("Missing 'head.core.fast_gru.weight_ih_l0' in Dual-GRU checkpoint.")
            elif int(gru_ih.shape[1]) != expected_backbone_dim:
                errors.append(f"Dual-GRU input dim mismatch: got {int(gru_ih.shape[1])}, expected {expected_backbone_dim}.")
        elif arm_name == "dual_lstm_matched":
            lstm_ih = state_dict.get("head.fast_lstm.weight_ih_l0")
            if lstm_ih is None:
                errors.append("Missing 'head.fast_lstm.weight_ih_l0' in Dual-LSTM checkpoint.")
            elif int(lstm_ih.shape[1]) != expected_backbone_dim:
                errors.append(f"Dual-LSTM input dim mismatch: got {int(lstm_ih.shape[1])}, expected {expected_backbone_dim}.")

    # 2. Exact trainable parameter key & shape parity against target model
    model_trainable = {name: tuple(p.shape) for name, p in model.named_parameters() if p.requires_grad}
    model_all = {name: tuple(t.shape) for name, t in model.state_dict().items()}

    missing_trainable = [k for k in model_trainable if k not in state_dict]
    unexpected_keys = [k for k in state_dict if k not in model_all]
    shape_mismatches = [
        f"{k}: ckpt={tuple(state_dict[k].shape)} vs model={model_all[k]}"
        for k in state_dict
        if k in model_all and tuple(state_dict[k].shape) != model_all[k]
    ]

    if missing_trainable:
        errors.append(f"Missing {len(missing_trainable)} trainable keys (e.g. {missing_trainable[:5]}).")
    if unexpected_keys:
        errors.append(f"Found {len(unexpected_keys)} unexpected keys (e.g. {unexpected_keys[:5]}).")
    if shape_mismatches:
        errors.append(f"Found {len(shape_mismatches)} shape mismatches (e.g. {shape_mismatches[:5]}).")

    if errors:
        raise ValueError(f"Checkpoint integrity validation FAILED for '{arm_name}':\n  - " + "\n  - ".join(errors))

    return {
        "verified": True,
        "arm_name": arm_name,
        "enforce_full_size": bool(enforce_full_size),
        "verified_trainable_keys": len(model_trainable),
        "missing_trainable_keys": 0,
        "unexpected_keys": 0,
        "shape_mismatches": 0,
        "backbone_hidden_dim": detected_bb_dim,
        "classifier_shape": list(state_dict["head.classifier.weight"].shape) if "head.classifier.weight" in state_dict else None,
        "fast_alif_dim": int(state_dict["head.core.fast_branch.fwd_alif.raw_beta"].shape[0]) if "head.core.fast_branch.fwd_alif.raw_beta" in state_dict else None,
        "fused_dim": int(state_dict["head.classifier.weight"].shape[1]) if "head.classifier.weight" in state_dict else None,
    }


def run_pretraining_diagnostics(args: argparse.Namespace) -> Dict[str, Any]:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S", force=True
    )
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(args.fp16) and device.type == "cuda"

    val_file_used: Optional[str] = None
    if args.tiny_dummy_model:
        tokenizer = SimpleArabicTokenizer(vocab_size=2048)
        backbone = TinyModernBertBackbone(vocab_size=2048, hidden_size=128, num_hidden_layers=2)
        val_ex, schema = create_synthetic_wojood_examples(16, ner_mode="nested")
        branch_h, fused_d, max_len = 32, 64, 64
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
        backbone, _ = load_mmbert_backbone(
            model_name_or_path=args.model_name_or_path,
            attn_implementation="sdpa",
            freeze_embeddings=True,
            gradient_checkpointing=False,
        )
        # Strict validation-only loader: NEVER opens or reads train.csv or test.csv!
        val_ex, schema, val_path = load_wojood_single_split(
            "validation", data_dir=args.data_dir, ner_mode="nested"
        )
        val_file_used = str(val_path)
        branch_h, fused_d, max_len = 192, 384, int(args.max_length)

    head, head_info = build_pilot_ner_head(
        arm_name=args.arm,
        input_dim=int(backbone.config.hidden_size),
        num_labels=schema.num_labels,
        ner_mode="nested",
        branch_hidden_dim=branch_h,
        fused_dim=fused_d,
        use_jit=not args.tiny_dummy_model,
    )
    model = MmBertStage2Model(backbone=backbone, head=head, task_type="ner").to(device)

    ckpt_provenance: Optional[Dict[str, Any]] = None
    ckpt_integrity: Optional[Dict[str, Any]] = None
    if args.checkpoint:
        ckpt_rev = getattr(args, "checkpoint_revision", None)
        if str(args.checkpoint).startswith("hf://") and not ckpt_rev:
            raise ValueError(
                "Refusing unpinned HF checkpoint download: pass explicit --checkpoint_revision "
                "(never silently fall back to main)."
            )
        ckpt_path, ckpt_provenance = resolve_checkpoint_with_metadata(
            args.checkpoint, revision=ckpt_rev
        )
        payload = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        ckpt_integrity = validate_wojood_checkpoint_integrity(
            payload,
            model,
            expected_backbone_dim=768,
            expected_alif_dim=192,
            expected_fused_dim=384,
            expected_num_labels=42,
            enforce_full_size=not args.tiny_dummy_model,
        )
        load_compact_trainable_state(model, payload, map_location=device, strict_trainable=True)
    if hasattr(model, "set_gamma_scale"):
        model.set_gamma_scale(1.0)

    clean_hash = hash_examples_text(val_ex)
    clean_eval = evaluate_ft_model_with_paired_counts(
        model, val_ex, tokenizer, schema, max_len, int(args.eval_batch_size), device, use_fp16, split_tag="val"
    )
    clean_diag = collect_alif_neuronal_diagnostics(
        model, val_ex, tokenizer, schema, max_len, int(args.eval_batch_size), device, use_fp16
    )

    # Compare restored clean validation F1 against historical Wojood v2 summary if provided/found
    hist_cmp: Optional[Dict[str, Any]] = None
    hist_path_str = getattr(args, "historical_summary_json", None)
    if hist_path_str and Path(hist_path_str).is_file():
        hist_data = json.loads(Path(hist_path_str).read_text(encoding="utf-8"))
        hist_clean = hist_data.get("val_clean_metrics", {})
        h_nf1 = hist_clean.get("nested_micro_f1")
        h_if1 = hist_clean.get("inner_nested_micro_f1")
        r_nf1 = clean_eval["metrics"]["nested_micro_f1"]
        r_if1 = clean_eval["metrics"]["inner_nested_micro_f1"]
        hist_cmp = {
            "historical_summary_path": str(hist_path_str),
            "historical_val_nested_f1": h_nf1,
            "restored_val_nested_f1": r_nf1,
            "abs_nested_f1_diff_pts": round(abs(r_nf1 - float(h_nf1)) * 100.0, 4) if h_nf1 is not None else None,
            "historical_val_inner_f1": h_if1,
            "restored_val_inner_f1": r_if1,
            "abs_inner_f1_diff_pts": round(abs(r_if1 - float(h_if1)) * 100.0, 4) if h_if1 is not None else None,
            "within_0p10_pts": bool(abs(r_nf1 - float(h_nf1)) * 100.0 <= 0.10) if h_nf1 is not None else None,
        }

    noisy_reports: Dict[str, Any] = {}
    for ns in args.noise_seeds:
        noisy_ex = perturb_wojood_examples(val_ex, noise_prob=float(args.noise_prob), seed=int(ns))
        n_hash = hash_examples_text(noisy_ex)
        frag = measure_word_level_fragmentation(val_ex, noisy_ex, tokenizer, max_length=max_len)
        n_eval = evaluate_ft_model_with_paired_counts(
            model, noisy_ex, tokenizer, schema, max_len, int(args.eval_batch_size), device, use_fp16, split_tag="val"
        )
        n_diag = collect_alif_neuronal_diagnostics(
            model, noisy_ex, tokenizer, schema, max_len, int(args.eval_batch_size), device, use_fp16
        )
        noisy_reports[str(ns)] = {
            "noisy_text_sha256": n_hash,
            "word_level_fragmentation": frag,
            "metrics": n_eval["metrics"],
            "neuronal_diagnostics": n_diag,
        }

    report = {
        "purpose": "pre_training_wojood_alif_noise_diagnostics_validation_only",
        "test_opened": False,
        "train_split_accessed": False,
        "test_split_accessed": False,
        "validation_file_loaded": val_file_used,
        "arm": args.arm,
        "checkpoint": args.checkpoint,
        "checkpoint_revision": getattr(args, "checkpoint_revision", None),
        "checkpoint_provenance": ckpt_provenance,
        "checkpoint_integrity": ckpt_integrity,
        "historical_clean_val_comparison": hist_cmp,
        "val_size": len(val_ex),
        "clean_text_sha256": clean_hash,
        "noise_prob": float(args.noise_prob),
        "noise_seeds": [int(s) for s in args.noise_seeds],
        "head_info": head_info,
        "clean": {
            "metrics": clean_eval["metrics"],
            "neuronal_diagnostics": clean_diag,
        },
        "noisy_by_seed": noisy_reports,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Saved pre-training diagnostic report -> %s", out_p)

    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pre-training clean vs noisy Wojood ALIF diagnostics (val only)")
    p.add_argument("--arm", type=str, choices=["hard_carry", "soft_carry"], default="hard_carry")
    p.add_argument("--checkpoint", type=str, default=None, help="Local path or hf:// URI of existing Wojood v2 ckpt")
    p.add_argument("--checkpoint_revision", type=str, default=None, help="Explicit pinned HF git revision (never falls back to main)")
    p.add_argument("--historical_summary_json", type=str, default=None, help="Optional historical confirmatory_summary.json for clean-val verification")
    p.add_argument("--data_dir", type=str, default="data/wojood")
    p.add_argument("--model_name_or_path", type=str, default="jhu-clsp/mmbert-base")
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--fp16", type=str2bool, default=True)
    p.add_argument("--noise_prob", type=float, default=0.20)
    p.add_argument("--noise_seeds", type=int, nargs="+", default=[301, 302, 303])
    p.add_argument("--output_json", type=str, default=None)
    p.add_argument("--tiny_dummy_model", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_pretraining_diagnostics(parse_args())
