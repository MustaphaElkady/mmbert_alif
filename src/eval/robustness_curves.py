"""Systematic Multi-Severity Arabic Orthographic Robustness Curve Evaluator.

Evaluates p in [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30] x noise seeds [301, 302, 303]
across:
- Existing Wojood 1.1 checkpoints (explicitly tagged `post_hoc_exploratory_robustness`)
- Newly trained ANERcorp checkpoints
- Newly trained WikiANN Arabic checkpoints

Key guarantees:
- Reuses exact `perturb_wojood_examples` (`legacy_exact_v1`) so p=0.20 is bit-for-bit
  identical to historical Wojood Confirmatory v2 evaluations.
- Fingerprints corrupted inputs (SHA-256) so all 5 arms receive identical inputs.
- Audits realized token & character corruption rates separately for entity vs non-entity tokens.
- Computes higher-is-better trapezoidal robustness areas:
    AURC         = integral_{0}^{0.30} F1(p) dp
    nAURC        = AURC / 0.30
    RelativeAURC = integral_{0}^{0.30} [F1(p) / F1(0)] dp / 0.30
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.flat_ner_loader import (
    FlatNERExample,
    WIKIANN_AR_PINNED_REVISION,
    load_anercorp_camellab,
    load_wikiann_ar,
)
from src.data.wojood_loader import WojoodExample, load_wojood_splits
from src.eval.arabic_robustness import perturb_wojood_examples
from src.eval.flat_ner_confirmatory_ft import CONFIRMATORY_ARMS, evaluate_flat_ner_with_paired_counts
from src.eval.flat_ner_manifest import compute_flat_deoverlap_masks
from src.eval.wojood_confirmatory_ft import evaluate_ft_model_with_paired_counts
from src.eval.wojood_data_manifest import compute_deoverlap_masks
from src.models.heads.control_heads import MmBertStage2Model, build_pilot_ner_head
from src.models.mmbert_baseline import load_mmbert_backbone
from src.utils.hf_checkpoint import load_compact_trainable_state, resolve_checkpoint_path

logger = logging.getLogger("robustness_curves")

DEFAULT_NOISE_GRID = (0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
DEFAULT_NOISE_SEEDS = (301, 302, 303)
DEFAULT_TRAIN_SEEDS = (42, 102, 202)


def compute_robustness_curve_metrics(
    noise_levels: Sequence[float],
    f1_values: Sequence[float],
) -> Dict[str, Any]:
    """Compute D(p), R(p), AURC, nAURC, and RelativeAURC via trapezoidal integration.

    Units:
    - `f1_values` in [0, 1] (or [0, 100]; both scale identically — we standardize to [0, 100] pts).
    - Higher AURC / nAURC / RelativeAURC is better (distinct from risk-coverage AURC).
    """
    p_arr = np.asarray(noise_levels, dtype=np.float64)
    f_arr = np.asarray(f1_values, dtype=np.float64)
    order = np.argsort(p_arr)
    p_arr = p_arr[order]
    f_arr = f_arr[order]

    p_span = float(p_arr[-1] - p_arr[0]) if p_arr.size >= 2 else 1.0
    f0 = float(f_arr[0])
    d_arr = f0 - f_arr
    r_arr = (f_arr / f0) if f0 > 0.0 else np.zeros_like(f_arr)

    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    aurc = float(_trapz(f_arr, p_arr))
    naurc = aurc / p_span if p_span > 0.0 else 0.0
    rel_aurc = float(_trapz(r_arr, p_arr)) / p_span if p_span > 0.0 else 0.0

    return {
        "noise_levels": [round(float(x), 4) for x in p_arr],
        "f1_curve": [round(float(x), 6) for x in f_arr],
        "degradation_D_curve": [round(float(x), 6) for x in d_arr],
        "retention_R_curve": [round(float(x), 6) for x in r_arr],
        "p_span": round(p_span, 4),
        "aurc": round(aurc, 6),
        "naurc": round(naurc, 6),
        "relative_aurc": round(rel_aurc, 6),
        "convention": "higher_is_better_trapezoidal_integration",
    }


def audit_realized_corruption_rates(
    clean_examples: Sequence[Any],
    noisy_examples: Sequence[Any],
) -> Dict[str, Any]:
    """Measure eligible chars, changed chars/words, entity vs non-entity rates, and SHA-256 fingerprints."""
    ent_tok_tot = ent_tok_mod = 0
    non_tok_tot = non_tok_mod = 0
    ent_chr_tot = ent_chr_mod = 0
    non_chr_tot = non_chr_mod = 0
    eligible_chars = 0
    h = hashlib.sha256()
    sid_h = hashlib.sha256()

    for idx_ex, (cex, nex) in enumerate(zip(clean_examples, noisy_examples)):
        ent_positions = set()
        for s, e, _ in cex.gold_spans:
            for pos in range(int(s), int(e)):
                ent_positions.add(pos)

        sid = getattr(cex, "example_id", f"ex_{idx_ex:05d}")
        sid_h.update(f"{sid}\n".encode("utf-8"))
        h.update((" ".join(nex.tokens) + "\n").encode("utf-8"))
        for idx, (ct, nt) in enumerate(zip(cex.tokens, nex.tokens)):
            is_ent = idx in ent_positions
            changed = ct != nt
            eligible_chars += sum(1 for ch in ct if "\u0621" <= ch <= "\u065F" or ch == "\u0670")
            max_c = max(len(ct), len(nt))
            char_diffs = sum(1 for a, b in zip(ct, nt) if a != b) + abs(len(ct) - len(nt))
            if is_ent:
                ent_tok_tot += 1
                ent_tok_mod += int(changed)
                ent_chr_tot += max_c
                ent_chr_mod += char_diffs
            else:
                non_tok_tot += 1
                non_tok_mod += int(changed)
                non_chr_tot += max_c
                non_chr_mod += char_diffs

    tot_tok = ent_tok_tot + non_tok_tot
    tot_mod = ent_tok_mod + non_tok_mod
    tot_chr_mod = ent_chr_mod + non_chr_mod
    tot_chr = ent_chr_tot + non_chr_tot
    return {
        "noise_mask_structure": "independent_draws_per_severity_preserving_legacy_p20",
        "sentence_ids_sha256": sid_h.hexdigest(),
        "corrupted_text_sha256": h.hexdigest(),
        "eligible_chars": int(eligible_chars),
        "changed_chars": int(tot_chr_mod),
        "changed_words": int(tot_mod),
        "changed_entity_words": int(ent_tok_mod),
        "changed_non_entity_words": int(non_tok_mod),
        "overall_word_corruption_rate": round(tot_mod / max(1, tot_tok), 6),
        "overall_char_corruption_rate": round(tot_chr_mod / max(1, tot_chr), 6),
        "entity_word_corruption_rate": round(ent_tok_mod / max(1, ent_tok_tot), 6),
        "non_entity_word_corruption_rate": round(non_tok_mod / max(1, non_tok_tot), 6),
        "entity_char_diff_rate": round(ent_chr_mod / max(1, ent_chr_tot), 6),
        "non_entity_char_diff_rate": round(non_chr_mod / max(1, non_chr_tot), 6),
        "entity_tokens_total": int(ent_tok_tot),
        "non_entity_tokens_total": int(non_tok_tot),
    }


def audit_noise_tokenization_truncation(
    examples: Sequence[Any],
    tokenizer: Any,
    max_length: int = 512,
) -> Dict[str, Any]:
    """Audit subword fragmentation ratio and retained gold entities after truncation."""
    total_words = 0
    total_subwords = 0
    truncated_sents = 0
    retained_entities = 0
    total_entities = 0
    for ex in examples:
        enc = tokenizer(
            ex.tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=max_length,
            return_attention_mask=False,
        )
        wids = [w for w in enc.word_ids() if w is not None]
        total_words += len(ex.tokens)
        total_subwords += len(wids)
        max_kept = max(wids) if wids else -1
        if max_kept < len(ex.tokens) - 1:
            truncated_sents += 1
        for s, e, _ in ex.gold_spans:
            total_entities += 1
            if e - 1 <= max_kept:
                retained_entities += 1
    return {
        "subwords_per_word": round(total_subwords / max(1, total_words), 4),
        "truncated_sentences": int(truncated_sents),
        "total_gold_entities": int(total_entities),
        "retained_gold_entities": int(retained_entities),
        "retained_entity_rate": round(retained_entities / max(1, total_entities), 6),
    }


def build_shared_corrupted_suite(
    examples: Sequence[Any],
    noise_levels: Sequence[float] = DEFAULT_NOISE_GRID,
    noise_seeds: Sequence[int] = DEFAULT_NOISE_SEEDS,
) -> Tuple[Dict[str, Dict[str, List[Any]]], Dict[str, Any]]:
    """Pre-generate deterministic corrupted copies ONCE so all arms receive identical inputs."""
    suite: Dict[str, Dict[str, List[Any]]] = {}
    audit: Dict[str, Any] = {}
    for p in noise_levels:
        p_key = f"{float(p):.2f}"
        suite[p_key] = {}
        audit[p_key] = {}
        if float(p) == 0.0:
            suite[p_key]["0"] = list(examples)
            audit[p_key]["0"] = audit_realized_corruption_rates(examples, examples)
        else:
            for ns in noise_seeds:
                ns_key = str(int(ns))
                corrupted = perturb_wojood_examples(examples, noise_prob=float(p), seed=int(ns))
                suite[p_key][ns_key] = corrupted
                audit[p_key][ns_key] = audit_realized_corruption_rates(examples, corrupted)
    return suite, audit


def run_robustness_curve_evaluation(args: argparse.Namespace) -> Dict[str, Any]:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S", force=True
    )
    t0 = time.perf_counter()
    out_dir = Path(args.output_dir) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    backbone, _ = load_mmbert_backbone(
        model_name_or_path=args.model_name_or_path,
        attn_implementation="sdpa",
        freeze_embeddings=True,
        gradient_checkpointing=False,
    )
    hidden_size = int(backbone.config.hidden_size)

    if args.dataset == "wojood":
        splits, schema = load_wojood_splits(data_dir=args.data_dir, ner_mode="nested")
        train_ex, val_ex, test_ex = splits["train"], splits["validation"], splits["test"]
        eval_ex = test_ex if args.split == "test" else val_ex
        deov_cons = compute_deoverlap_masks(train_ex, val_ex, test_ex, policy="conservative")
        deov_ext = compute_deoverlap_masks(train_ex, val_ex, test_ex, policy="extended")
        sp_key = "test" if args.split == "test" else "validation"
        mask_cons = deov_cons[sp_key]["keep_mask"]
        mask_ext = deov_ext[sp_key]["keep_mask"]
        ner_mode = "nested"
        analysis_tag = "post_hoc_exploratory_robustness"
    else:
        if args.dataset == "anercorp":
            splits, schema, _ = load_anercorp_camellab(args.data_dir)
        else:
            splits, schema, _ = load_wikiann_ar(revision=args.wikiann_revision)
        train_ex, val_ex, test_ex = splits["train"], splits["validation"], splits["test"]
        eval_ex = test_ex if args.split == "test" else val_ex
        deov_cons = compute_flat_deoverlap_masks(train_ex, val_ex, test_ex, policy="conservative")
        deov_ext = compute_flat_deoverlap_masks(train_ex, val_ex, test_ex, policy="extended")
        sp_key = "test" if args.split == "test" else "validation"
        mask_cons = deov_cons[sp_key]["keep_mask"]
        mask_ext = deov_ext[sp_key]["keep_mask"]
        ner_mode = "flat"
        analysis_tag = "locked_test_robustness" if args.split == "test" else "validation_robustness"

    noise_levels = [float(p) for p in args.noise_levels]
    noise_seeds = [int(ns) for ns in args.noise_seeds]
    suite, corruption_audit = build_shared_corrupted_suite(eval_ex, noise_levels=noise_levels, noise_seeds=noise_seeds)

    arms = list(args.arms)
    seeds = [int(s) for s in args.seeds]
    all_curves: Dict[str, Any] = {}

    for arm in arms:
        all_curves[arm] = {}
        for seed in seeds:
            ckpt_uri = args.checkpoint_template.format(arm=arm, seed=seed)
            ckpt_path = resolve_checkpoint_path(ckpt_uri)
            payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

            head, _ = build_pilot_ner_head(
                arm_name=arm,
                input_dim=hidden_size,
                num_labels=schema.num_labels,
                ner_mode=ner_mode,
                branch_hidden_dim=192,
                fused_dim=384,
                dropout=0.1,
                pos_weight=2.0 if ner_mode == "nested" else 1.0,
                focal_gamma=1.0,
                use_jit=True,
            )
            model = MmBertStage2Model(backbone=backbone, head=head, task_type="ner").to(device)
            load_compact_trainable_state(model, payload, map_location=device, strict_trainable=False)
            if hasattr(model, "set_gamma_scale"):
                model.set_gamma_scale(1.0)

            seed_counts: Dict[str, Dict[str, Any]] = {}
            mean_f1_by_p: List[float] = []
            for p in noise_levels:
                p_key = f"{p:.2f}"
                seed_counts[p_key] = {}
                p_f1s: List[float] = []
                for ns_key, ex_list in suite[p_key].items():
                    if ner_mode == "nested":
                        res = evaluate_ft_model_with_paired_counts(
                            model, ex_list, tokenizer, schema, args.max_length, args.eval_batch_size,
                            device, use_fp16, split_tag=args.split
                        )
                        p_f1s.append(float(res["metrics"]["nested_micro_f1"]) * 100.0)
                    else:
                        res = evaluate_flat_ner_with_paired_counts(
                            model, ex_list, tokenizer, schema, args.max_length, args.eval_batch_size,
                            device, use_fp16, split_tag=args.split
                        )
                        p_f1s.append(float(res["metrics"]["micro_f1"]) * 100.0)
                    seed_counts[p_key][ns_key] = res["paired_counts"]
                mean_f1_by_p.append(float(np.mean(p_f1s)))

            curve_metrics = compute_robustness_curve_metrics(noise_levels, mean_f1_by_p)
            all_curves[arm][str(seed)] = curve_metrics

            gz_path = out_dir / f"{arm}_seed{seed}_{args.split}_curve_counts.json.gz"
            with gzip.open(gz_path, "wt", encoding="utf-8") as gz:
                json.dump(
                    {
                        "dataset": args.dataset,
                        "analysis_type": analysis_tag,
                        "split": args.split,
                        "arm": arm,
                        "train_seed": seed,
                        "checkpoint_uri": ckpt_uri,
                        "noise_policy": "legacy_exact_v1",
                        "keep_mask_conservative": mask_cons,
                        "keep_mask_extended": mask_ext,
                        "counts_by_p": seed_counts,
                    },
                    gz,
                )
            logger.info(
                "[%s|%s|seed=%d] nAURC=%.2f | RelAURC=%.4f | p=0.00=%.2f%% -> p=0.30=%.2f%%",
                args.dataset, arm, seed, curve_metrics["naurc"], curve_metrics["relative_aurc"],
                mean_f1_by_p[0], mean_f1_by_p[-1],
            )

    summary = {
        "dataset": args.dataset,
        "analysis_type": analysis_tag,
        "split": args.split,
        "noise_policy": "legacy_exact_v1",
        "noise_levels": noise_levels,
        "noise_seeds": noise_seeds,
        "corruption_audit": corruption_audit,
        "curves_official": all_curves,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    with open(out_dir / f"robustness_curves_{args.split}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Systematic Multi-Severity Robustness Curve Evaluator")
    parser.add_argument("--dataset", type=str, choices=["wojood", "anercorp", "wikiann_ar"], required=True)
    parser.add_argument("--split", type=str, choices=["val", "test"], default="test")
    parser.add_argument("--data_dir", type=str, default="data/wojood")
    parser.add_argument("--wikiann_revision", type=str, default=WIKIANN_AR_PINNED_REVISION)
    parser.add_argument("--model_name_or_path", type=str, default="jhu-clsp/mmbert-base")
    parser.add_argument("--checkpoint_template", type=str, required=True)
    parser.add_argument("--arms", type=str, nargs="+", default=list(CONFIRMATORY_ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_TRAIN_SEEDS))
    parser.add_argument("--noise_levels", type=float, nargs="+", default=list(DEFAULT_NOISE_GRID))
    parser.add_argument("--noise_seeds", type=int, nargs="+", default=list(DEFAULT_NOISE_SEEDS))
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--output_dir", type=str, default="results/robustness_curves_v1")
    args = parser.parse_args()
    run_robustness_curve_evaluation(args)


if __name__ == "__main__":
    main()
