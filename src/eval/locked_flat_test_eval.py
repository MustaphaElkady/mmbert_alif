"""Unified Locked Held-Out Test Evaluation Workflow for Flat Arabic NER (ANERcorp & WikiANN ar).

Evaluates all 5 arms x 3 training seeds in ONE unified, non-redundant pass:
- Clean (p=0.00) computed ONCE per checkpoint (never duplicated across noise seeds).
- Noise grid p in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30] x noise seeds [301, 302, 303].
- Predictions computed ONCE per (checkpoint, p, noise_seed) and reused across
  `official`, `conservative`, and `extended` overlap policies.
- Verifies all 15 checkpoints and writes a frozen `locked_eval_manifest.json` (with
  SHA-256 checkpoint & dataset fingerprints, git commit, metric & comparison definitions)
  BEFORE opening test labels.
- Supports safe recovery from interrupted runs (`--resume True`) without mutating the frozen protocol.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.flat_ner_loader import (
    WIKIANN_AR_PINNED_REVISION,
    load_anercorp_camellab,
    load_wikiann_ar,
)
from src.eval.cross_dataset_stats import ALL_PAIRS, PRIMARY_PAIR, analyze_curve_directory
from src.eval.flat_ner_confirmatory_ft import (
    CONFIRMATORY_ARMS,
    evaluate_flat_ner_with_paired_counts,
)
from src.eval.flat_ner_manifest import build_flat_ner_manifest, compute_flat_deoverlap_masks
from src.eval.robustness_curves import (
    DEFAULT_NOISE_GRID,
    DEFAULT_NOISE_SEEDS,
    DEFAULT_TRAIN_SEEDS,
    build_shared_corrupted_suite,
    compute_robustness_curve_metrics,
)
from src.eval.wojood_confirmatory_ft import _collect_dependency_versions, _get_git_commit
from src.models.heads.control_heads import MmBertStage2Model, build_pilot_ner_head
from src.models.mmbert_baseline import load_mmbert_backbone
from src.utils.hf_checkpoint import load_compact_trainable_state, resolve_checkpoint_path

logger = logging.getLogger("locked_flat_test_eval")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_and_freeze_manifest(
    dataset: str,
    arms: Sequence[str],
    seeds: Sequence[int],
    checkpoint_template: str,
    dataset_composite_sha256: str,
    noise_levels: Sequence[float],
    noise_seeds: Sequence[int],
    output_dir: Path,
) -> Dict[str, Any]:
    """Verify all 15 expected checkpoints exist BEFORE opening test labels and freeze manifest."""
    ckpt_fingerprints: Dict[str, Dict[str, Any]] = {}
    missing: List[str] = []
    for arm in arms:
        for seed in seeds:
            key = f"{arm}_seed{seed}"
            uri = checkpoint_template.format(arm=arm, seed=seed)
            try:
                resolved = Path(resolve_checkpoint_path(uri))
                if not resolved.is_file():
                    missing.append(uri)
                    continue
                ckpt_fingerprints[key] = {
                    "uri": uri,
                    "resolved_path": str(resolved),
                    "size_bytes": int(resolved.stat().st_size),
                    "sha256": _sha256_file(resolved),
                }
            except Exception:
                missing.append(uri)

    if missing:
        raise FileNotFoundError(
            f"Refusing to open locked held-out test set for '{dataset}': "
            f"{len(missing)}/{len(arms) * len(seeds)} expected checkpoints are missing:\n  "
            + "\n  ".join(missing)
        )

    manifest = {
        "protocol": "unified_locked_heldout_test_eval_v1",
        "locked_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset,
        "git_commit": _get_git_commit(),
        "dependency_versions": _collect_dependency_versions(),
        "dataset_composite_text_sha256": dataset_composite_sha256,
        "arms": list(arms),
        "training_seeds": [int(s) for s in seeds],
        "noise_policy": "legacy_exact_v1",
        "noise_levels": [float(p) for p in noise_levels],
        "noise_seeds": [int(ns) for ns in noise_seeds],
        "evaluation_policies": ["official", "conservative", "extended"],
        "metric_definitions": {
            "primary_internal": "strict_iob2_entity_micro_f1 (seqeval mode='strict', scheme=IOB2; no silent repair)",
            "benchmark_compatible": "conll_entity_micro_f1 (default seqeval)",
            "robustness_areas": "trapezoidal AURC, nAURC=AURC/0.30, RelativeAURC (higher is better)",
        },
        "statistical_protocol": {
            "n_bootstrap": 5000,
            "confidence_level": 0.95,
            "practical_equivalence_margin_f1_pts": 0.50,
            "primary_comparison": f"{PRIMARY_PAIR[0]}_vs_{PRIMARY_PAIR[1]}@p=0.20",
            "secondary_comparisons": [f"{a}_vs_{b}" for a, b in ALL_PAIRS if (a, b) != PRIMARY_PAIR],
            "multiplicity_adjustment": "Holm-Bonferroni across 6 secondary comparisons per dataset",
        },
        "checkpoint_fingerprints": ckpt_fingerprints,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    m_path = output_dir / "locked_eval_manifest.json"
    if not m_path.is_file():
        with open(m_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def run_unified_locked_test(args: argparse.Namespace) -> Dict[str, Any]:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S", force=True
    )
    t0 = time.perf_counter()
    out_dir = Path(args.output_dir) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "anercorp":
        splits, schema, prov = load_anercorp_camellab(args.data_dir)
    else:
        splits, schema, prov = load_wikiann_ar(revision=args.wikiann_revision)

    train_ex, val_ex, test_ex = splits["train"], splits["validation"], splits["test"]
    data_manifest = build_flat_ner_manifest(
        dataset_name=args.dataset,
        splits=splits,
        schema_dict=schema.to_dict(),
        provenance=prov,
        audit_test_labels=False,  # stays False until all 15 checkpoints are verified!
    )

    # Gate 1: Verify ALL 15 checkpoints & freeze locked_eval_manifest.json BEFORE opening test labels
    locked_manifest = verify_and_freeze_manifest(
        dataset=args.dataset,
        arms=args.arms,
        seeds=args.seeds,
        checkpoint_template=args.checkpoint_template,
        dataset_composite_sha256=data_manifest["composite_text_sha256"],
        noise_levels=args.noise_levels,
        noise_seeds=args.noise_seeds,
        output_dir=out_dir,
    )

    # Gate 2: Now that protocol & all 15 checkpoints are verified, open test labels for locked evaluation
    build_flat_ner_manifest(
        dataset_name=args.dataset,
        splits=splits,
        schema_dict=schema.to_dict(),
        provenance=prov,
        audit_test_labels=True,
        output_json=out_dir / f"{args.dataset}_locked_test_manifest.json",
    )
    deov_cons = compute_flat_deoverlap_masks(train_ex, val_ex, test_ex, policy="conservative", audit_test_conflicts=True)
    deov_ext = compute_flat_deoverlap_masks(train_ex, val_ex, test_ex, policy="extended", audit_test_conflicts=True)
    mask_cons = deov_cons["test"]["keep_mask"]
    mask_ext = deov_ext["test"]["keep_mask"]

    noise_levels = [float(p) for p in args.noise_levels]
    noise_seeds = [int(ns) for ns in args.noise_seeds]
    suite, corruption_audit = build_shared_corrupted_suite(test_ex, noise_levels=noise_levels, noise_seeds=noise_seeds)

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

    all_curves: Dict[str, Any] = {}
    for arm in args.arms:
        all_curves[arm] = {}
        for seed in args.seeds:
            gz_path = out_dir / f"{arm}_seed{seed}_test_curve_counts.json.gz"
            if args.resume and gz_path.is_file():
                logger.info("[RESUME] Verified completed locked test counts exist -> %s", gz_path)
                with gzip.open(gz_path, "rt", encoding="utf-8") as gz:
                    existing = json.load(gz)
                all_curves[arm][str(seed)] = existing["curve_metrics_official"]
                continue

            ckpt_info = locked_manifest["checkpoint_fingerprints"][f"{arm}_seed{seed}"]
            payload = torch.load(ckpt_info["resolved_path"], map_location="cpu", weights_only=False)
            head, _ = build_pilot_ner_head(
                arm_name=arm,
                input_dim=hidden_size,
                num_labels=schema.num_labels,
                ner_mode="flat",
                branch_hidden_dim=192,
                fused_dim=384,
                dropout=0.1,
                pos_weight=1.0,
                focal_gamma=1.0,
                use_jit=True,
            )
            model = MmBertStage2Model(backbone=backbone, head=head, task_type="ner").to(device)
            load_compact_trainable_state(model, payload, map_location=device, strict_trainable=False)
            if hasattr(model, "set_gamma_scale"):
                model.set_gamma_scale(1.0)

            counts_by_p: Dict[str, Dict[str, Any]] = {}
            inv_rates_by_p: Dict[str, float] = {}
            mean_f1_by_p: List[float] = []
            for p in noise_levels:
                p_key = f"{p:.2f}"
                counts_by_p[p_key] = {}
                p_f1s: List[float] = []
                p_invs: List[float] = []
                for ns_key, ex_list in suite[p_key].items():
                    res = evaluate_flat_ner_with_paired_counts(
                        model, ex_list, tokenizer, schema, args.max_length, args.eval_batch_size,
                        device, use_fp16, split_tag="test"
                    )
                    counts_by_p[p_key][ns_key] = res["paired_counts"]
                    p_f1s.append(float(res["metrics"]["micro_f1"]) * 100.0)
                    p_invs.append(float(res["metrics"]["pred_invalid_transition_rate"]))
                mean_f1_by_p.append(float(np.mean(p_f1s)))
                inv_rates_by_p[p_key] = round(float(np.mean(p_invs)), 6)

            curve_m = compute_robustness_curve_metrics(noise_levels, mean_f1_by_p)
            all_curves[arm][str(seed)] = curve_m
            with gzip.open(gz_path, "wt", encoding="utf-8") as gz:
                json.dump(
                    {
                        "dataset": args.dataset,
                        "analysis_type": "locked_heldout_test_confirmatory",
                        "split": "test",
                        "arm": arm,
                        "train_seed": int(seed),
                        "checkpoint_sha256": ckpt_info["sha256"],
                        "noise_policy": "legacy_exact_v1",
                        "keep_mask_conservative": mask_cons,
                        "keep_mask_extended": mask_ext,
                        "invalid_transition_rate_by_p": inv_rates_by_p,
                        "curve_metrics_official": curve_m,
                        "counts_by_p": counts_by_p,
                    },
                    gz,
                )

    summary = {
        "dataset": args.dataset,
        "analysis_type": "locked_heldout_test_confirmatory",
        "split": "test",
        "noise_levels": noise_levels,
        "noise_seeds": noise_seeds,
        "corruption_audit": corruption_audit,
        "curves_official": all_curves,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    with open(out_dir / "robustness_curves_test_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Run 5,000-rep Paired & Hierarchical Multi-Bootstrap immediately on CPU
    analyze_curve_directory(
        curve_dir=out_dir,
        split="test",
        seeds=args.seeds,
        noise_levels=noise_levels,
        noise_seeds=noise_seeds,
        n_bootstrap=5000,
        delta_margin_pts=0.50,
        output_json=out_dir / "cross_dataset_stats_test.json",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Locked Held-Out Test Evaluation for Flat Arabic NER")
    parser.add_argument("--dataset", type=str, choices=["anercorp", "wikiann_ar"], required=True)
    parser.add_argument("--data_dir", type=str, default="data/anercorp")
    parser.add_argument("--wikiann_revision", type=str, default=WIKIANN_AR_PINNED_REVISION)
    parser.add_argument("--model_name_or_path", type=str, default="jhu-clsp/mmbert-base")
    parser.add_argument("--checkpoint_template", type=str, required=True)
    parser.add_argument("--arms", type=str, nargs="+", default=list(CONFIRMATORY_ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_TRAIN_SEEDS))
    parser.add_argument("--noise_levels", type=float, nargs="+", default=list(DEFAULT_NOISE_GRID))
    parser.add_argument("--noise_seeds", type=int, nargs="+", default=list(DEFAULT_NOISE_SEEDS))
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--output_dir", type=str, default="results/robustness_curves_v1")
    args = parser.parse_args()
    run_unified_locked_test(args)


if __name__ == "__main__":
    main()
