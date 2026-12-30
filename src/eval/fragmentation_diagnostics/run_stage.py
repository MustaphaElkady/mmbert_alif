"""Unified Validation-Only, Inference-Only Runner for Stages A, B, C, and D.

Strictly enforces:
- Zero model retraining, zero weight modification, zero HF uploads.
- Validation-only data loading (`load_wojood_single_split('validation')` — NEVER reads train.csv or test.csv).
- Pinned historical recovery revision `8ee056257edcedf7c2f0fd2f47cb752fc2d91e48` (never falls back to main).
- Full checkpoint integrity validation before loading.
- Isolated output directory `results/wojood_fragmentation_diagnostics_v1/`.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.simple_tokenizer import SimpleArabicTokenizer
from src.data.wojood_loader import (
    WojoodExample,
    WojoodLabelSchema,
    create_synthetic_wojood_examples,
    load_wojood_single_split,
)
from src.eval.arabic_robustness import perturb_wojood_examples
from src.eval.diagnose_wojood_alif_noise import (
    hash_examples_text,
    measure_word_level_fragmentation,
    validate_wojood_checkpoint_integrity,
)
from src.eval.fragmentation_diagnostics import (
    ALIF_ARMS,
    ALL_FIVE_ARMS,
    DEFAULT_DIAG_OUTPUT_DIR,
    RECOVERY_HF_REPO,
    RECOVERY_HF_REVISION,
)
from src.eval.fragmentation_diagnostics.controlled_fragmentation import (
    run_controlled_fragmentation_suite,
)
from src.eval.fragmentation_diagnostics.natural_fragmentation import (
    build_natural_fragmentation_analysis,
    predict_and_collect_streaming_diagnostics,
)
from src.eval.fragmentation_diagnostics.ner_error_analysis import analyze_ner_errors
from src.eval.fragmentation_diagnostics.stats_and_plots import generate_summary_csv_and_figures
from src.eval.wojood_confirmatory_ft import _collect_dependency_versions, _get_git_commit
from src.models.heads.control_heads import MmBertStage2Model, build_pilot_ner_head
from src.models.mmbert_baseline import TinyModernBertBackbone, load_mmbert_backbone
from src.train_baseline import str2bool
from src.utils.hf_checkpoint import (
    load_compact_trainable_state,
    resolve_checkpoint_with_metadata,
)

logger = logging.getLogger("wojood_frag_diag")


def _load_val_and_backbone(args: argparse.Namespace, device: torch.device) -> Tuple[Any, torch.nn.Module, List[WojoodExample], WojoodLabelSchema, Optional[str]]:
    if args.tiny_dummy_model:
        tokenizer = SimpleArabicTokenizer(vocab_size=2048)
        backbone = TinyModernBertBackbone(vocab_size=2048, hidden_size=128, num_hidden_layers=2).to(device)
        val_ex, schema = create_synthetic_wojood_examples(12, ner_mode="nested")
        return tokenizer, backbone, val_ex, schema, None

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    backbone, _ = load_mmbert_backbone(
        model_name_or_path=args.model_name_or_path,
        attn_implementation="sdpa",
        freeze_embeddings=True,
        gradient_checkpointing=False,
    )
    backbone = backbone.to(device)
    val_ex, schema, val_path = load_wojood_single_split("validation", data_dir=args.data_dir, ner_mode="nested")
    return tokenizer, backbone, val_ex, schema, str(val_path)


def _restore_arm_model(
    arm: str,
    seed: int,
    backbone: torch.nn.Module,
    schema: WojoodLabelSchema,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[MmBertStage2Model, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    branch_h = 32 if args.tiny_dummy_model else 192
    fused_d = 64 if args.tiny_dummy_model else 384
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
        model.eval()
        return model, None, {"verified": True, "enforce_full_size": False}

    uri = f"hf://{args.hf_repo}/confirmatory_wojood_v2/{arm}_seed{seed}/best_trainable_fp16.pt"
    ckpt_path, prov = resolve_checkpoint_with_metadata(uri, revision=args.checkpoint_revision)
    payload = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    # Architecture-specific full-size integrity check for ALL 5 models
    integ = validate_wojood_checkpoint_integrity(
        payload,
        model,
        arm_name=arm,
        expected_backbone_dim=768,
        expected_alif_dim=192,
        expected_fused_dim=384,
        expected_num_labels=42,
        enforce_full_size=True,
    )
    load_compact_trainable_state(model, payload, map_location=device, strict_trainable=True)
    if hasattr(model, "set_gamma_scale"):
        model.set_gamma_scale(1.0)
    model.eval()
    return model, prov, integ


# Expected official clean validation Nested Micro-F1 for seed 42 after compact FP16 restoration
EXPECTED_SEED42_FP16_CLEAN_VAL_F1: Dict[str, float] = {
    "hard_carry": 0.914141,
    "soft_carry": 0.917098,
    "dual_gru_matched": 0.914216,
    "dual_lstm_matched": 0.917171,
    "linear_focal": 0.913974,
}


def run_stage_a(args: argparse.Namespace) -> Dict[str, Any]:
    """Stage A: Checkpoint restoration, integrity verification, and clean baseline reproduction."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(args.fp16) and device.type == "cuda"
    max_len = 64 if args.tiny_dummy_model else int(args.max_length)

    tokenizer, backbone, val_ex, schema, val_path = _load_val_and_backbone(args, device)
    clean_hash = hash_examples_text(val_ex)

    manifest = {
        "phase": "wojood_fragmentation_diagnostics_v1",
        "stage": "A_restoration_and_reproduction",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "dependency_versions": _collect_dependency_versions(),
        "hf_repo": args.hf_repo,
        "checkpoint_revision": args.checkpoint_revision,
        "test_opened": False,
        "train_split_accessed": False,
        "test_split_accessed": False,
        "validation_file_loaded": val_path,
        "val_size": len(val_ex),
        "clean_text_sha256": clean_hash,
        "arms": list(args.arms),
        "seeds": [int(s) for s in args.seeds],
        "noise_probs": [float(p) for p in args.noise_probs],
        "noise_seeds": [int(s) for s in args.noise_seeds],
    }

    integrity_out: Dict[str, Any] = {}
    repro_out: Dict[str, Any] = {}
    gold_all = [ex.gold_spans for ex in val_ex]
    sent_ids = [ex.example_id for ex in val_ex]

    for seed in args.seeds:
        for arm in args.arms:
            rk = f"{arm}_seed{seed}"
            t0 = time.perf_counter()
            model, prov, integ = _restore_arm_model(arm, int(seed), backbone, schema, args, device)
            pred_res = predict_and_collect_streaming_diagnostics(
                model, val_ex, tokenizer, schema, max_len, int(args.eval_batch_size), device, use_fp16
            )
            err = analyze_ner_errors(gold_all, pred_res["pred_spans"], sent_ids)

            hist_p = Path("results/confirmatory_wojood_v2") / rk / "confirmatory_summary.json"
            hist_f1 = None
            if hist_p.is_file():
                sdata = json.loads(hist_p.read_text(encoding="utf-8"))
                hist_f1 = (
                    sdata.get("checkpoint_fp16_fidelity", {}).get("val_clean_nested_f1_compact_fp16_roundtrip")
                    or sdata.get("val_clean_metrics", {}).get("nested_micro_f1")
                )
            ref_f1 = EXPECTED_SEED42_FP16_CLEAN_VAL_F1.get(arm) if int(seed) == 42 else hist_f1
            measured_f1 = err["metrics"]["nested_micro_f1"]
            diff_pts = round(abs(measured_f1 - float(ref_f1)) * 100.0, 4) if ref_f1 is not None else None
            exceeds_tol = bool(diff_pts > 0.05) if diff_pts is not None else None
            if exceeds_tol:
                logger.warning(
                    "DISCREPANCY FLAG [%s]: restored=%.6f vs expected=%.6f (diff=%.4f pts > 0.05 pts)",
                    rk, measured_f1, float(ref_f1), diff_pts,
                )

            integrity_out[rk] = {"provenance": prov, "integrity": integ}
            repro_out[rk] = {
                "clean_metrics": err["metrics"],
                "expected_fp16_val_nested_f1": ref_f1,
                "historical_summary_val_nested_f1": hist_f1,
                "measured_val_nested_f1": measured_f1,
                "abs_diff_pts": diff_pts,
                "discrepancy_exceeds_0p05_pts": exceeds_tol,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }

    (out_dir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "checkpoint_integrity.json").write_text(json.dumps(integrity_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "baseline_reproduction.json").write_text(json.dumps(repro_out, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"manifest": manifest, "integrity": integrity_out, "reproduction": repro_out}


def run_stage_b(args: argparse.Namespace) -> Dict[str, Any]:
    """Stage B: Phase B NER errors, Phase C natural fragmentation, Phase D drift, Phase F neuronal diagnostics."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(args.fp16) and device.type == "cuda"
    max_len = 64 if args.tiny_dummy_model else int(args.max_length)

    tokenizer, backbone, val_ex, schema, _ = _load_val_and_backbone(args, device)
    gold_all = [ex.gold_spans for ex in val_ex]
    sent_ids = [ex.example_id for ex in val_ex]

    # Pre-generate IDENTICAL corrupted suites across ALL arms and hash them with SHA-256
    corrupted_suite: Dict[str, Dict[str, List[WojoodExample]]] = {}
    suite_hashes: Dict[str, Dict[str, str]] = {}
    suite_sw_per_word: Dict[str, float] = {}
    for p in args.noise_probs:
        pk = f"{float(p):.2f}"
        corrupted_suite[pk] = {}
        suite_hashes[pk] = {}
        if float(p) == 0.0:
            corrupted_suite[pk]["0"] = list(val_ex)
            suite_hashes[pk]["0"] = hash_examples_text(val_ex)
            frag0 = measure_word_level_fragmentation(val_ex, val_ex, tokenizer, max_length=max_len)
            suite_sw_per_word[pk] = frag0["clean_subwords_per_word"]
        else:
            sws = []
            for ns in args.noise_seeds:
                nex = perturb_wojood_examples(val_ex, noise_prob=float(p), seed=int(ns))
                corrupted_suite[pk][str(ns)] = nex
                suite_hashes[pk][str(ns)] = hash_examples_text(nex)
                sws.append(measure_word_level_fragmentation(val_ex, nex, tokenizer, max_length=max_len)["noisy_subwords_per_word"])
            suite_sw_per_word[pk] = round(float(np.mean(sws)), 4)

    ner_out: Dict[str, Any] = {"suite_hashes": suite_hashes, "runs": {}}
    frag_out: Dict[str, Any] = {"primary_noise_prob": "0.20", "runs": {}}
    drift_out: Dict[str, Any] = {"primary_noise_prob": "0.20", "runs": {}}
    neuro_out: Dict[str, Any] = {"runs": {}}

    for seed in args.seeds:
        for arm in args.arms:
            rk = f"{arm}_seed{seed}"
            model, _, _ = _restore_arm_model(arm, int(seed), backbone, schema, args, device)
            ner_by_p: Dict[str, Any] = {}
            neuro_by_p: Dict[str, Any] = {}
            clean_preds: Optional[List[List[Any]]] = None

            for p in args.noise_probs:
                pk = f"{float(p):.2f}"
                seed_metrics = []
                seed_cats = []
                seed_inner_decomp = []
                seed_neuro = []

                for nsk, ex_list in corrupted_suite[pk].items():
                    need_drift = (pk == "0.20" and nsk == str(args.noise_seeds[0]))
                    pred_res = predict_and_collect_streaming_diagnostics(
                        model, ex_list, tokenizer, schema, max_len, int(args.eval_batch_size), device, use_fp16,
                        clean_examples_for_drift=(val_ex if need_drift else None),
                    )
                    if pk == "0.00":
                        clean_preds = pred_res["pred_spans"]
                    err = analyze_ner_errors(gold_all, pred_res["pred_spans"], sent_ids)
                    seed_metrics.append(err["metrics"])
                    seed_cats.append(err["error_categories"])
                    seed_inner_decomp.append(err["inner_entity_decomposition"])
                    if pred_res["neuronal_diagnostics"] is not None:
                        seed_neuro.append(pred_res["neuronal_diagnostics"])

                    if need_drift and clean_preds is not None:
                        fa = build_natural_fragmentation_analysis(
                            val_ex, ex_list, clean_preds, pred_res["pred_spans"],
                            tokenizer, max_length=max_len, word_drift_records=pred_res["word_drift_records"],
                        )
                        frag_out["runs"][rk] = fa
                        drift_out["runs"][rk] = {
                            "by_fragmentation_delta_word": fa["by_fragmentation_delta_word"],
                            "by_corruption_fragmentation_regime": fa["by_corruption_fragmentation_regime"],
                        }

                mean_m = {k: round(float(np.mean([m[k] for m in seed_metrics])), 6) for k in seed_metrics[0]}
                ner_by_p[pk] = {
                    "mean_metrics": mean_m,
                    "mean_subwords_per_word": suite_sw_per_word[pk],
                    "error_categories_seed0": seed_cats[0],
                    "inner_decomposition_seed0": seed_inner_decomp[0],
                }
                if seed_neuro:
                    neuro_by_p[pk] = seed_neuro[0]

            ner_out["runs"][rk] = {"arm": arm, "seed": int(seed), "by_noise_prob": ner_by_p}
            if neuro_by_p:
                neuro_out["runs"][rk] = {"arm": arm, "seed": int(seed), "by_noise_prob": neuro_by_p}

    (out_dir / "ner_error_analysis.json").write_text(json.dumps(ner_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "fragmentation_analysis.json").write_text(json.dumps(frag_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "representation_drift.json").write_text(json.dumps(drift_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "neuronal_diagnostics.json").write_text(json.dumps(neuro_out, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"ner": ner_out, "frag": frag_out, "drift": drift_out, "neuro": neuro_out}


def run_stage_c(args: argparse.Namespace) -> Dict[str, Any]:
    """Stage C: Phase E Controlled Artificial Fragmentation D0–D5 on Hard & Soft ALIF."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(args.fp16) and device.type == "cuda"
    max_len = 64 if args.tiny_dummy_model else int(args.max_length)

    tokenizer, backbone, val_ex, schema, _ = _load_val_and_backbone(args, device)
    alif_arms = [a for a in args.arms if a in ALIF_ARMS]
    ctrl_out: Dict[str, Any] = {"runs": {}}

    for seed in args.seeds:
        for arm in alif_arms:
            rk = f"{arm}_seed{seed}"
            model, _, _ = _restore_arm_model(arm, int(seed), backbone, schema, args, device)
            res = run_controlled_fragmentation_suite(
                model, val_ex, tokenizer, schema,
                max_length=max_len, eval_batch_size=int(args.eval_batch_size),
                device=device, use_fp16=use_fp16, repeat_ks=args.repeat_ks,
            )
            res["arm"] = arm
            res["seed"] = str(seed)
            ctrl_out["runs"][rk] = res

    (out_dir / "controlled_fragmentation.json").write_text(
        json.dumps(ctrl_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return ctrl_out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wojood Fragmentation Diagnostics Runner (Stages A/B/C/D)")
    p.add_argument("--stage", type=str, choices=["A", "B", "C", "D"], required=True)
    p.add_argument("--arms", type=str, nargs="+", default=list(ALL_FIVE_ARMS))
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--noise_probs", type=float, nargs="+", default=[0.00, 0.10, 0.20, 0.30])
    p.add_argument("--noise_seeds", type=int, nargs="+", default=[301, 302, 303])
    p.add_argument("--repeat_ks", type=int, nargs="+", default=[2, 3, 4])
    p.add_argument("--data_dir", type=str, default="data/wojood")
    p.add_argument("--model_name_or_path", type=str, default="jhu-clsp/mmbert-base")
    p.add_argument("--hf_repo", type=str, default=RECOVERY_HF_REPO)
    p.add_argument("--checkpoint_revision", type=str, default=RECOVERY_HF_REVISION)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--fp16", type=str2bool, default=True)
    p.add_argument("--n_bootstrap", type=int, default=5000)
    p.add_argument("--output_dir", type=str, default=DEFAULT_DIAG_OUTPUT_DIR)
    p.add_argument("--tiny_dummy_model", action="store_true")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S", force=True
    )
    args = parse_args()
    if args.stage == "A":
        run_stage_a(args)
    elif args.stage == "B":
        run_stage_b(args)
    elif args.stage == "C":
        run_stage_c(args)
    elif args.stage == "D":
        generate_summary_csv_and_figures(Path(args.output_dir), n_bootstrap=int(args.n_bootstrap))


if __name__ == "__main__":
    main()
