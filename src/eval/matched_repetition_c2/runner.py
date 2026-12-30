"""Stage C2 — Matched Recurrent Controls Runner (Validation-Only, Inference-Only).

Evaluates `hard_carry`, `soft_carry`, `dual_gru_matched`, `dual_lstm_matched`, and `linear_focal`
under identical post-backbone token repetition plans (`D0`, `D1_k2`, `D1_k3`, `D1_k4`, `D1_hetero`):
- Uses Wojood 1.1 `val.csv` ONLY (`load_wojood_single_split('validation')` — NEVER touches train/test).
- Pinned HF recovery revision `8ee056257edcedf7c2f0fd2f47cb752fc2d91e48` (never falls back to main).
- Zero retraining, zero weight mutation (SHA-256 verified), zero HF uploads.
- Each model runs its own fine-tuned mmBERT backbone ONCE per batch; repetition occurs strictly
  after the backbone on frozen contextual representations.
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
from src.eval.diagnose_wojood_alif_noise import (
    hash_examples_text,
    validate_wojood_checkpoint_integrity,
)
from src.eval.fragmentation_diagnostics.controlled_fragmentation import (
    build_heterogeneous_k_plan,
    expand_hidden_sequence,
    model_weights_sha256,
)
from src.eval.fragmentation_diagnostics.ner_error_analysis import analyze_ner_errors
from src.eval.matched_repetition_c2 import (
    ALL_FIVE_ARMS,
    ALL_READOUTS,
    DEFAULT_C2_OUTPUT_DIR,
    EXPECTED_SEED42_CLEAN_F1,
    EXPECTED_SEED42_ENDPOINT_REPETITION_F1,
    PRIMARY_READOUT,
    RECOVERY_HF_REPO,
    RECOVERY_HF_REVISION,
)
from src.eval.matched_repetition_c2.adapters import forward_head_all_readouts
from src.eval.matched_repetition_c2.stats_and_plots import (
    compute_resistance_statistics,
    write_summary_csv_figures_and_audit,
)
from src.eval.wojood_confirmatory_ft import _collect_dependency_versions, _get_git_commit
from src.metrics.arabic_metrics import Span
from src.models.heads.control_heads import MmBertStage2Model, build_pilot_ner_head
from src.models.mmbert_baseline import TinyModernBertBackbone, load_mmbert_backbone
from src.train_baseline import get_amp_autocast, str2bool
from src.utils.hf_checkpoint import (
    load_compact_trainable_state,
    resolve_checkpoint_with_metadata,
)

logger = logging.getLogger("stage_c2_matched_repetition")


def build_shared_hetero_plans_by_batch(
    examples: Sequence[WojoodExample],
    tokenizer: Any,
    schema: WojoodLabelSchema,
    max_length: int,
    eval_batch_size: int,
    plan_seed: int = 2026,
) -> Tuple[List[List[List[int]]], Dict[str, Any]]:
    """Precompute ONE deterministic `D1_hetero` expansion plan shared identically across ALL 5 arms."""
    ds = WojoodDataset(examples, tokenizer, schema, max_length=max_length, label_all_tokens=False)
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    loader = DataLoader(
        ds, batch_size=eval_batch_size, shuffle=False, num_workers=0,
        collate_fn=partial(wojood_collate_fn, pad_token_id=pad_id),
    )
    rng = np.random.default_rng(plan_seed)
    plans_by_batch: List[List[List[int]]] = []
    h = hashlib.sha256()
    k_hist: Dict[str, int] = {"1": 0, "2": 0, "3": 0, "4": 0}
    total_content = 0

    for batch in loader:
        att_m = batch["attention_mask"]
        wids = batch["word_ids"]
        plan = build_heterogeneous_k_plan(att_m, wids, k_pool=(1, 2, 3, 4), rng=rng)
        plans_by_batch.append(plan)
        for b in range(att_m.size(0)):
            valid_len = int(att_m[b].sum().item())
            row_vals = [plan[b][t] for t in range(valid_len) if t < len(wids[b]) and wids[b][t] >= 0]
            h.update((",".join(str(v) for v in row_vals) + "\n").encode("utf-8"))
            for v in row_vals:
                k_hist[str(v)] = k_hist.get(str(v), 0) + 1
                total_content += 1

    audit = {
        "plan_seed": int(plan_seed),
        "conditions": ["D0", "D1_k2", "D1_k3", "D1_k4", "D1_hetero"],
        "hetero_plan_sha256": h.hexdigest(),
        "hetero_k_distribution": k_hist,
        "total_content_tokens": int(total_content),
        "special_and_padding_tokens_excluded": True,
    }
    return plans_by_batch, audit


def _evaluate_arm_c2(
    arm: str,
    model: MmBertStage2Model,
    examples: Sequence[WojoodExample],
    tokenizer: Any,
    schema: WojoodLabelSchema,
    hetero_plans_by_batch: List[List[List[int]]],
    *,
    max_length: int,
    eval_batch_size: int,
    device: torch.device,
    use_fp16: bool,
    pred_threshold: float = 0.5,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Dict[str, Any]]]]:
    """Run all 5 conditions (`D0`, `D1_k2`, `D1_k3`, `D1_k4`, `D1_hetero`) on one frozen model."""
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

    conditions = ("D0", "D1_k2", "D1_k3", "D1_k4", "D1_hetero")
    preds: Dict[str, Dict[str, List[List[Span]]]] = {
        c: {r: [] for r in ALL_READOUTS} for c in conditions
    }
    l2_drifts: Dict[str, Dict[str, List[float]]] = {
        c: {r: [] for r in ALL_READOUTS} for c in conditions
    }
    flip_rates: Dict[str, Dict[str, List[float]]] = {
        c: {r: [] for r in ALL_READOUTS} for c in conditions
    }
    gold_all = [ex.gold_spans for ex in examples]
    sent_ids = [ex.example_id for ex in examples]

    with torch.inference_mode():
        for b_idx, batch in enumerate(loader):
            in_ids = batch["input_ids"].to(device, non_blocking=True)
            att_m = batch["attention_mask"].to(device, non_blocking=True)
            wids_batch = batch["word_ids"]
            orig_seq_len = in_ids.size(1)

            # Run THIS model's own fine-tuned mmBERT backbone ONCE per batch (frozen thereafter)
            with get_amp_autocast(device, use_fp16):
                bb_out = model.backbone(input_ids=in_ids, attention_mask=att_m)
                hidden = bb_out.last_hidden_state if hasattr(bb_out, "last_hidden_state") else bb_out[0]

            wids_t = torch.tensor(wids_batch, dtype=torch.long, device=device)
            content_mask = (wids_t >= 0) & att_m.bool()

            # Precompute D0 baseline logits
            with get_amp_autocast(device, use_fp16):
                d0_mapped = forward_head_all_readouts(
                    model.head, hidden, att_m, [], orig_seq_len, is_original_k1=True
                )
            d0_logits = d0_mapped[PRIMARY_READOUT]
            d0_bin = torch.sigmoid(d0_logits) >= pred_threshold

            for cond in conditions:
                if cond == "D0":
                    mapped = d0_mapped
                else:
                    if cond == "D1_hetero":
                        exp_h, exp_m, _, _, o2e = expand_hidden_sequence(
                            hidden, att_m, wids_batch, repeat_k=1, per_token_k_override=hetero_plans_by_batch[b_idx]
                        )
                    else:
                        k_val = int(cond.split("_k")[1])
                        exp_h, exp_m, _, _, o2e = expand_hidden_sequence(
                            hidden, att_m, wids_batch, repeat_k=k_val
                        )
                    with get_amp_autocast(device, use_fp16):
                        mapped = forward_head_all_readouts(
                            model.head, exp_h, exp_m, o2e, orig_seq_len, is_original_k1=False
                        )

                for r in ALL_READOUTS:
                    logits_r = mapped[r]
                    if content_mask.any():
                        diff = logits_r[content_mask] - d0_logits[content_mask]
                        l2_drifts[cond][r].append(float(torch.linalg.norm(diff, dim=-1).mean().item()))
                        cur_bin = torch.sigmoid(logits_r[content_mask]) >= pred_threshold
                        flip_rates[cond][r].append(float((cur_bin != d0_bin[content_mask]).float().mean().item()))
                    probs_r = torch.sigmoid(logits_r).cpu()
                    for b in range(probs_r.size(0)):
                        preds[cond][r].append(
                            decode_multilabel_bio_to_spans(
                                probs_r[b], wids_batch[b], int(batch["num_words"][b]), schema.id2label, threshold=pred_threshold
                            )
                        )

    post_sha = model_weights_sha256(model)
    assert pre_sha == post_sha, f"Model parameters mutated during inference-only Stage C2 ({arm})!"

    cond_results: Dict[str, Any] = {}
    paired_counts_arm: Dict[str, Dict[str, Any]] = {}
    for cond in conditions:
        r_out: Dict[str, Any] = {}
        paired_counts_arm[cond] = {}
        for r in ALL_READOUTS:
            err = analyze_ner_errors(gold_all, preds[cond][r], sent_ids)
            r_out[r] = {
                "metrics": err["metrics"],
                "error_categories": err["error_categories"],
                "inner_decomposition": err["inner_entity_decomposition"],
                "prediction_flip_rate_vs_D0": round(float(np.mean(flip_rates[cond][r])), 6) if flip_rates[cond][r] else 0.0,
                "logit_l2_drift_vs_D0": round(float(np.mean(l2_drifts[cond][r])), 6) if l2_drifts[cond][r] else 0.0,
            }
            paired_counts_arm[cond][r] = err["paired_counts"]
        cond_results[cond] = {"readouts": r_out}

    arm_summary = {
        "arm": arm,
        "parameters_frozen_and_verified_unchanged": pre_sha == post_sha,
        "weights_sha256": pre_sha,
        "conditions": cond_results,
    }
    return arm_summary, paired_counts_arm


def run_stage_c2(args: argparse.Namespace) -> Dict[str, Any]:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S", force=True
    )
    t_total = time.perf_counter()
    out_dir = Path(args.output_dir)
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
        # Strict validation-only loader: NEVER opens or reads train.csv or test.csv!
        val_ex, schema, val_path = load_wojood_single_split(
            "validation", data_dir=args.data_dir, ner_mode="nested"
        )
        val_path_str = str(val_path)

    clean_hash = hash_examples_text(val_ex)
    hetero_plans, plan_audit = build_shared_hetero_plans_by_batch(
        val_ex, tokenizer, schema, max_len, int(args.eval_batch_size), plan_seed=int(args.plan_seed)
    )
    plan_audit["clean_text_sha256"] = clean_hash
    plan_audit["arms_verified_identical"] = list(args.arms)

    manifest = {
        "phase": "stage_c2_matched_repetition_controls_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "dependency_versions": _collect_dependency_versions(),
        "hf_repo": args.hf_repo,
        "checkpoint_revision": args.checkpoint_revision,
        "seed": int(args.seed),
        "arms": list(args.arms),
        "validation_file_loaded": val_path_str,
        "val_size": len(val_ex),
        "clean_text_sha256": clean_hash,
        "train_split_accessed": False,
        "test_split_accessed": False,
        "test_opened": False,
        "denominators_note": "All entity F1/Recall/Precision metrics use ONLY original unexpanded word-level gold spans; artificial copies are strictly excluded.",
    }

    integrity_out: Dict[str, Any] = {}
    runs_out: Dict[str, Any] = {}
    paired_counts_all: Dict[str, Any] = {}
    regression_checks: Dict[str, Any] = {}

    for arm in args.arms:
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
            uri = f"hf://{args.hf_repo}/confirmatory_wojood_v2/{arm}_seed{args.seed}/best_trainable_fp16.pt"
            ckpt_path, prov = resolve_checkpoint_with_metadata(uri, revision=args.checkpoint_revision)
            payload = torch.load(str(ckpt_path), map_location=device, weights_only=False)
            integ = validate_wojood_checkpoint_integrity(
                payload, model, arm_name=arm, expected_backbone_dim=768, expected_alif_dim=192,
                expected_fused_dim=384, expected_num_labels=42, enforce_full_size=True,
            )
            load_compact_trainable_state(model, payload, map_location=device, strict_trainable=True)
            if hasattr(model, "set_gamma_scale"):
                model.set_gamma_scale(1.0)

        integrity_out[f"{arm}_seed{args.seed}"] = {"provenance": prov, "integrity": integ}
        arm_res, arm_counts = _evaluate_arm_c2(
            arm, model, val_ex, tokenizer, schema, hetero_plans,
            max_length=max_len, eval_batch_size=int(args.eval_batch_size), device=device, use_fp16=use_fp16,
        )
        arm_res["seed"] = int(args.seed)
        arm_res["elapsed_sec"] = round(time.perf_counter() - t_arm, 2)
        runs_out[arm] = arm_res
        paired_counts_all[arm] = arm_counts

        # Regression checks against historical seed-42 validation references (verification only)
        if int(args.seed) == 42 and arm in EXPECTED_SEED42_CLEAN_F1:
            meas_d0 = arm_res["conditions"]["D0"]["readouts"][PRIMARY_READOUT]["metrics"]["nested_micro_f1"]
            exp_d0 = EXPECTED_SEED42_CLEAN_F1[arm]
            diff_d0 = round(abs(meas_d0 - exp_d0) * 100.0, 4)
            rc: Dict[str, Any] = {
                "D0_expected": exp_d0, "D0_measured": meas_d0,
                "D0_abs_diff_pts": diff_d0, "D0_flag_gt_0p05": diff_d0 > 0.05,
            }
            if arm in EXPECTED_SEED42_ENDPOINT_REPETITION_F1:
                for kc, exp_k in EXPECTED_SEED42_ENDPOINT_REPETITION_F1[arm].items():
                    meas_k = arm_res["conditions"][kc]["readouts"][PRIMARY_READOUT]["metrics"]["nested_micro_f1"]
                    dk = round(abs(meas_k - exp_k) * 100.0, 4)
                    rc[kc] = {"expected": exp_k, "measured": meas_k, "abs_diff_pts": dk, "flag_gt_0p05": dk > 0.05}
            regression_checks[arm] = rc

        # Linear Focal invariance check
        if arm == "linear_focal":
            max_flip = max(
                arm_res["conditions"][c]["readouts"][PRIMARY_READOUT]["prediction_flip_rate_vs_D0"]
                for c in ("D1_k2", "D1_k3", "D1_k4", "D1_hetero")
            )
            max_drift = max(
                arm_res["conditions"][c]["readouts"][PRIMARY_READOUT]["logit_l2_drift_vs_D0"]
                for c in ("D1_k2", "D1_k3", "D1_k4", "D1_hetero")
            )
            logger.info("Linear Focal invariance check: max_flip=%.6f, max_l2_drift=%.6f", max_flip, max_drift)

        logger.info("[%s|seed=%d] Done in %.1fs | D0=%.2f%% D1_k4=%.2f%%", arm, args.seed, arm_res["elapsed_sec"],
                    arm_res["conditions"]["D0"]["readouts"][PRIMARY_READOUT]["metrics"]["nested_micro_f1"] * 100.0,
                    arm_res["conditions"]["D1_k4"]["readouts"][PRIMARY_READOUT]["metrics"]["nested_micro_f1"] * 100.0)

    results_json = {
        "phase": "stage_c2_matched_repetition_controls_v1",
        "seed": int(args.seed),
        "total_elapsed_sec": round(time.perf_counter() - t_total, 2),
        "regression_checks": regression_checks,
        "runs": runs_out,
    }
    stats_json = compute_resistance_statistics(
        paired_counts_all, n_bootstrap=int(args.n_bootstrap), rng_seed=2026
    )

    (out_dir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "checkpoint_integrity.json").write_text(json.dumps(integrity_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "expansion_plan_audit.json").write_text(json.dumps(plan_audit, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "matched_repetition_results.json").write_text(json.dumps(results_json, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "resistance_statistics.json").write_text(json.dumps(stats_json, indent=2, ensure_ascii=False), encoding="utf-8")
    with gzip.open(out_dir / "paired_counts.json.gz", "wt", encoding="utf-8") as gz:
        json.dump(paired_counts_all, gz)

    write_summary_csv_figures_and_audit(out_dir, results_json, stats_json)
    return {"manifest": manifest, "results": results_json, "stats": stats_json}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage C2 Matched Recurrent Controls (Validation-Only)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--arms", type=str, nargs="+", default=list(ALL_FIVE_ARMS))
    p.add_argument("--data_dir", type=str, default="data/wojood")
    p.add_argument("--model_name_or_path", type=str, default="jhu-clsp/mmbert-base")
    p.add_argument("--hf_repo", type=str, default=RECOVERY_HF_REPO)
    p.add_argument("--checkpoint_revision", type=str, default=RECOVERY_HF_REVISION)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--fp16", type=str2bool, default=True)
    p.add_argument("--n_bootstrap", type=int, default=5000)
    p.add_argument("--plan_seed", type=int, default=2026)
    p.add_argument("--output_dir", type=str, default=DEFAULT_C2_OUTPUT_DIR)
    p.add_argument("--tiny_dummy_model", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_stage_c2(parse_args())
