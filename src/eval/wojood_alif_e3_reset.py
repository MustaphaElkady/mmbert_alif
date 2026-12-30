"""Phase 1 Controlled Damped Reset Experiment Runner (E0 / E3a / E3b / E3c) on Wojood 1.1.

Strictly preserves every non-reset experimental condition of `confirmatory_wojood_v2`:
- Backbone: `jhu-clsp/mmbert-base` (frozen 196.6M embeddings, gradient checkpointing, SDPA)
- Dataset: Wojood 1.1 official train/val splits (held-out test STRICTLY CLOSED during Phase 1)
- Loss: `FocalBCE(pos_weight=2.0, focal_gamma=1.0)`, `pred_threshold=0.5`
- Optimizer & Schedule: AdamW (`backbone_lr=2e-5`, `head_lr=2e-4`, `wd=0.01`), cosine (`warmup=0.10`)
- Training budget: 10 epochs, `batch_size=8`, `grad_accum=2` (eff=16), FP16 AMP
- Evaluation: Clean validation selection + Noisy validation (`p=0.20`, seeds `301, 302, 303`)
  with exact SHA-256 input verification and full neuronal diagnostics (firing rates, membrane
  distributions, post-spike undershoot, adaptive thresholds, dead neurons, gradient stability).
- Safe HF Backup: Verifies remote upload via `verify_hf_file_exists`; preserves local `.pt`
  checkpoint whenever remote verification fails or is disabled.
- Historical Protection: Refuses to write into any historical Wojood directory.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import math
import os
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.simple_tokenizer import SimpleArabicTokenizer
from src.data.wojood_loader import (
    WojoodDataset,
    create_synthetic_wojood_examples,
    load_wojood_splits,
    wojood_collate_fn,
)
from src.eval.arabic_robustness import perturb_wojood_examples
from src.eval.diagnose_wojood_alif_noise import (
    collect_alif_neuronal_diagnostics,
    hash_examples_text,
)
from src.eval.wojood_confirmatory_ft import (
    _collect_dependency_versions,
    _count_model_param_breakdown,
    _get_backbone_revision,
    _get_git_commit,
    _metrics_from_masked_counts,
    evaluate_ft_model_with_paired_counts,
)
from src.eval.wojood_data_manifest import compute_dataset_fingerprints, compute_deoverlap_masks
from src.models.heads.control_heads import MmBertStage2Model, build_pilot_ner_head
from src.models.mmbert_baseline import (
    TinyModernBertBackbone,
    enable_gradient_checkpointing_safe,
    freeze_embedding_table,
    load_mmbert_backbone,
)
from src.train_baseline import (
    build_optimizer_and_scheduler,
    create_grad_scaler,
    get_amp_autocast,
    seed_everything,
    str2bool,
)
from src.utils.hf_checkpoint import (
    extract_compact_trainable_state,
    load_compact_trainable_state,
    upload_compact_checkpoint_to_hf,
    verify_hf_file_exists,
)

logger = logging.getLogger("wojood_alif_e3_reset")

PROTECTED_HISTORICAL_TOKENS = (
    "confirmatory_wojood_v2",
    "pilot_wojood_falsification_v1",
    "audit_pilot_v1",
    "/hpc_wojood_",
)


def resolve_exp_tag(reset_mode: str, reset_eta: float, reset_learnable: bool) -> str:
    """Return canonical, human-readable experiment tag (E0 / E3a / E3b / E3c)."""
    eta_s = f"{reset_eta:.2f}".replace(".", "p")
    if reset_learnable:
        return f"E3c_{'base' if reset_mode == 'damped_base' else 'adapted'}_init{eta_s}"
    if reset_mode == "damped_base":
        return f"E3b_base_eta{eta_s}"
    if abs(reset_eta - 1.0) < 1e-6:
        return "E0_orig_eta1p00"
    return f"E3a_adapted_eta{eta_s}"


def parse_e3_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 1 Controlled Damped Reset (E0/E3a/E3b/E3c) on Wojood 1.1")
    p.add_argument("--arm", type=str, choices=["hard_carry", "soft_carry"], required=True)
    p.add_argument("--reset_mode", type=str, choices=["subtractive_adapted", "damped_adapted", "damped_base"], default="subtractive_adapted")
    p.add_argument("--reset_eta", type=float, default=1.0)
    p.add_argument("--reset_learnable", type=str2bool, default=False)
    p.add_argument("--data_dir", type=str, default="data/wojood")
    p.add_argument("--model_name_or_path", type=str, default="jhu-clsp/mmbert-base")
    p.add_argument("--attn_implementation", type=str, default="sdpa")
    p.add_argument("--freeze_embeddings", type=str2bool, default=True)
    p.add_argument("--gradient_checkpointing", type=str2bool, default=True)
    p.add_argument("--fp16", type=str2bool, default=True)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--head_lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.10)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--pos_weight", type=float, default=2.0)
    p.add_argument("--focal_gamma", type=float, default=1.0)
    p.add_argument("--pred_threshold", type=float, default=0.50)
    p.add_argument("--branch_hidden_dim", type=int, default=192)
    p.add_argument("--fused_dim", type=int, default=384)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--noise_prob", type=float, default=0.20)
    p.add_argument("--noise_seeds", type=int, nargs="+", default=[301, 302, 303])
    p.add_argument("--output_dir", type=str, default="results/alif_v2_e3_reset")
    p.add_argument("--hf_backup_repo", type=str, default=None)
    p.add_argument("--hf_stage_prefix", type=str, default="alif_v2_e3_reset")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--tiny_dummy_model", action="store_true")
    return p.parse_args()


def run_e3_reset_experiment(args: argparse.Namespace, *, hf_api_override: Optional[Any] = None) -> Dict[str, Any]:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S", force=True
    )
    t_total = time.perf_counter()

    exp_tag = resolve_exp_tag(args.reset_mode, float(args.reset_eta), bool(args.reset_learnable))
    out_dir = Path(args.output_dir) / exp_tag / f"{args.arm}_seed{args.seed}"

    # Strict guard against overwriting any protected historical Wojood directory BEFORE mkdir
    out_str = str(out_dir.resolve()).replace("\\", "/")
    if any(tok in out_str for tok in PROTECTED_HISTORICAL_TOKENS):
        raise ValueError(f"Refusing to write Phase 1 E3 results into protected historical directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(args.fp16) and device.type == "cuda"
    seed_everything(int(args.seed), rank=0)

    if args.tiny_dummy_model:
        tokenizer = SimpleArabicTokenizer(vocab_size=2048)
        backbone = TinyModernBertBackbone(vocab_size=2048, hidden_size=128, num_hidden_layers=2)
        if args.freeze_embeddings:
            freeze_embedding_table(backbone)
        if args.gradient_checkpointing:
            enable_gradient_checkpointing_safe(backbone, embeddings_frozen=args.freeze_embeddings)
        branch_h = min(int(args.branch_hidden_dim), 32)
        fused_d = min(int(args.fused_dim), 64)
        max_len = min(int(args.max_length), 64)
        train_ex, schema = create_synthetic_wojood_examples(32, ner_mode="nested")
        val_ex, _ = create_synthetic_wojood_examples(12, ner_mode="nested")
        test_ex_count = 0
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
        backbone, _ = load_mmbert_backbone(
            model_name_or_path=args.model_name_or_path,
            attn_implementation=args.attn_implementation,
            freeze_embeddings=args.freeze_embeddings,
            gradient_checkpointing=args.gradient_checkpointing,
        )
        branch_h = int(args.branch_hidden_dim)
        fused_d = int(args.fused_dim)
        max_len = int(args.max_length)
        splits, schema = load_wojood_splits(dataset_name="SinaLab/Wojood", ner_mode="nested", data_dir=args.data_dir)
        train_ex = list(splits["train"])
        val_ex = list(splits["validation"])
        test_ex_count = len(splits.get("test", []))

    data_dir_path = None if args.tiny_dummy_model else Path(args.data_dir)
    dataset_fingerprints = compute_dataset_fingerprints(
        data_dir_path, split_sentence_counts={"train": len(train_ex), "validation": len(val_ex), "test": test_ex_count}
    )
    deoverlap_cons = compute_deoverlap_masks(train_ex, val_ex, [], policy="conservative")
    deoverlap_ext = compute_deoverlap_masks(train_ex, val_ex, [], policy="extended")
    val_mask_cons = deoverlap_cons["validation"]["keep_mask"]
    val_mask_ext = deoverlap_ext["validation"]["keep_mask"]

    # Build ALIF head with Phase 1 controlled reset configuration
    head, head_info = build_pilot_ner_head(
        arm_name=args.arm,
        input_dim=int(backbone.config.hidden_size),
        num_labels=schema.num_labels,
        ner_mode="nested",
        branch_hidden_dim=branch_h,
        fused_dim=fused_d,
        dropout=float(args.dropout),
        pos_weight=float(args.pos_weight),
        focal_gamma=float(args.focal_gamma),
        use_jit=not args.tiny_dummy_model,
        reset_mode=str(args.reset_mode),
        reset_eta=float(args.reset_eta),
        reset_learnable=bool(args.reset_learnable),
    )
    model = MmBertStage2Model(backbone=backbone, head=head, task_type="ner").to(device)
    param_breakdown = _count_model_param_breakdown(model)

    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    epochs = 1 if args.dry_run else int(args.epochs)
    grad_accum = 1 if args.dry_run else int(args.grad_accum)

    train_ds = WojoodDataset(train_ex, tokenizer, schema, max_length=max_len, label_all_tokens=False)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=0 if (args.dry_run or device.type == "cpu") else 2,
        pin_memory=(device.type == "cuda"),
        collate_fn=partial(wojood_collate_fn, pad_token_id=pad_id),
    )

    steps_per_epoch = 4 if args.dry_run else max(1, math.ceil(len(train_loader) / grad_accum))
    optimizer, scheduler = build_optimizer_and_scheduler(
        model=model,
        backbone_lr=float(args.lr),
        head_lr=float(args.head_lr),
        weight_decay=float(args.weight_decay),
        total_steps=steps_per_epoch * epochs,
        warmup_ratio=float(args.warmup_ratio),
    )
    scaler = create_grad_scaler(device, use_fp16)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_f1 = -1.0
    best_epoch = 0
    best_state: Optional[Dict[str, Any]] = None
    history: List[Dict[str, Any]] = []
    finite_grad_norms: List[float] = []
    nonfinite_grad_steps = 0

    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        ep_loss, opt_steps = 0.0, 0
        t0 = time.perf_counter()

        for step_idx, batch in enumerate(train_loader, start=1):
            if hasattr(model, "set_gamma_scale"):
                if ep == 1:
                    model.set_gamma_scale(0.1 + 0.9 * min(1.0, float(opt_steps) / float(max(1, steps_per_epoch))))
                else:
                    model.set_gamma_scale(1.0)

            with get_amp_autocast(device, use_fp16):
                out = model(
                    input_ids=batch["input_ids"].to(device, non_blocking=True),
                    attention_mask=batch["attention_mask"].to(device, non_blocking=True),
                    labels=batch["labels"].to(device, non_blocking=True),
                    loss_mask=batch["loss_mask"].to(device, non_blocking=True),
                )
                loss = out["loss"] / grad_accum
            scaler.scale(loss).backward()
            ep_loss += float(out["loss"].item())

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                gn = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0).item())
                if math.isfinite(gn):
                    finite_grad_norms.append(gn)
                else:
                    nonfinite_grad_steps += 1
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                opt_steps += 1
                if args.dry_run and opt_steps >= 4:
                    break

        if hasattr(model, "set_gamma_scale"):
            model.set_gamma_scale(1.0)

        val_clean_ep = evaluate_ft_model_with_paired_counts(
            model, val_ex, tokenizer, schema, max_len, int(args.eval_batch_size), device, use_fp16,
            split_tag="val", pred_threshold=float(args.pred_threshold), label_all_tokens=False,
        )
        cur_f1 = float(val_clean_ep["metrics"]["nested_micro_f1"])
        is_best = cur_f1 >= best_val_f1
        if is_best:
            best_val_f1 = cur_f1
            best_epoch = ep
            best_state = extract_compact_trainable_state(
                model, epoch=ep, global_step=ep * steps_per_epoch, best_metric=best_val_f1, fp16_matrices=False
            )

        history.append(
            {
                "epoch": ep,
                "train_loss": round(ep_loss / max(1, len(train_loader)), 6),
                "epoch_time_sec": round(time.perf_counter() - t0, 2),
                "is_best": is_best,
                "val_nested_f1": cur_f1,
                "val_inner_f1": val_clean_ep["metrics"]["inner_nested_micro_f1"],
                "val_pber": val_clean_ep["metrics"]["partial_boundary_error_rate"],
            }
        )
        logger.info(
            "[%s|%s|seed=%d] Ep %d/%d | val_nested=%.2f%% inner=%.2f%% (best=%.2f%% @ ep %d)",
            exp_tag, args.arm, args.seed, ep, epochs,
            cur_f1 * 100.0, val_clean_ep["metrics"]["inner_nested_micro_f1"] * 100.0,
            best_val_f1 * 100.0, best_epoch,
        )

    if best_state is not None:
        load_compact_trainable_state(model, best_state, map_location=device, strict_trainable=False)

    # Evaluate best checkpoint on clean & noisy validation + collect neuronal diagnostics
    val_clean_best = evaluate_ft_model_with_paired_counts(
        model, val_ex, tokenizer, schema, max_len, int(args.eval_batch_size), device, use_fp16,
        split_tag="val", pred_threshold=float(args.pred_threshold), label_all_tokens=False,
    )
    clean_diag = collect_alif_neuronal_diagnostics(
        model, val_ex, tokenizer, schema, max_len, int(args.eval_batch_size), device, use_fp16
    )

    val_input_hashes: Dict[str, str] = {"clean": hash_examples_text(val_ex)}
    val_noisy_best: Dict[str, Any] = {}
    val_noisy_diags: Dict[str, Any] = {}
    for ns in args.noise_seeds:
        noisy_val = perturb_wojood_examples(val_ex, noise_prob=float(args.noise_prob), seed=int(ns))
        val_input_hashes[f"p{args.noise_prob:.2f}_seed{ns}"] = hash_examples_text(noisy_val)
        val_noisy_best[str(ns)] = evaluate_ft_model_with_paired_counts(
            model, noisy_val, tokenizer, schema, max_len, int(args.eval_batch_size), device, use_fp16,
            split_tag="val", pred_threshold=float(args.pred_threshold), label_all_tokens=False,
        )
        val_noisy_diags[str(ns)] = collect_alif_neuronal_diagnostics(
            model, noisy_val, tokenizer, schema, max_len, int(args.eval_batch_size), device, use_fp16
        )

    # Save compact FP16 checkpoint locally FIRST; delete ONLY after verified remote HF upload
    local_ckpt_path = out_dir / "best_trainable_fp16.pt"
    compact_fp16 = extract_compact_trainable_state(
        model,
        epoch=best_epoch,
        global_step=best_epoch * steps_per_epoch,
        best_metric=best_val_f1,
        metrics=val_clean_best["metrics"],
        fp16_matrices=True,
    )
    torch.save(compact_fp16, str(local_ckpt_path))

    clean_f1 = float(val_clean_best["metrics"]["nested_micro_f1"])
    noisy_f1_mean = float(np.mean([v["metrics"]["nested_micro_f1"] for v in val_noisy_best.values()]))
    noisy_inner_f1_mean = float(np.mean([v["metrics"]["inner_nested_micro_f1"] for v in val_noisy_best.values()]))
    noisy_inner_rec_mean = float(np.mean([v["metrics"]["inner_nested_recall"] for v in val_noisy_best.values()]))

    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 2) if device.type == "cuda" else 0.0

    summary: Dict[str, Any] = {
        "phase": "alif_v2_phase1_controlled_damped_reset",
        "exp_tag": exp_tag,
        "arm": args.arm,
        "seed": int(args.seed),
        "test_opened": False,
        "git_commit": _get_git_commit(),
        "backbone_revision": _get_backbone_revision(backbone, args.model_name_or_path, args.tiny_dummy_model),
        "dependency_versions": _collect_dependency_versions(),
        "dataset_fingerprints": dataset_fingerprints,
        "val_input_hashes": val_input_hashes,
        "reset_config": {
            "reset_mode": str(args.reset_mode),
            "reset_eta_init": float(args.reset_eta),
            "reset_learnable": bool(args.reset_learnable),
        },
        "head_info": head_info,
        "param_breakdown": param_breakdown,
        "best_epoch": best_epoch,
        "val_clean_nested_f1": round(clean_f1, 6),
        "val_noisy_p20_nested_f1_mean": round(noisy_f1_mean, 6),
        "val_robustness_drop_pts": round((noisy_f1_mean - clean_f1) * 100.0, 4),
        "val_noisy_p20_inner_f1_mean": round(noisy_inner_f1_mean, 6),
        "val_noisy_p20_inner_recall_mean": round(noisy_inner_rec_mean, 6),
        "val_clean_metrics": {"evaluation_policy": "official", **val_clean_best["metrics"]},
        "val_clean_deoverlapped_conservative": _metrics_from_masked_counts(val_clean_best["paired_counts"], val_mask_cons),
        "val_clean_deoverlapped_extended": _metrics_from_masked_counts(val_clean_best["paired_counts"], val_mask_ext),
        "val_noisy_metrics": {k: {"evaluation_policy": "official", **v["metrics"]} for k, v in val_noisy_best.items()},
        "val_noisy_deoverlapped_extended": {k: _metrics_from_masked_counts(v["paired_counts"], val_mask_ext) for k, v in val_noisy_best.items()},
        "neuronal_diagnostics_clean": clean_diag,
        "neuronal_diagnostics_noisy": val_noisy_diags,
        "gradient_stability": {
            "finite_grad_steps": len(finite_grad_norms),
            "nonfinite_grad_steps": int(nonfinite_grad_steps),
            "mean_finite_grad_norm": round(float(np.mean(finite_grad_norms)), 6) if finite_grad_norms else None,
            "max_finite_grad_norm": round(float(np.max(finite_grad_norms)), 6) if finite_grad_norms else None,
        },
        "compute_cost": {
            "peak_allocated_vram_mb": peak_vram_mb,
            "total_elapsed_sec": round(time.perf_counter() - t_total, 2),
        },
        "checkpoint_backup": {
            "local_checkpoint_retained": True,
            "local_checkpoint_path": str(local_ckpt_path),
            "hf_uploaded": False,
            "hf_verified_remote": False,
        },
        "history": history,
    }

    summary_path = out_dir / "e3_summary.json"
    counts_path = out_dir / "paired_sentence_counts.json.gz"
    counts_payload = {
        "exp_tag": exp_tag,
        "arm": args.arm,
        "train_seed": int(args.seed),
        "val_input_hashes": val_input_hashes,
        "val_deoverlap_keep_mask_conservative": val_mask_cons,
        "val_deoverlap_keep_mask_extended": val_mask_ext,
        "val_clean": val_clean_best["paired_counts"],
        "val_noisy": {k: v["paired_counts"] for k, v in val_noisy_best.items()},
    }
    with gzip.open(counts_path, "wt", encoding="utf-8") as gz:
        json.dump(counts_payload, gz)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Requirement 10 & 11: Verified HF backup; preserve local .pt whenever remote verification fails!
    if not args.dry_run and args.hf_backup_repo:
        run_subdir = f"{exp_tag}/{args.arm}_seed{args.seed}"
        uploaded = upload_compact_checkpoint_to_hf(
            model,
            repo_id=args.hf_backup_repo,
            stage_prefix=args.hf_stage_prefix,
            run_subdir=run_subdir,
            epoch=best_epoch,
            global_step=best_epoch * steps_per_epoch,
            best_metric=best_val_f1,
            metrics=val_clean_best["metrics"],
            is_best=True,
            extra_files=[summary_path, counts_path],
            api_override=hf_api_override,
            is_dry_run=bool(args.dry_run),
            is_tiny_dummy=bool(args.tiny_dummy_model),
        )
        remote_pt = f"{args.hf_stage_prefix}/{run_subdir}/best_trainable_fp16.pt"
        verified = bool(uploaded) and verify_hf_file_exists(
            args.hf_backup_repo, remote_pt, api_override=hf_api_override
        )
        summary["checkpoint_backup"]["hf_uploaded"] = bool(uploaded)
        summary["checkpoint_backup"]["hf_verified_remote"] = bool(verified)
        if verified and local_ckpt_path.is_file():
            local_ckpt_path.unlink()
            summary["checkpoint_backup"]["local_checkpoint_retained"] = False
            summary["checkpoint_backup"]["local_checkpoint_path"] = None
            logger.info("Verified remote HF checkpoint %s — removed local copy.", remote_pt)
        else:
            logger.warning("Remote HF verification failed or skipped — preserving local checkpoint at %s.", local_ckpt_path)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return summary


if __name__ == "__main__":
    run_e3_reset_experiment(parse_e3_args())
