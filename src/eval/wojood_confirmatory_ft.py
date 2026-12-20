"""Confirmatory Full Fine-Tuning Runner for Wojood 1.1 Nested NER (v2 Protocol).

Compares five arms under strictly unified loss & optimization conditions:
- Proposed spiking arm: `hard_carry` (1,357,867 head params)
- Parameter-matched continuous ablation: `soft_carry` (1,357,867 head params)
- Parameter-matched conventional controls: `dual_gru_matched` (1,363,734), `dual_lstm_matched` (1,362,794)
- Low-capacity baseline (NOT parameter-matched): `linear_focal` (32,298 head params)

Evaluation outputs BOTH official split results AND strictly de-overlapped results under
BOTH normalization policies (`conservative` and `extended`), while keeping `test.csv`
closed unless explicitly enabled after protocol lock.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.metadata
import json
import logging
import math
import os
import platform
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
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
    decode_multilabel_bio_to_spans,
    load_wojood_splits,
    wojood_collate_fn,
)
from src.eval.arabic_robustness import perturb_wojood_examples
from src.eval.wojood_data_manifest import compute_dataset_fingerprints, compute_deoverlap_masks
from src.metrics.arabic_metrics import (
    compute_ece,
    compute_ner_metrics,
    filter_inner_nested_spans,
)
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
    load_yaml_config,
    seed_everything,
    str2bool,
)
from src.utils.hf_checkpoint import (
    extract_compact_trainable_state,
    load_compact_trainable_state,
    resolve_checkpoint_path,
    upload_compact_checkpoint_to_hf,
)

logger = logging.getLogger("wojood_confirmatory_ft")

DEFAULT_CONFIRMATORY_ARMS = ("hard_carry", "soft_carry", "dual_gru_matched", "linear_focal")
ALLOWED_CONFIRMATORY_ARMS = DEFAULT_CONFIRMATORY_ARMS + ("dual_lstm_matched",)


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(PROJECT_ROOT), stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
    except Exception:
        return "unknown"


def _collect_dependency_versions() -> Dict[str, str]:
    versions: Dict[str, str] = {
        "python": platform.python_version(),
        "torch": str(getattr(torch, "__version__", "unknown")),
        "numpy": str(getattr(np, "__version__", "unknown")),
    }
    for pkg in ("transformers", "datasets", "huggingface-hub", "tokenizers", "pyyaml"):
        try:
            versions[pkg.replace("-", "_")] = importlib.metadata.version(pkg)
        except Exception:
            versions[pkg.replace("-", "_")] = "not_installed"
    return versions


def _get_backbone_revision(backbone: nn.Module, model_name: str, tiny_dummy: bool) -> str:
    if tiny_dummy:
        return "tiny_dummy_synthetic"
    cfg = getattr(backbone, "config", None)
    for attr in ("_commit_hash", "commit_hash", "_name_or_path"):
        val = getattr(cfg, attr, None)
        if val:
            return str(val)
    return str(model_name)


@torch.no_grad()
def evaluate_ft_model_with_paired_counts(
    model: nn.Module,
    examples: Sequence[WojoodExample],
    tokenizer: Any,
    schema: WojoodLabelSchema,
    max_length: int,
    eval_batch_size: int,
    device: torch.device,
    use_fp16: bool,
    split_tag: str,
    pred_threshold: float = 0.5,
    label_all_tokens: bool = False,
) -> Dict[str, Any]:
    """Evaluate a fine-tuned model and return BOTH corpus metrics AND per-sentence (TP, FP, FN) counts."""
    model.eval()
    ds = WojoodDataset(examples, tokenizer, schema, max_length=max_length, label_all_tokens=label_all_tokens)
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    loader = DataLoader(
        ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=partial(wojood_collate_fn, pad_token_id=pad_id),
    )

    all_gold: List[List[Tuple[int, int, str]]] = []
    all_pred: List[List[Tuple[int, int, str]]] = []
    ece_confs: List[float] = []
    ece_accs: List[float] = []
    brier_sum, brier_n = 0.0, 0
    sent_ids, sent_tp, sent_fp, sent_fn = [], [], [], []
    inner_tp, inner_fp, inner_fn = [], [], []
    total_loss, n_batches = 0.0, 0
    idx_global = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        loss_mask = batch["loss_mask"].to(device, non_blocking=True)

        with get_amp_autocast(device, use_fp16):
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, loss_mask=loss_mask)

        if out.get("loss") is not None:
            total_loss += float(out["loss"].item())
            n_batches += 1

        logits = out["logits"].float().cpu()
        labels_cpu = labels.cpu()
        lmask_cpu = loss_mask.cpu()

        for b in range(logits.size(0)):
            wids = batch["word_ids"][b]
            n_words = int(batch["num_words"][b])
            gold = [tuple(sp) for sp in batch["gold_spans"][b]]
            probs = torch.sigmoid(logits[b])
            pred = [
                tuple(sp)
                for sp in decode_multilabel_bio_to_spans(
                    probs[: len(wids)], wids, n_words, schema.id2label, threshold=pred_threshold
                )
            ]

            valid_mask = lmask_cpu[b] > 0.5
            if valid_mask.any():
                vp = probs[valid_mask]
                vg = labels_cpu[b, valid_mask]
                brier_sum += float(((vp - vg) ** 2).sum().item())
                brier_n += int(vp.numel())
                pb = (vp >= pred_threshold).float()
                conf = torch.where(pb > 0.5, vp, 1.0 - vp)
                acc = (pb == vg).float()
                ece_confs.extend(conf.flatten().tolist())
                ece_accs.extend(acc.flatten().tolist())

            all_gold.append(gold)
            all_pred.append(pred)

            g_set, p_set = set(gold), set(pred)
            sent_ids.append(f"{split_tag}_{idx_global:05d}")
            sent_tp.append(len(p_set & g_set))
            sent_fp.append(len(p_set - g_set))
            sent_fn.append(len(g_set - p_set))

            gi, pi = set(filter_inner_nested_spans(gold)), set(filter_inner_nested_spans(pred))
            inner_tp.append(len(pi & gi))
            inner_fp.append(len(pi - gi))
            inner_fn.append(len(gi - pi))
            idx_global += 1

    ner_m = compute_ner_metrics(all_gold, all_pred)
    ece_m = compute_ece(ece_confs, ece_accs, n_bins=15) if ece_confs else {"ece": 0.0}
    return {
        "metrics": {
            "eval_loss": round(total_loss / max(1, n_batches), 6),
            **ner_m,
            "ece": round(float(ece_m["ece"]), 6),
            "brier_score": round(brier_sum / max(1, brier_n), 6),
        },
        "paired_counts": {
            "sentence_ids": sent_ids,
            "tp": sent_tp,
            "fp": sent_fp,
            "fn": sent_fn,
            "inner_tp": inner_tp,
            "inner_fp": inner_fp,
            "inner_fn": inner_fn,
        },
    }


def _count_model_param_breakdown(model: MmBertStage2Model) -> Dict[str, int]:
    bb_total = sum(p.numel() for p in model.backbone.parameters())
    bb_train = sum(p.numel() for p in model.backbone.parameters() if p.requires_grad)
    hd_total = sum(p.numel() for p in model.head.parameters())
    hd_train = sum(p.numel() for p in model.head.parameters() if p.requires_grad)
    return {
        "backbone_total_params": int(bb_total),
        "backbone_frozen_params": int(bb_total - bb_train),
        "backbone_trainable_params": int(bb_train),
        "head_total_params": int(hd_total),
        "head_trainable_params": int(hd_train),
        "total_trainable_params": int(bb_train + hd_train),
    }


def _metrics_from_masked_counts(paired_counts: Dict[str, Any], keep_mask: Sequence[bool]) -> Dict[str, Any]:
    """Compute exact Micro-F1 & Inner Micro-F1 on a boolean subset mask (e.g. de-overlapped split)."""
    m = np.asarray(keep_mask, dtype=bool)
    tp = int(np.asarray(paired_counts["tp"])[m].sum())
    fp = int(np.asarray(paired_counts["fp"])[m].sum())
    fn = int(np.asarray(paired_counts["fn"])[m].sum())
    itp = int(np.asarray(paired_counts["inner_tp"])[m].sum())
    ifp = int(np.asarray(paired_counts["inner_fp"])[m].sum())
    ifn = int(np.asarray(paired_counts["inner_fn"])[m].sum())

    def _prf(t: int, f_p: int, f_n: int) -> Tuple[float, float, float]:
        p = t / (t + f_p) if (t + f_p) > 0 else 0.0
        r = t / (t + f_n) if (t + f_n) > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return round(p, 6), round(r, 6), round(f1, 6)

    np_, nr, nf1 = _prf(tp, fp, fn)
    ip, ir, if1 = _prf(itp, ifp, ifn)
    return {
        "n_sentences": int(m.sum()),
        "nested_precision": np_,
        "nested_recall": nr,
        "nested_micro_f1": nf1,
        "inner_nested_precision": ip,
        "inner_nested_recall": ir,
        "inner_nested_micro_f1": if1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def parse_confirmatory_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Confirmatory Full Fine-Tuning for Wojood 1.1 Nested NER")
    parser.add_argument("--arm", type=str, choices=list(ALLOWED_CONFIRMATORY_ARMS), required=True)
    parser.add_argument("--config", type=str, default="configs/wojood_ner.yaml")
    parser.add_argument("--hardware_config", type=str, default="configs/hpc_a100_mig.yaml")
    parser.add_argument("--model_name_or_path", type=str, default="jhu-clsp/mmbert-base")
    parser.add_argument("--attn_implementation", type=str, default="sdpa")
    parser.add_argument("--freeze_embeddings", type=str2bool, default=True)
    parser.add_argument("--gradient_checkpointing", type=str2bool, default=True)
    parser.add_argument("--fp16", type=str2bool, default=True)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--head_lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--pos_weight", type=float, default=2.0)
    parser.add_argument("--focal_gamma", type=float, default=1.0)
    parser.add_argument("--pred_threshold", type=float, default=0.5)
    parser.add_argument("--branch_hidden_dim", type=int, default=192)
    parser.add_argument("--fused_dim", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise_prob", type=float, default=0.20)
    parser.add_argument("--noise_seeds", type=int, nargs="+", default=[301, 302, 303])
    parser.add_argument("--dedup_train_against_val", type=str2bool, default=True)
    parser.add_argument("--open_test_set", type=str2bool, default=False)
    parser.add_argument("--output_dir", type=str, default="results/confirmatory_wojood_v2")
    parser.add_argument("--hf_backup_repo", type=str, default=None)
    parser.add_argument("--hf_stage_prefix", type=str, default="confirmatory_wojood_v2")
    parser.add_argument("--save_local_checkpoint", type=str2bool, default=False)
    parser.add_argument(
        "--eval_only_checkpoint",
        type=str,
        default=None,
        help="Optional local path or hf:// URI of a trained compact checkpoint to restore and evaluate without retraining.",
    )
    parser.add_argument("--practical_equivalence_margin_pts", type=float, default=0.50)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--tiny_dummy_model", action="store_true")
    return parser.parse_args()


def run_confirmatory_ft(args: argparse.Namespace) -> Dict[str, Any]:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S", force=True
    )
    t_total = time.perf_counter()
    out_dir = Path(args.output_dir) / f"{args.arm}_seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(args.fp16) and device.type == "cuda"

    task_cfg = load_yaml_config(args.config) if args.config and Path(args.config).exists() else {}
    ds_cfg = task_cfg.get("dataset", {})
    seed_everything(args.seed, rank=0)

    if args.tiny_dummy_model:
        tokenizer = SimpleArabicTokenizer(vocab_size=2048)
        backbone: nn.Module = TinyModernBertBackbone(vocab_size=2048, hidden_size=128, num_hidden_layers=2)
        if args.freeze_embeddings:
            freeze_embedding_table(backbone)
        if args.gradient_checkpointing:
            enable_gradient_checkpointing_safe(backbone, embeddings_frozen=args.freeze_embeddings)
        branch_h = min(args.branch_hidden_dim, 32)
        fused_d = min(args.fused_dim, 64)
        max_len = min(args.max_length, 64)
        train_ex, schema = create_synthetic_wojood_examples(32, ner_mode="nested")
        val_ex, _ = create_synthetic_wojood_examples(12, ner_mode="nested")
        test_ex, _ = create_synthetic_wojood_examples(12, ner_mode="nested")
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
        splits, schema = load_wojood_splits(
            dataset_name=ds_cfg.get("name", "SinaLab/Wojood"),
            ner_mode="nested",
            entity_types=ds_cfg.get("entity_types"),
            data_dir=ds_cfg.get("data_dir"),
        )
        if "validation" not in splits or not splits["validation"]:
            raise RuntimeError("Validation split missing! Refusing silent fallback.")
        train_ex = list(splits["train"])
        val_ex = list(splits["validation"])
        test_ex = list(splits.get("test", []))

    # Compute dataset fingerprints (SHA-256, file sizes, sentence counts)
    split_counts = {
        "train": len(train_ex),
        "validation": len(val_ex),
        "test": len(test_ex),
    }
    data_dir_path = None if args.tiny_dummy_model else Path(ds_cfg.get("data_dir", "data/wojood"))
    dataset_fingerprints = compute_dataset_fingerprints(data_dir_path, split_sentence_counts=split_counts)
    backbone_revision = _get_backbone_revision(backbone, args.model_name_or_path, args.tiny_dummy_model)
    dependency_versions = _collect_dependency_versions()

    # Compute strict normalized-text de-overlap masks under BOTH policies (conservative & extended)
    orig_train_ex = list(train_ex)
    deoverlap_cons = compute_deoverlap_masks(orig_train_ex, val_ex, test_ex, policy="conservative")
    deoverlap_ext = compute_deoverlap_masks(orig_train_ex, val_ex, test_ex, policy="extended")
    val_mask_cons = deoverlap_cons["validation"]["keep_mask"]
    val_mask_ext = deoverlap_ext["validation"]["keep_mask"]
    test_mask_cons = deoverlap_cons["test"]["keep_mask"]
    test_mask_ext = deoverlap_ext["test"]["keep_mask"]

    # Optional deduplication of exact train sentences appearing in validation (never touching test!)
    orig_train_n = len(train_ex)
    val_text_set = {" ".join(ex.tokens) for ex in val_ex}
    removed_train_dups = 0
    if args.dedup_train_against_val:
        filtered_train = [ex for ex in train_ex if " ".join(ex.tokens) not in val_text_set]
        removed_train_dups = orig_train_n - len(filtered_train)
        train_ex = filtered_train

    hidden_size = int(backbone.config.hidden_size)
    head, head_info = build_pilot_ner_head(
        arm_name=args.arm,
        input_dim=hidden_size,
        num_labels=schema.num_labels,
        ner_mode="nested",
        branch_hidden_dim=branch_h,
        fused_dim=fused_d,
        dropout=args.dropout,
        pos_weight=args.pos_weight,
        focal_gamma=args.focal_gamma,
        use_jit=not args.tiny_dummy_model,
    )
    model = MmBertStage2Model(backbone=backbone, head=head, task_type="ner").to(device)
    param_breakdown = _count_model_param_breakdown(model)

    label_all_tokens = bool(ds_cfg.get("label_all_tokens", False))
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    epochs = 1 if args.dry_run else int(args.epochs)
    grad_accum = 1 if args.dry_run else int(args.grad_accum)

    best_val_f1 = -1.0
    best_epoch = 0
    best_state: Optional[Dict[str, Any]] = None
    history: List[Dict[str, Any]] = []
    steps_per_epoch = 0
    eval_only_checkpoint = getattr(args, "eval_only_checkpoint", None)
    hf_stage_prefix = str(getattr(args, "hf_stage_prefix", "confirmatory_wojood_v2"))
    save_local_checkpoint = bool(getattr(args, "save_local_checkpoint", False))
    practical_eq_margin_pts = float(getattr(args, "practical_equivalence_margin_pts", 0.50))

    eval_only_mode = bool(eval_only_checkpoint)
    restored_from_checkpoint: Optional[str] = None

    if eval_only_mode:
        ckpt_path = resolve_checkpoint_path(str(eval_only_checkpoint))
        payload = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        load_compact_trainable_state(model, payload, map_location=device, strict_trainable=False)
        if hasattr(model, "set_gamma_scale"):
            model.set_gamma_scale(1.0)
        best_epoch = int(payload.get("epoch", 0))
        best_val_f1 = float(payload.get("best_metric", -1.0))
        restored_from_checkpoint = str(eval_only_checkpoint)
        logger.info(
            "[EVAL-ONLY %s|seed=%d] Restored checkpoint '%s' (epoch=%d, saved_best_val_f1=%.4f)",
            args.arm, args.seed, restored_from_checkpoint, best_epoch, best_val_f1,
        )
    else:
        train_ds = WojoodDataset(train_ex, tokenizer, schema, max_length=max_len, label_all_tokens=label_all_tokens)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0 if (args.dry_run or device.type == "cpu") else 2,
            pin_memory=(device.type == "cuda"),
            collate_fn=partial(wojood_collate_fn, pad_token_id=pad_id),
        )

        steps_per_epoch = 4 if args.dry_run else max(1, math.ceil(len(train_loader) / grad_accum))
        optimizer, scheduler = build_optimizer_and_scheduler(
            model=model,
            backbone_lr=args.lr,
            head_lr=args.head_lr,
            weight_decay=args.weight_decay,
            total_steps=steps_per_epoch * epochs,
            warmup_ratio=args.warmup_ratio,
        )
        scaler = create_grad_scaler(device, use_fp16)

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
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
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
                model, val_ex, tokenizer, schema, max_len, args.eval_batch_size, device, use_fp16,
                split_tag="val", pred_threshold=args.pred_threshold, label_all_tokens=label_all_tokens,
            )
            cur_f1 = float(val_clean_ep["metrics"]["nested_micro_f1"])
            is_best = cur_f1 >= best_val_f1
            if is_best:
                best_val_f1 = cur_f1
                best_epoch = ep
                best_state = extract_compact_trainable_state(
                    model, epoch=ep, global_step=ep * steps_per_epoch, best_metric=best_val_f1, fp16_matrices=False
                )

            rec = {
                "epoch": ep,
                "arm": args.arm,
                "seed": args.seed,
                "train_loss": round(ep_loss / max(1, step_idx), 6),
                "epoch_time_sec": round(time.perf_counter() - t0, 2),
                "is_best": is_best,
                **val_clean_ep["metrics"],
            }
            history.append(rec)
            logger.info(
                "[%s|seed=%d] Ep %d/%d (%.1fs) | val_nested_f1=%.2f%% (best=%.2f%% @ ep %d)",
                args.arm, args.seed, ep, epochs, rec["epoch_time_sec"], cur_f1 * 100.0, best_val_f1 * 100.0, best_epoch,
            )

        # Restore best-epoch weights strictly selected on clean validation
        if best_state is not None:
            load_compact_trainable_state(model, best_state, map_location=device, strict_trainable=False)

    val_clean_best = evaluate_ft_model_with_paired_counts(
        model, val_ex, tokenizer, schema, max_len, args.eval_batch_size, device, use_fp16,
        split_tag="val", pred_threshold=args.pred_threshold, label_all_tokens=label_all_tokens,
    )
    if eval_only_mode and best_val_f1 < 0.0:
        best_val_f1 = float(val_clean_best["metrics"]["nested_micro_f1"])

    # Verify compact FP16 checkpoint round-trip fidelity (exact metric difference vs in-memory FP32)
    checkpoint_fp16_fidelity: Optional[Dict[str, Any]] = None
    compact_fp16_payload: Optional[Dict[str, Any]] = None
    if not eval_only_mode and best_state is not None:
        compact_fp16_payload = extract_compact_trainable_state(
            model,
            epoch=best_epoch,
            global_step=best_epoch * steps_per_epoch,
            best_metric=best_val_f1,
            metrics=val_clean_best["metrics"],
            fp16_matrices=True,
        )
        load_compact_trainable_state(model, compact_fp16_payload, map_location=device, strict_trainable=False)
        val_clean_fp16_rt = evaluate_ft_model_with_paired_counts(
            model, val_ex, tokenizer, schema, max_len, args.eval_batch_size, device, use_fp16,
            split_tag="val", pred_threshold=args.pred_threshold, label_all_tokens=label_all_tokens,
        )
        f1_fp32 = float(val_clean_best["metrics"]["nested_micro_f1"])
        f1_fp16 = float(val_clean_fp16_rt["metrics"]["nested_micro_f1"])
        inner_fp32 = float(val_clean_best["metrics"]["inner_nested_micro_f1"])
        inner_fp16 = float(val_clean_fp16_rt["metrics"]["inner_nested_micro_f1"])
        checkpoint_fp16_fidelity = {
            "val_clean_nested_f1_fp32": round(f1_fp32, 6),
            "val_clean_nested_f1_compact_fp16_roundtrip": round(f1_fp16, 6),
            "abs_nested_f1_diff_pts": round(abs(f1_fp32 - f1_fp16) * 100.0, 6),
            "val_clean_inner_f1_fp32": round(inner_fp32, 6),
            "val_clean_inner_f1_compact_fp16_roundtrip": round(inner_fp16, 6),
            "abs_inner_f1_diff_pts": round(abs(inner_fp32 - inner_fp16) * 100.0, 6),
        }
        # Restore exact FP32 best state before remaining noisy/test evaluations
        load_compact_trainable_state(model, best_state, map_location=device, strict_trainable=False)
        if save_local_checkpoint:
            torch.save(compact_fp16_payload, out_dir / "best_trainable_fp16.pt")
    val_noisy_best: Dict[str, Any] = {}
    for ns in args.noise_seeds:
        noisy_val = perturb_wojood_examples(val_ex, noise_prob=float(args.noise_prob), seed=int(ns))
        val_noisy_best[str(ns)] = evaluate_ft_model_with_paired_counts(
            model, noisy_val, tokenizer, schema, max_len, args.eval_batch_size, device, use_fp16,
            split_tag="val", pred_threshold=args.pred_threshold, label_all_tokens=label_all_tokens,
        )

    test_results: Optional[Dict[str, Any]] = None
    if args.open_test_set and test_ex:
        test_clean = evaluate_ft_model_with_paired_counts(
            model, test_ex, tokenizer, schema, max_len, args.eval_batch_size, device, use_fp16,
            split_tag="test", pred_threshold=args.pred_threshold, label_all_tokens=label_all_tokens,
        )
        test_noisy = {}
        for ns in args.noise_seeds:
            noisy_test = perturb_wojood_examples(test_ex, noise_prob=float(args.noise_prob), seed=int(ns))
            test_noisy[str(ns)] = evaluate_ft_model_with_paired_counts(
                model, noisy_test, tokenizer, schema, max_len, args.eval_batch_size, device, use_fp16,
                split_tag="test", pred_threshold=args.pred_threshold, label_all_tokens=label_all_tokens,
            )
        test_results = {"clean": test_clean, "noisy": test_noisy}

    val_clean_deov_cons = {"normalization_policy": "conservative", **_metrics_from_masked_counts(val_clean_best["paired_counts"], val_mask_cons)}
    val_clean_deov_ext = {"normalization_policy": "extended", **_metrics_from_masked_counts(val_clean_best["paired_counts"], val_mask_ext)}
    val_noisy_deov_cons = {
        k: {"normalization_policy": "conservative", **_metrics_from_masked_counts(v["paired_counts"], val_mask_cons)}
        for k, v in val_noisy_best.items()
    }
    val_noisy_deov_ext = {
        k: {"normalization_policy": "extended", **_metrics_from_masked_counts(v["paired_counts"], val_mask_ext)}
        for k, v in val_noisy_best.items()
    }
    test_clean_deov_cons = (
        {"normalization_policy": "conservative", **_metrics_from_masked_counts(test_results["clean"]["paired_counts"], test_mask_cons)}
        if test_results is not None
        else None
    )
    test_clean_deov_ext = (
        {"normalization_policy": "extended", **_metrics_from_masked_counts(test_results["clean"]["paired_counts"], test_mask_ext)}
        if test_results is not None
        else None
    )
    test_noisy_deov_cons = (
        {
            k: {"normalization_policy": "conservative", **_metrics_from_masked_counts(v["paired_counts"], test_mask_cons)}
            for k, v in test_results["noisy"].items()
        }
        if test_results is not None
        else None
    )
    test_noisy_deov_ext = (
        {
            k: {"normalization_policy": "extended", **_metrics_from_masked_counts(v["paired_counts"], test_mask_ext)}
            for k, v in test_results["noisy"].items()
        }
        if test_results is not None
        else None
    )

    unique_run_subdir = f"{args.arm}_seed{args.seed}"
    hf_checkpoint_uri = (
        f"hf://{args.hf_backup_repo}/{hf_stage_prefix}/{unique_run_subdir}/best_trainable_fp16.pt"
        if args.hf_backup_repo
        else None
    )
    checkpoint_retention_policy = {
        "strategy": "best_val_epoch_only_compact_fp16_hf_hub",
        "selection_criterion": "max_nested_micro_f1_on_official_clean_validation",
        "local_pt_retained": save_local_checkpoint,
        "local_checkpoint_path": str(out_dir / "best_trainable_fp16.pt") if save_local_checkpoint else None,
        "hf_repo": args.hf_backup_repo,
        "hf_stage_prefix": hf_stage_prefix,
        "unique_run_subdir": unique_run_subdir,
        "unique_hf_checkpoint_uri": hf_checkpoint_uri,
        "compact_fp16_matrices": True,
        "fp32_preserved_1d_params": True,
        "eval_only_mode": eval_only_mode,
        "restored_from_checkpoint": restored_from_checkpoint,
    }
    hyperparameters = {
        "model_name_or_path": args.model_name_or_path,
        "attn_implementation": args.attn_implementation,
        "freeze_embeddings": bool(args.freeze_embeddings),
        "gradient_checkpointing": bool(args.gradient_checkpointing),
        "fp16_amp": bool(use_fp16),
        "max_length": max_len,
        "epochs": epochs,
        "batch_size": int(args.batch_size),
        "eval_batch_size": int(args.eval_batch_size),
        "grad_accum": int(grad_accum),
        "effective_batch_size": int(args.batch_size) * int(grad_accum),
        "backbone_lr": float(args.lr),
        "head_lr": float(args.head_lr),
        "weight_decay": float(args.weight_decay),
        "warmup_ratio": float(args.warmup_ratio),
        "dropout": float(args.dropout),
        "pos_weight": float(args.pos_weight),
        "focal_gamma": float(args.focal_gamma),
        "pred_threshold": float(args.pred_threshold),
        "branch_hidden_dim": int(branch_h),
        "fused_dim": int(fused_d),
        "train_seed": int(args.seed),
        "noise_prob": float(args.noise_prob),
        "noise_seeds": [int(ns) for ns in args.noise_seeds],
        "practical_equivalence_margin_pts": practical_eq_margin_pts,
    }

    summary = {
        "mode": "eval_only" if eval_only_mode else "train_and_eval",
        "git_commit": _get_git_commit(),
        "backbone_revision": backbone_revision,
        "dependency_versions": dependency_versions,
        "dataset_fingerprints": dataset_fingerprints,
        "normalization_policies": ["official", "conservative", "extended"],
        "hyperparameters": hyperparameters,
        "checkpoint_retention_policy": checkpoint_retention_policy,
        "checkpoint_fp16_fidelity": checkpoint_fp16_fidelity,
        "arm": args.arm,
        "arm_category": head_info.get("arm_category", "unknown"),
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_val_nested_f1": round(best_val_f1, 6),
        "orig_train_size": orig_train_n,
        "dedup_train_against_val_flag": bool(args.dedup_train_against_val),
        "removed_train_val_dups": removed_train_dups,
        "effective_train_size": len(train_ex),
        "val_size_official": len(val_ex),
        "val_size_deoverlapped_conservative": int(sum(val_mask_cons)),
        "val_size_deoverlapped_extended": int(sum(val_mask_ext)),
        "test_size_official": len(test_ex),
        "test_size_deoverlapped_conservative": int(sum(test_mask_cons)),
        "test_size_deoverlapped_extended": int(sum(test_mask_ext)),
        "test_opened": bool(args.open_test_set and test_ex),
        "protocol_parity": {
            "loss": f"FocalBCE(pos_weight={args.pos_weight}, focal_gamma={args.focal_gamma})",
            "optimizer": f"AdamW(backbone_lr={args.lr}, head_lr={args.head_lr}, weight_decay={args.weight_decay})",
            "effective_batch_size": int(args.batch_size) * int(grad_accum),
            "epochs": epochs,
            "pred_threshold": args.pred_threshold,
            "model_selection_split": "validation_clean_only",
            "evaluation_normalization_policies": ["official", "conservative", "extended"],
            "practical_equivalence_margin_pts": practical_eq_margin_pts,
        },
        "head_info": head_info,
        "param_breakdown": param_breakdown,
        "val_clean_metrics": {"evaluation_policy": "official", **val_clean_best["metrics"]},
        "val_clean_deoverlapped_conservative_metrics": val_clean_deov_cons,
        "val_clean_deoverlapped_extended_metrics": val_clean_deov_ext,
        "val_noisy_metrics": {k: {"evaluation_policy": "official", **v["metrics"]} for k, v in val_noisy_best.items()},
        "val_noisy_deoverlapped_conservative_metrics": val_noisy_deov_cons,
        "val_noisy_deoverlapped_extended_metrics": val_noisy_deov_ext,
        "test_clean_metrics": ({"evaluation_policy": "official", **test_results["clean"]["metrics"]} if test_results else None),
        "test_clean_deoverlapped_conservative_metrics": test_clean_deov_cons,
        "test_clean_deoverlapped_extended_metrics": test_clean_deov_ext,
        "test_noisy_metrics": (
            {k: {"evaluation_policy": "official", **v["metrics"]} for k, v in test_results["noisy"].items()}
            if test_results
            else None
        ),
        "test_noisy_deoverlapped_conservative_metrics": test_noisy_deov_cons,
        "test_noisy_deoverlapped_extended_metrics": test_noisy_deov_ext,
        "history": history,
        "total_elapsed_sec": round(time.perf_counter() - t_total, 2),
    }

    summary_fname = "eval_only_summary.json" if eval_only_mode else "confirmatory_summary.json"
    counts_fname = "paired_sentence_counts_eval_only.json.gz" if eval_only_mode else "paired_sentence_counts.json.gz"

    with open(out_dir / summary_fname, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    counts_payload: Dict[str, Any] = {
        "mode": summary["mode"],
        "arm": args.arm,
        "arm_category": head_info.get("arm_category", "unknown"),
        "train_seed": args.seed,
        "dataset_composite_sha256": dataset_fingerprints["composite_sha256"],
        "val_deoverlap_keep_mask_conservative": val_mask_cons,
        "val_deoverlap_keep_mask_extended": val_mask_ext,
        "val_clean": val_clean_best["paired_counts"],
        "val_noisy": {k: v["paired_counts"] for k, v in val_noisy_best.items()},
    }
    if test_results is not None:
        counts_payload["test_deoverlap_keep_mask_conservative"] = test_mask_cons
        counts_payload["test_deoverlap_keep_mask_extended"] = test_mask_ext
        counts_payload["test_clean"] = test_results["clean"]["paired_counts"]
        counts_payload["test_noisy"] = {k: v["paired_counts"] for k, v in test_results["noisy"].items()}

    counts_gz = out_dir / counts_fname
    with gzip.open(counts_gz, "wt", encoding="utf-8") as gz:
        json.dump(counts_payload, gz)

    if not eval_only_mode and args.hf_backup_repo and os.environ.get("HF_TOKEN"):
        upload_compact_checkpoint_to_hf(
            model,
            repo_id=args.hf_backup_repo,
            stage_prefix=hf_stage_prefix,
            run_subdir=unique_run_subdir,
            epoch=best_epoch,
            global_step=best_epoch * steps_per_epoch,
            best_metric=best_val_f1,
            metrics=val_clean_best["metrics"],
            is_best=True,
            extra_files=[out_dir / summary_fname, counts_gz],
        )

    return summary


if __name__ == "__main__":
    run_confirmatory_ft(parse_confirmatory_args())
