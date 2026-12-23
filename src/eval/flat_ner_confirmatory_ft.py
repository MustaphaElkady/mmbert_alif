"""Confirmatory Full Fine-Tuning Runner for Flat Arabic NER (ANERcorp & WikiANN Arabic).

Reuses the exact mmBERT + 5-arm head infrastructure (`hard_carry`, `soft_carry`,
`dual_gru_matched`, `dual_lstm_matched`, `linear_focal`) with:
- Mutually exclusive Flat IOB2 classification trained with shared Multiclass Focal
  Cross-Entropy (`focal_gamma=1.0`, `ignore_index=-100`, no binary pos_weight).
- Strict clean-validation entity-level Micro-F1 checkpoint selection with deterministic
  tie-breaking: (1) higher `micro_f1`, (2) lower `eval_loss`, (3) earlier `epoch`.
- Dual evaluation under `official`, `conservative`, and `extended` de-overlap policies.
- Per-sentence sufficient statistics (`tp`, `fp`, `fn`, boundary counts, per-type counts).
- Compact FP16 checkpoint restoration fidelity verification + `--eval_only_checkpoint` mode.
- Strict held-out test protection (`--open_test_set False` default).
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.flat_ner_loader import (
    FlatNERDataset,
    FlatNERExample,
    FlatNERLabelSchema,
    WIKIANN_AR_PINNED_REVISION,
    audit_iob2_transitions,
    create_synthetic_flat_ner_examples,
    decode_flat_conll_compatible,
    decode_flat_iob2_strict,
    decode_word_logits_to_word_tags,
    flat_ner_collate_fn,
    load_anercorp_camellab,
    load_wikiann_ar,
)
from src.data.simple_tokenizer import SimpleArabicTokenizer
from src.eval.arabic_robustness import perturb_wojood_examples
from src.eval.flat_ner_manifest import build_flat_ner_manifest, compute_flat_deoverlap_masks
from src.eval.wojood_confirmatory_ft import (
    _collect_dependency_versions,
    _count_model_param_breakdown,
    _get_backbone_revision,
    _get_git_commit,
)
from src.metrics.arabic_metrics import compute_ece, compute_flat_ner_metrics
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
    resolve_checkpoint_path,
    upload_compact_checkpoint_to_hf,
)

logger = logging.getLogger("flat_ner_confirmatory_ft")

CONFIRMATORY_ARMS = (
    "hard_carry",
    "soft_carry",
    "dual_gru_matched",
    "dual_lstm_matched",
    "linear_focal",
)


def perturb_flat_ner_examples(
    examples: Sequence[FlatNERExample],
    noise_prob: float,
    seed: int = 42,
) -> List[FlatNERExample]:
    """Reuse the exact Wojood Arabic orthographic word-level noise generator on FlatNERExample."""
    return perturb_wojood_examples(examples, noise_prob=noise_prob, seed=seed)


@torch.no_grad()
def evaluate_flat_ner_with_paired_counts(
    model: nn.Module,
    examples: Sequence[FlatNERExample],
    tokenizer: Any,
    schema: FlatNERLabelSchema,
    max_length: int,
    eval_batch_size: int,
    device: torch.device,
    use_fp16: bool,
    split_tag: str,
) -> Dict[str, Any]:
    """Evaluate a Flat NER model and return strict entity-level metrics + per-sentence sufficient stats."""
    model.eval()
    ds = FlatNERDataset(examples, tokenizer, schema, max_length=max_length)
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    loader = DataLoader(
        ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=partial(flat_ner_collate_fn, pad_token_id=pad_id),
    )

    all_gold_strict: List[List[Tuple[int, int, str]]] = []
    all_pred_strict: List[List[Tuple[int, int, str]]] = []
    all_gold_conll: List[List[Tuple[int, int, str]]] = []
    all_pred_conll: List[List[Tuple[int, int, str]]] = []
    ece_confs: List[float] = []
    ece_accs: List[float] = []
    sent_ids: List[str] = []
    sent_tp: List[int] = []
    sent_fp: List[int] = []
    sent_fn: List[int] = []
    conll_tp: List[int] = []
    conll_fp: List[int] = []
    conll_fn: List[int] = []
    bnd_tp: List[int] = []
    bnd_fp: List[int] = []
    bnd_fn: List[int] = []
    per_type_sent: Dict[str, Dict[str, List[int]]] = {
        et: {"tp": [], "fp": [], "fn": []} for et in schema.entity_types
    }
    pred_o_to_i = 0
    pred_mismatch_i = 0
    pred_total_words = 0
    total_loss, n_batches = 0.0, 0
    eval_step_times: List[float] = []

    for batch in loader:
        t_ev = time.perf_counter()
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with get_amp_autocast(device, use_fp16):
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        eval_step_times.append((time.perf_counter() - t_ev) * 1000.0)

        if out.get("loss") is not None:
            total_loss += float(out["loss"].item())
            n_batches += 1

        logits = out["logits"].float().cpu()
        labels_cpu = labels.cpu()

        for b in range(logits.size(0)):
            wids = batch["word_ids"][b]
            n_words = int(batch["num_words"][b])
            gold_strict = [tuple(sp) for sp in batch["gold_spans"][b]]
            ex_idx = len(sent_ids)
            gold_conll = decode_flat_conll_compatible(examples[ex_idx].tags)

            raw_pred_tags = decode_word_logits_to_word_tags(logits[b, : len(wids)], wids, n_words, schema.id2label)
            tr_pred = audit_iob2_transitions(raw_pred_tags)
            pred_o_to_i += tr_pred["o_to_i_transitions"]
            pred_mismatch_i += tr_pred["type_mismatch_i_transitions"]
            pred_total_words += n_words

            pred_strict = decode_flat_iob2_strict(raw_pred_tags)
            pred_conll = decode_flat_conll_compatible(raw_pred_tags)

            valid = labels_cpu[b] != -100
            if valid.any():
                probs = torch.softmax(logits[b, valid], dim=-1)
                confs, pids = probs.max(dim=-1)
                accs = (pids == labels_cpu[b, valid]).float()
                ece_confs.extend(confs.tolist())
                ece_accs.extend(accs.tolist())

            all_gold_strict.append(gold_strict)
            all_pred_strict.append(pred_strict)
            all_gold_conll.append(gold_conll)
            all_pred_conll.append(pred_conll)

            g_set, p_set = set(gold_strict), set(pred_strict)
            sent_ids.append(str(batch["example_ids"][b]))
            sent_tp.append(len(p_set & g_set))
            sent_fp.append(len(p_set - g_set))
            sent_fn.append(len(g_set - p_set))

            gc_set, pc_set = set(gold_conll), set(pred_conll)
            conll_tp.append(len(pc_set & gc_set))
            conll_fp.append(len(pc_set - gc_set))
            conll_fn.append(len(gc_set - pc_set))

            g_bnd = {(s, e) for s, e, _ in g_set}
            p_bnd = {(s, e) for s, e, _ in p_set}
            bnd_tp.append(len(p_bnd & g_bnd))
            bnd_fp.append(len(p_bnd - g_bnd))
            bnd_fn.append(len(g_bnd - p_bnd))

            for et in schema.entity_types:
                ge = {x for x in g_set if x[2] == et}
                pe = {x for x in p_set if x[2] == et}
                per_type_sent[et]["tp"].append(len(pe & ge))
                per_type_sent[et]["fp"].append(len(pe - ge))
                per_type_sent[et]["fn"].append(len(ge - pe))

    strict_m = compute_flat_ner_metrics(all_gold_strict, all_pred_strict, entity_types=schema.entity_types)
    conll_m = compute_flat_ner_metrics(all_gold_conll, all_pred_conll, entity_types=schema.entity_types)
    ece_m = compute_ece(ece_confs, ece_accs, n_bins=15) if ece_confs else {"ece": 0.0}
    inv_total = pred_o_to_i + pred_mismatch_i
    return {
        "metrics": {
            "eval_loss": round(total_loss / max(1, n_batches), 6),
            "primary_metric_convention": "strict_iob2_seqeval",
            **strict_m,
            "conll_micro_precision": conll_m["micro_precision"],
            "conll_micro_recall": conll_m["micro_recall"],
            "conll_micro_f1": conll_m["micro_f1"],
            "conll_macro_f1": conll_m["macro_f1"],
            "pred_invalid_transitions": int(inv_total),
            "pred_o_to_i_transitions": int(pred_o_to_i),
            "pred_type_mismatch_i_transitions": int(pred_mismatch_i),
            "pred_total_words": int(pred_total_words),
            "pred_invalid_transition_rate": round(inv_total / max(1, pred_total_words), 6),
            "mean_eval_step_ms": round(float(np.mean(eval_step_times)) if eval_step_times else 0.0, 3),
            "ece": round(float(ece_m["ece"]), 6),
        },
        "paired_counts": {
            "split": split_tag,
            "metric_convention": "strict_iob2_seqeval",
            "sentence_ids": sent_ids,
            "tp": sent_tp,
            "fp": sent_fp,
            "fn": sent_fn,
            "conll_tp": conll_tp,
            "conll_fp": conll_fp,
            "conll_fn": conll_fn,
            "boundary_tp": bnd_tp,
            "boundary_fp": bnd_fp,
            "boundary_fn": bnd_fn,
            "per_entity_type": per_type_sent,
        },
    }


def _flat_metrics_from_mask(paired_counts: Dict[str, Any], keep_mask: Sequence[bool]) -> Dict[str, Any]:
    m = np.asarray(keep_mask, dtype=bool)
    tp = int(np.asarray(paired_counts["tp"])[m].sum())
    fp = int(np.asarray(paired_counts["fp"])[m].sum())
    fn = int(np.asarray(paired_counts["fn"])[m].sum())
    btp = int(np.asarray(paired_counts["boundary_tp"])[m].sum())
    bfp = int(np.asarray(paired_counts["boundary_fp"])[m].sum())
    bfn = int(np.asarray(paired_counts["boundary_fn"])[m].sum())

    def _prf(t: int, f_p: int, f_n: int) -> Tuple[float, float, float]:
        p = t / (t + f_p) if (t + f_p) > 0 else 0.0
        r = t / (t + f_n) if (t + f_n) > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return round(p, 6), round(r, 6), round(f1, 6)

    mp, mr, mf1 = _prf(tp, fp, fn)
    bp, br, bf1 = _prf(btp, bfp, bfn)
    return {
        "n_sentences": int(m.sum()),
        "micro_precision": mp,
        "micro_recall": mr,
        "micro_f1": mf1,
        "boundary_only_f1": bf1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _is_better_checkpoint(
    cur_f1: float, cur_loss: float, best_f1: float, best_loss: float, eps: float = 1e-12
) -> bool:
    """Deterministic tie-breaking: (1) higher micro_f1, (2) lower eval_loss, (3) earlier epoch."""
    if cur_f1 > best_f1 + eps:
        return True
    if abs(cur_f1 - best_f1) <= eps and cur_loss < best_loss - eps:
        return True
    return False


def parse_flat_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Confirmatory Full Fine-Tuning for Flat Arabic NER")
    parser.add_argument("--dataset", type=str, choices=["anercorp", "wikiann_ar"], required=True)
    parser.add_argument("--arm", type=str, choices=list(CONFIRMATORY_ARMS), required=True)
    parser.add_argument("--data_dir", type=str, default="data/anercorp")
    parser.add_argument("--wikiann_revision", type=str, default=WIKIANN_AR_PINNED_REVISION)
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
    parser.add_argument("--warmup_ratio", type=float, default=0.10)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--focal_gamma", type=float, default=1.0)
    parser.add_argument("--branch_hidden_dim", type=int, default=192)
    parser.add_argument("--fused_dim", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise_prob", type=float, default=0.20)
    parser.add_argument("--noise_seeds", type=int, nargs="+", default=[301, 302, 303])
    parser.add_argument("--open_test_set", type=str2bool, default=False)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--hf_backup_repo", type=str, default=None)
    parser.add_argument("--hf_stage_prefix", type=str, default=None)
    parser.add_argument("--save_local_checkpoint", type=str2bool, default=True)
    parser.add_argument("--eval_only_checkpoint", type=str, default=None)
    parser.add_argument("--skip_if_complete", type=str2bool, default=False)
    parser.add_argument("--practical_equivalence_margin_pts", type=float, default=0.50)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--tiny_dummy_model", action="store_true")
    return parser.parse_args()


def run_flat_confirmatory_ft(args: argparse.Namespace) -> Dict[str, Any]:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S", force=True
    )
    t_total = time.perf_counter()
    out_dir = Path(args.output_dir) / f"{args.arm}_seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_only_checkpoint = getattr(args, "eval_only_checkpoint", None)
    eval_only_mode = bool(eval_only_checkpoint)
    summary_fname = "eval_only_summary.json" if eval_only_mode else "confirmatory_summary.json"
    counts_fname = "paired_sentence_counts_eval_only.json.gz" if eval_only_mode else "paired_sentence_counts.json.gz"

    if bool(getattr(args, "skip_if_complete", False)) and (out_dir / summary_fname).is_file() and (out_dir / counts_fname).is_file():
        logger.info("Verified completed run already exists at %s — skipping safely.", out_dir)
        return json.loads((out_dir / summary_fname).read_text(encoding="utf-8"))

    # Guard against accidental overwrite of protected historical Wojood directories
    out_str = str(out_dir.resolve()).replace("\\", "/")
    if "confirmatory_wojood_v2" in out_str or "pilot_wojood_falsification_v1" in out_str or "/hpc_wojood_" in out_str:
        raise ValueError(f"Refusing to write Flat NER results into protected historical directory: {out_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(args.fp16) and device.type == "cuda"
    seed_everything(int(args.seed), rank=0)

    if args.tiny_dummy_model:
        tokenizer: Any = SimpleArabicTokenizer(vocab_size=2048)
        backbone: nn.Module = TinyModernBertBackbone(vocab_size=2048, hidden_size=128, num_hidden_layers=2)
        if args.freeze_embeddings:
            freeze_embedding_table(backbone)
        if args.gradient_checkpointing:
            enable_gradient_checkpointing_safe(backbone, embeddings_frozen=args.freeze_embeddings)
        branch_h = min(int(args.branch_hidden_dim), 32)
        fused_d = min(int(args.fused_dim), 64)
        max_len = min(int(args.max_length), 64)
        et = ("LOC", "MISC", "ORG", "PER") if args.dataset == "anercorp" else ("LOC", "ORG", "PER")
        train_ex, schema = create_synthetic_flat_ner_examples(32, entity_types=et, seed=11)
        val_ex, _ = create_synthetic_flat_ner_examples(12, entity_types=et, seed=12)
        test_ex, _ = create_synthetic_flat_ner_examples(12, entity_types=et, seed=13)
        splits = {"train": train_ex, "validation": val_ex, "test": test_ex}
        provenance = {"dataset_name": f"synthetic_{args.dataset}", "revision": "synthetic"}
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
        if args.dataset == "anercorp":
            splits, schema, provenance = load_anercorp_camellab(args.data_dir)
        else:
            splits, schema, provenance = load_wikiann_ar(revision=args.wikiann_revision)
        train_ex = splits["train"]
        val_ex = splits["validation"]
        test_ex = splits["test"]

    manifest_snap = build_flat_ner_manifest(
        dataset_name=args.dataset,
        splits=splits,
        schema_dict=schema.to_dict(),
        provenance=provenance,
        tokenizer=None,
        audit_test_labels=bool(args.open_test_set),
        output_json=None,
    )
    deov_cons = compute_flat_deoverlap_masks(train_ex, val_ex, test_ex, policy="conservative", audit_test_conflicts=bool(args.open_test_set))
    deov_ext = compute_flat_deoverlap_masks(train_ex, val_ex, test_ex, policy="extended", audit_test_conflicts=bool(args.open_test_set))
    val_mask_cons = deov_cons["validation"]["keep_mask"]
    val_mask_ext = deov_ext["validation"]["keep_mask"]
    test_mask_cons = deov_cons["test"]["keep_mask"]
    test_mask_ext = deov_ext["test"]["keep_mask"]

    hidden_size = int(backbone.config.hidden_size)
    head, head_info = build_pilot_ner_head(
        arm_name=args.arm,
        input_dim=hidden_size,
        num_labels=schema.num_labels,
        ner_mode="flat",
        branch_hidden_dim=branch_h,
        fused_dim=fused_d,
        dropout=float(args.dropout),
        pos_weight=1.0,
        focal_gamma=float(args.focal_gamma),
        use_jit=not args.tiny_dummy_model,
    )
    model = MmBertStage2Model(backbone=backbone, head=head, task_type="ner").to(device)
    param_breakdown = _count_model_param_breakdown(model)

    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    epochs = 1 if args.dry_run else int(args.epochs)
    grad_accum = 1 if args.dry_run else int(args.grad_accum)
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: Optional[Dict[str, Any]] = None
    history: List[Dict[str, Any]] = []
    steps_per_epoch = 0
    restored_from_checkpoint: Optional[str] = None
    gpu_telemetry: Dict[str, Any] = {}

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    if eval_only_mode:
        ckpt_path = resolve_checkpoint_path(str(eval_only_checkpoint))
        payload = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        load_compact_trainable_state(model, payload, map_location=device, strict_trainable=False)
        if hasattr(model, "set_gamma_scale"):
            model.set_gamma_scale(1.0)
        best_epoch = int(payload.get("epoch", 0))
        best_val_f1 = float(payload.get("best_metric", -1.0))
        restored_from_checkpoint = str(eval_only_checkpoint)
    else:
        train_ds = FlatNERDataset(train_ex, tokenizer, schema, max_length=max_len)
        train_loader = DataLoader(
            train_ds,
            batch_size=int(args.batch_size),
            shuffle=True,
            num_workers=0 if (args.dry_run or device.type == "cpu") else 2,
            pin_memory=(device.type == "cuda"),
            collate_fn=partial(flat_ner_collate_fn, pad_token_id=pad_id),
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
        init_scaler_scale = float(scaler.get_scale()) if use_fp16 else 1.0
        train_step_times_ms: List[float] = []
        batch_seq_lens: List[int] = []
        total_tokens_processed = 0
        grad_norms: List[float] = []
        all_grads_finite = True
        total_opt_updates = 0

        for ep in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            ep_loss, opt_steps = 0.0, 0
            t0 = time.perf_counter()

            for step_idx, batch in enumerate(train_loader, start=1):
                t_step = time.perf_counter()
                if hasattr(model, "set_gamma_scale"):
                    if ep == 1:
                        model.set_gamma_scale(0.1 + 0.9 * min(1.0, float(opt_steps) / float(max(1, steps_per_epoch))))
                    else:
                        model.set_gamma_scale(1.0)

                in_ids = batch["input_ids"].to(device, non_blocking=True)
                att_m = batch["attention_mask"].to(device, non_blocking=True)
                lbls = batch["labels"].to(device, non_blocking=True)
                batch_seq_lens.append(int(in_ids.size(1)))
                total_tokens_processed += int(att_m.sum().item())

                with get_amp_autocast(device, use_fp16):
                    out = model(input_ids=in_ids, attention_mask=att_m, labels=lbls)
                    loss = out["loss"] / grad_accum
                scaler.scale(loss).backward()
                ep_loss += float(out["loss"].item())
                train_step_times_ms.append((time.perf_counter() - t_step) * 1000.0)

                if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                    scaler.unscale_(optimizer)
                    gnorm = float(
                        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0).item()
                    )
                    if not math.isfinite(gnorm):
                        all_grads_finite = False
                    else:
                        grad_norms.append(gnorm)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    opt_steps += 1
                    total_opt_updates += 1
                    if args.dry_run and opt_steps >= 4:
                        break

            if hasattr(model, "set_gamma_scale"):
                model.set_gamma_scale(1.0)

            val_ep = evaluate_flat_ner_with_paired_counts(
                model, val_ex, tokenizer, schema, max_len, int(args.eval_batch_size), device, use_fp16, split_tag="val"
            )
            cur_f1 = float(val_ep["metrics"]["micro_f1"])
            cur_loss = float(val_ep["metrics"]["eval_loss"])
            is_best = _is_better_checkpoint(cur_f1, cur_loss, best_val_f1, best_val_loss)
            if is_best:
                best_val_f1 = cur_f1
                best_val_loss = cur_loss
                best_epoch = ep
                best_state = extract_compact_trainable_state(
                    model, epoch=ep, global_step=ep * steps_per_epoch, best_metric=best_val_f1, fp16_matrices=False
                )

            history.append(
                {
                    "epoch": ep,
                    "train_loss": round(ep_loss / max(1, step_idx), 6),
                    "epoch_time_sec": round(time.perf_counter() - t0, 2),
                    "is_best": is_best,
                    "val_strict_micro_f1": cur_f1,
                    "val_conll_micro_f1": val_ep["metrics"]["conll_micro_f1"],
                    "val_invalid_transition_rate": val_ep["metrics"]["pred_invalid_transition_rate"],
                    "val_eval_loss": cur_loss,
                    "val_macro_f1": val_ep["metrics"]["macro_f1"],
                    "val_boundary_only_f1": val_ep["metrics"]["boundary_only_f1"],
                }
            )
            logger.info(
                "[%s|%s|seed=%d] Ep %d/%d (%.1fs) | strict_f1=%.2f%% conll_f1=%.2f%% inv_tr=%.4f (best=%.2f%% @ ep %d)",
                args.dataset, args.arm, args.seed, ep, epochs, history[-1]["epoch_time_sec"],
                cur_f1 * 100.0, val_ep["metrics"]["conll_micro_f1"] * 100.0,
                val_ep["metrics"]["pred_invalid_transition_rate"], best_val_f1 * 100.0, best_epoch,
            )

        mean_step_ms = float(np.mean(train_step_times_ms)) if train_step_times_ms else 0.0
        total_train_s = sum(train_step_times_ms) / 1000.0
        est_full_ep_sec = (mean_step_ms / 1000.0) * len(train_loader)
        gpu_telemetry = {
            "device_type": device.type,
            "peak_allocated_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else 0.0,
            "peak_reserved_vram_mb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2) if device.type == "cuda" else 0.0,
            "mean_train_step_ms": round(mean_step_ms, 3),
            "mean_eval_step_ms": float(val_ep["metrics"]["mean_eval_step_ms"]),
            "tokens_per_sec": round(total_tokens_processed / max(1e-6, total_train_s), 1),
            "batch_seq_len_min": int(min(batch_seq_lens)) if batch_seq_lens else 0,
            "batch_seq_len_mean": round(float(np.mean(batch_seq_lens)), 2) if batch_seq_lens else 0.0,
            "batch_seq_len_max": int(max(batch_seq_lens)) if batch_seq_lens else 0,
            "grad_accum_steps": int(grad_accum),
            "optimizer_updates_executed": int(total_opt_updates),
            "all_grads_finite": bool(all_grads_finite),
            "mean_grad_norm": round(float(np.mean(grad_norms)), 4) if grad_norms else 0.0,
            "fp16_grad_scaler_initial_scale": init_scaler_scale,
            "fp16_grad_scaler_final_scale": float(scaler.get_scale()) if use_fp16 else 1.0,
            "estimated_full_epoch_sec_from_measured_steps": round(est_full_ep_sec, 1),
            "estimated_10_epoch_hours_from_measured_steps": round((est_full_ep_sec * 10.0) / 3600.0, 3),
        }

        if best_state is not None:
            load_compact_trainable_state(model, best_state, map_location=device, strict_trainable=False)

    val_clean_best = evaluate_flat_ner_with_paired_counts(
        model, val_ex, tokenizer, schema, max_len, int(args.eval_batch_size), device, use_fp16, split_tag="val"
    )
    if eval_only_mode and best_val_f1 < 0.0:
        best_val_f1 = float(val_clean_best["metrics"]["micro_f1"])

    checkpoint_fp16_fidelity: Optional[Dict[str, Any]] = None
    local_ckpt_path = out_dir / "best_trainable_fp16.pt"
    if not eval_only_mode and best_state is not None:
        compact_fp16 = extract_compact_trainable_state(
            model,
            epoch=best_epoch,
            global_step=best_epoch * steps_per_epoch,
            best_metric=best_val_f1,
            metrics=val_clean_best["metrics"],
            fp16_matrices=True,
        )
        load_compact_trainable_state(model, compact_fp16, map_location=device, strict_trainable=False)
        val_fp16_rt = evaluate_flat_ner_with_paired_counts(
            model, val_ex, tokenizer, schema, max_len, int(args.eval_batch_size), device, use_fp16, split_tag="val"
        )
        f1_32 = float(val_clean_best["metrics"]["micro_f1"])
        f1_16 = float(val_fp16_rt["metrics"]["micro_f1"])
        checkpoint_fp16_fidelity = {
            "val_clean_micro_f1_fp32": round(f1_32, 6),
            "val_clean_micro_f1_compact_fp16_roundtrip": round(f1_16, 6),
            "abs_micro_f1_diff_pts": round(abs(f1_32 - f1_16) * 100.0, 6),
        }
        load_compact_trainable_state(model, best_state, map_location=device, strict_trainable=False)
        if bool(args.save_local_checkpoint):
            torch.save(compact_fp16, local_ckpt_path)

    val_noisy_best: Dict[str, Any] = {}
    for ns in args.noise_seeds:
        noisy_val = perturb_flat_ner_examples(val_ex, noise_prob=float(args.noise_prob), seed=int(ns))
        val_noisy_best[str(ns)] = evaluate_flat_ner_with_paired_counts(
            model, noisy_val, tokenizer, schema, max_len, int(args.eval_batch_size), device, use_fp16, split_tag="val"
        )

    test_results: Optional[Dict[str, Any]] = None
    if bool(args.open_test_set):
        test_clean = evaluate_flat_ner_with_paired_counts(
            model, test_ex, tokenizer, schema, max_len, int(args.eval_batch_size), device, use_fp16, split_tag="test"
        )
        test_noisy = {}
        for ns in args.noise_seeds:
            noisy_test = perturb_flat_ner_examples(test_ex, noise_prob=float(args.noise_prob), seed=int(ns))
            test_noisy[str(ns)] = evaluate_flat_ner_with_paired_counts(
                model, noisy_test, tokenizer, schema, max_len, int(args.eval_batch_size), device, use_fp16, split_tag="test"
            )
        test_results = {"clean": test_clean, "noisy": test_noisy}

    hf_prefix = args.hf_stage_prefix or f"confirmatory_{args.dataset}_v1"
    unique_subdir = f"{args.arm}_seed{args.seed}"
    summary = {
        "mode": "eval_only" if eval_only_mode else "train_and_eval",
        "dataset": args.dataset,
        "task_type": "flat_ner_iob2",
        "git_commit": _get_git_commit(),
        "backbone_revision": _get_backbone_revision(backbone, args.model_name_or_path, args.tiny_dummy_model),
        "tokenizer_revision": getattr(tokenizer, "name_or_path", "simple_arabic_tokenizer"),
        "dependency_versions": _collect_dependency_versions(),
        "dataset_composite_text_sha256": manifest_snap["composite_text_sha256"],
        "label_schema": schema.to_dict(),
        "normalization_policies": ["official", "conservative", "extended"],
        "loss_objective": f"MulticlassFocalCrossEntropy(gamma={args.focal_gamma}, ignore_index=-100)",
        "checkpoint_selection_policy": "max_clean_val_micro_f1_then_min_eval_loss_then_earliest_epoch",
        "checkpoint_retention_policy": {
            "local_pt_retained": bool(args.save_local_checkpoint and not eval_only_mode),
            "local_checkpoint_path": str(local_ckpt_path) if (args.save_local_checkpoint and not eval_only_mode) else None,
            "hf_repo": args.hf_backup_repo,
            "hf_stage_prefix": hf_prefix,
            "unique_run_subdir": unique_subdir,
            "restored_from_checkpoint": restored_from_checkpoint,
        },
        "checkpoint_fp16_fidelity": checkpoint_fp16_fidelity,
        "gpu_profiling_telemetry": gpu_telemetry,
        "hyperparameters": {
            "backbone_lr": float(args.lr),
            "head_lr": float(args.head_lr),
            "weight_decay": float(args.weight_decay),
            "warmup_ratio": float(args.warmup_ratio),
            "epochs": epochs,
            "batch_size": int(args.batch_size),
            "grad_accum": grad_accum,
            "effective_batch_size": int(args.batch_size) * grad_accum,
            "focal_gamma": float(args.focal_gamma),
            "noise_prob": float(args.noise_prob),
            "noise_seeds": [int(ns) for ns in args.noise_seeds],
            "practical_equivalence_margin_pts": float(args.practical_equivalence_margin_pts),
        },
        "arm": args.arm,
        "arm_category": head_info.get("arm_category", "unknown"),
        "seed": int(args.seed),
        "best_epoch": best_epoch,
        "best_val_micro_f1": round(best_val_f1, 6),
        "test_opened": bool(args.open_test_set),
        "head_info": head_info,
        "param_breakdown": param_breakdown,
        "val_clean_metrics": {"evaluation_policy": "official", **val_clean_best["metrics"]},
        "val_clean_deoverlapped_conservative_metrics": {"normalization_policy": "conservative", **_flat_metrics_from_mask(val_clean_best["paired_counts"], val_mask_cons)},
        "val_clean_deoverlapped_extended_metrics": {"normalization_policy": "extended", **_flat_metrics_from_mask(val_clean_best["paired_counts"], val_mask_ext)},
        "val_noisy_metrics": {k: {"evaluation_policy": "official", **v["metrics"]} for k, v in val_noisy_best.items()},
        "val_noisy_deoverlapped_conservative_metrics": {k: {"normalization_policy": "conservative", **_flat_metrics_from_mask(v["paired_counts"], val_mask_cons)} for k, v in val_noisy_best.items()},
        "val_noisy_deoverlapped_extended_metrics": {k: {"normalization_policy": "extended", **_flat_metrics_from_mask(v["paired_counts"], val_mask_ext)} for k, v in val_noisy_best.items()},
        "test_clean_metrics": ({"evaluation_policy": "official", **test_results["clean"]["metrics"]} if test_results else None),
        "test_clean_deoverlapped_conservative_metrics": ({"normalization_policy": "conservative", **_flat_metrics_from_mask(test_results["clean"]["paired_counts"], test_mask_cons)} if test_results else None),
        "test_clean_deoverlapped_extended_metrics": ({"normalization_policy": "extended", **_flat_metrics_from_mask(test_results["clean"]["paired_counts"], test_mask_ext)} if test_results else None),
        "test_noisy_metrics": ({k: {"evaluation_policy": "official", **v["metrics"]} for k, v in test_results["noisy"].items()} if test_results else None),
        "test_noisy_deoverlapped_conservative_metrics": ({k: {"normalization_policy": "conservative", **_flat_metrics_from_mask(v["paired_counts"], test_mask_cons)} for k, v in test_results["noisy"].items()} if test_results else None),
        "test_noisy_deoverlapped_extended_metrics": ({k: {"normalization_policy": "extended", **_flat_metrics_from_mask(v["paired_counts"], test_mask_ext)} for k, v in test_results["noisy"].items()} if test_results else None),
        "history": history,
        "total_elapsed_sec": round(time.perf_counter() - t_total, 2),
    }

    with open(out_dir / summary_fname, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    counts_payload: Dict[str, Any] = {
        "mode": summary["mode"],
        "dataset": args.dataset,
        "arm": args.arm,
        "train_seed": int(args.seed),
        "dataset_composite_text_sha256": manifest_snap["composite_text_sha256"],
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
            stage_prefix=hf_prefix,
            run_subdir=unique_subdir,
            epoch=best_epoch,
            global_step=best_epoch * steps_per_epoch,
            best_metric=best_val_f1,
            metrics=val_clean_best["metrics"],
            is_best=True,
            extra_files=[out_dir / summary_fname, counts_gz],
        )

    return summary


if __name__ == "__main__":
    run_flat_confirmatory_ft(parse_flat_args())
