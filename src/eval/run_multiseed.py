"""Stage 4 Multi-Seed Experiment Orchestrator (Kaggle T4 x2 Resume-Safe).

Runs any subset of the Stage 4 variants (`dense_linear`, `topk_mlp_router`,
`dense_dual_gru`, `lif_static_full`, `alif_full`, `hybrid_bilif_alif`) across
multiple random seeds (`[42, 102, 202, 302, 402]`), with:
- Automatic checkpoint resume (`--resume_from auto`) + HF Hub backup
- Per-example `.jsonl` prediction export for Paired Bootstrap (10k) & Wilcoxon tests
- Automatic mean ± std aggregation into `multiseed_summary.json`
- Automatic significance report generation (`significance_results.json`)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.qa_loader import (
    ArabicQADataset,
    create_synthetic_qa_examples,
    load_arabicaqa,
    load_tydiqa_arabic,
    qa_collate_fn,
)
from src.data.simple_tokenizer import SimpleArabicTokenizer
from src.data.wojood_loader import (
    WojoodDataset,
    WojoodLabelSchema,
    create_synthetic_wojood_examples,
    load_wojood_splits,
    wojood_collate_fn,
)
from src.eval.stat_tests import compare_prediction_files, summarize_seeds
from src.metrics.arabic_metrics import compute_qa_em_f1_single, normalize_arabic_text
from src.models.mmbert_alif_full import STAGE4_VARIANTS, build_stage4_model, get_variant_spec
from src.models.mmbert_baseline import ALLOWED_T4_ATTN_IMPLS
from src.train_baseline import (
    build_optimizer_and_scheduler,
    cleanup_distributed,
    create_grad_scaler,
    evaluate_extractive_qa,
    evaluate_wojood_ner,
    get_amp_autocast,
    load_yaml_config,
    save_checkpoint,
    seed_everything,
    setup_distributed,
    str2bool,
)
from src.train_stage3 import _hf_auto_restore, _hf_auto_upload

logger = logging.getLogger("stage4_multiseed")


def _extract_bio_spans(tags: Sequence[str]) -> set:
    spans = set()
    start, etype = None, None
    for idx, tag in enumerate(tags):
        if tag.startswith("B-"):
            if start is not None:
                spans.add((start, idx, etype))
            start, etype = idx, tag[2:]
        elif tag.startswith("I-") and start is not None and tag[2:] == etype:
            continue
        else:
            if start is not None:
                spans.add((start, idx, etype))
                start, etype = None, None
    if start is not None:
        spans.add((start, len(tags), etype))
    return spans


@torch.no_grad()
def export_per_example_predictions(
    model: torch.nn.Module,
    val_loader: DataLoader,
    task: str,
    device: torch.device,
    use_fp16: bool,
    output_jsonl: Path,
    label_schema: Optional[WojoodLabelSchema] = None,
    val_examples: Optional[Sequence[Any]] = None,
    ner_mode: str = "nested",
) -> List[Dict[str, Any]]:
    """Export per-example `.jsonl` records (`id`, `f1`, `confidence`, `correct`, etc.) for stat tests & ECE."""
    model.eval()
    records: List[Dict[str, Any]] = []
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    if task == "wojood_ner":
        assert label_schema is not None
        ex_counter = 0
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            protected_mask = torch.zeros_like(attention_mask)
            protected_mask[:, 0] = 1
            with get_amp_autocast(device, use_fp16):
                out = model(input_ids=input_ids, attention_mask=attention_mask, protected_mask=protected_mask)
            logits = out["logits"].float().cpu()
            labels = batch["labels"].cpu()
            loss_mask = batch["loss_mask"].cpu()

            probs = torch.sigmoid(logits) if ner_mode == "nested" else torch.softmax(logits, dim=-1)
            for b in range(logits.size(0)):
                valid = loss_mask[b] > 0
                if valid.sum().item() == 0:
                    ex_counter += 1
                    continue
                if ner_mode == "nested":
                    pred_mat = (probs[b, valid] >= 0.5).numpy().astype(int)
                    gold_mat = (labels[b, valid] > 0.5).numpy().astype(int)
                    pred_spans = set()
                    gold_spans = set()
                    for etype_idx, etype in enumerate(label_schema.entity_types):
                        b_col, i_col = 2 * etype_idx, 2 * etype_idx + 1
                        p_tags = [
                            f"B-{etype}" if pred_mat[t, b_col] else (f"I-{etype}" if pred_mat[t, i_col] else "O")
                            for t in range(pred_mat.shape[0])
                        ]
                        g_tags = [
                            f"B-{etype}" if gold_mat[t, b_col] else (f"I-{etype}" if gold_mat[t, i_col] else "O")
                            for t in range(gold_mat.shape[0])
                        ]
                        pred_spans |= _extract_bio_spans(p_tags)
                        gold_spans |= _extract_bio_spans(g_tags)
                    tp = len(pred_spans & gold_spans)
                    fp = len(pred_spans - gold_spans)
                    fn = len(gold_spans - pred_spans)
                    p = tp / len(pred_spans) if pred_spans else (1.0 if not gold_spans else 0.0)
                    r = tp / len(gold_spans) if gold_spans else (1.0 if not pred_spans else 0.0)
                    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
                    conf = float(probs[b, valid].max(dim=-1).values.mean().item())
                    correct = float((pred_mat == gold_mat).all(axis=-1).mean())
                else:
                    pred_ids = probs[b, valid].argmax(dim=-1).tolist()
                    gold_ids = labels[b, valid].tolist()
                    p_tags = [label_schema.flat_id2label.get(i, "O") for i in pred_ids]
                    g_tags = [label_schema.flat_id2label.get(i, "O") for i in gold_ids]
                    pred_spans = _extract_bio_spans(p_tags)
                    gold_spans = _extract_bio_spans(g_tags)
                    tp = len(pred_spans & gold_spans)
                    fp = len(pred_spans - gold_spans)
                    fn = len(gold_spans - pred_spans)
                    p = tp / len(pred_spans) if pred_spans else (1.0 if not gold_spans else 0.0)
                    r = tp / len(gold_spans) if gold_spans else (1.0 if not pred_spans else 0.0)
                    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
                    conf = float(probs[b, valid].max(dim=-1).values.mean().item())
                    correct = float(np.mean([int(pi == gi) for pi, gi in zip(pred_ids, gold_ids)]))

                records.append(
                    {
                        "id": f"ner_{ex_counter:06d}",
                        "tp": int(tp),
                        "fp": int(fp),
                        "fn": int(fn),
                        "f1": float(f1),
                        "precision": float(p),
                        "recall": float(r),
                        "confidence": conf,
                        "correct": float(correct),
                    }
                )
                ex_counter += 1
    else:
        # Extractive QA per-example export (best chunk per example_id)
        ex_map = {ex.example_id: ex for ex in (val_examples or [])}
        best_per_ex: Dict[str, Dict[str, Any]] = {}
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            protected_mask = batch.get("protected_mask", None)
            if protected_mask is not None:
                protected_mask = protected_mask.to(device, non_blocking=True)
            else:
                protected_mask = torch.zeros_like(attention_mask)
                protected_mask[:, 0] = 1
            with get_amp_autocast(device, use_fp16):
                out = model(input_ids=input_ids, attention_mask=attention_mask, protected_mask=protected_mask)

            start_logits = out["start_logits"].float().cpu()
            end_logits = out["end_logits"].float().cpu()
            no_ans_probs = torch.sigmoid(out["no_ans_logit"].float()).cpu()
            example_ids = batch["example_ids"]
            offsets = batch["offset_mapping"]
            context_masks = batch["context_mask"]
            cls_indices = batch.get("cls_indices", [0] * len(example_ids))

            for b, ex_id in enumerate(example_ids):
                s_log = start_logits[b].clone()
                e_log = end_logits[b].clone()
                cmask = context_masks[b].bool()
                cls_idx = int(cls_indices[b])
                no_ans_p = float(no_ans_probs[b].item())
                s_log[~cmask] = -1e4
                e_log[~cmask] = -1e4
                s_probs = torch.softmax(s_log, dim=-1)
                e_probs = torch.softmax(e_log, dim=-1)

                best_span_score = -1e9
                best_span_prob = 0.0
                best_text = ""
                ex = ex_map.get(ex_id)
                if ex is not None and cmask.any():
                    top_k = min(15, s_log.size(0))
                    top_starts = torch.topk(s_log, k=top_k).indices.tolist()
                    top_ends = torch.topk(e_log, k=top_k).indices.tolist()
                    off = offsets[b]
                    for s_idx in top_starts:
                        if s_idx == cls_idx or not cmask[s_idx]:
                            continue
                        for e_idx in top_ends:
                            if e_idx == cls_idx or not cmask[e_idx]:
                                continue
                            if e_idx < s_idx or (e_idx - s_idx + 1) > 64:
                                continue
                            c_start, c_end = int(off[s_idx][0]), int(off[e_idx][1])
                            if c_end <= c_start:
                                continue
                            sc = float(s_log[s_idx].item() + e_log[e_idx].item())
                            if sc > best_span_score:
                                best_span_score = sc
                                best_span_prob = float(
                                    math.sqrt(max(0.0, s_probs[s_idx].item() * e_probs[e_idx].item()))
                                )
                                best_text = ex.context[c_start:c_end]

                cand_rank_score = (1.0 - no_ans_p) * max(best_span_prob, 1e-6)
                prev = best_per_ex.get(ex_id)
                if prev is None or cand_rank_score > prev["rank_score"]:
                    abstain = (no_ans_p >= 0.5) or (best_text.strip() == "")
                    best_per_ex[ex_id] = {
                        "rank_score": cand_rank_score,
                        "pred_text": "" if abstain else best_text,
                        "no_ans_prob": no_ans_p,
                        "confidence": float(no_ans_p if abstain else (1.0 - no_ans_p) * best_span_prob),
                    }

        for ex_id in sorted(best_per_ex.keys()):
            info = best_per_ex[ex_id]
            ex = ex_map.get(ex_id)
            if ex is None:
                continue
            pred = info["pred_text"]
            if ex.is_impossible:
                f1 = 1.0 if normalize_arabic_text(pred) == "" else 0.0
                em = f1
            else:
                gold_list = ex.answer_texts if getattr(ex, "answer_texts", None) else [""]
                pairs = [compute_qa_em_f1_single(pred, g) for g in gold_list]
                em = max(p[0] for p in pairs)
                f1 = max(p[1] for p in pairs)
            records.append(
                {
                    "id": ex_id,
                    "f1": float(f1),
                    "em": float(em),
                    "is_impossible": bool(ex.is_impossible),
                    "no_ans_prob": float(info["no_ans_prob"]),
                    "confidence": float(info["confidence"]),
                    "correct": float(em),
                }
            )

    with open(output_jsonl, "w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return records


def run_single_variant_seed(
    args: argparse.Namespace,
    variant: str,
    seed: int,
    is_distributed: bool,
    rank: int,
    local_rank: int,
    world_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Train/resume one `(variant, seed)` run and export per-example `.jsonl` predictions."""
    is_main = rank == 0
    hw_cfg = load_yaml_config(args.hardware_config).get("hardware", {}) if Path(args.hardware_config).exists() else {}
    if hw_cfg.get("bf16", False):
        raise ValueError("BF16 is strictly forbidden on NVIDIA T4 (sm_75). Set bf16: false and fp16: true.")

    task_cfg = load_yaml_config(args.config) if args.config and Path(args.config).exists() else {}
    s4_cfg = load_yaml_config(args.stage4_config).get("stage4", {}) if Path(args.stage4_config).exists() else {}
    rt_cfg = s4_cfg.get("router", {})
    hd_cfg = s4_cfg.get("head", {})

    task = args.task or task_cfg.get("task", "tydiqa_ar")
    ds_cfg = task_cfg.get("dataset", {})
    tr_cfg = task_cfg.get("training", {})

    model_name = args.model_name_or_path or task_cfg.get("model_name_or_path", "jhu-clsp/mmbert-base")
    attn_impl = args.attn_implementation or hw_cfg.get("attn_implementation", "sdpa")
    use_fp16 = args.fp16 and device.type == "cuda"
    epochs = 1 if args.dry_run else (args.epochs or int(tr_cfg.get("epochs", 2)))
    batch_size = args.batch_size or int(tr_cfg.get("per_device_train_batch_size", 2))
    eval_batch_size = int(tr_cfg.get("per_device_eval_batch_size", max(2, batch_size)))
    grad_accum = 1 if args.dry_run else (args.grad_accum or int(tr_cfg.get("gradient_accumulation_steps", 8)))
    lr = args.lr or float(tr_cfg.get("learning_rate", 2e-5))
    head_lr = args.head_lr or float(tr_cfg.get("head_learning_rate", 1e-4))
    weight_decay = float(tr_cfg.get("weight_decay", 0.01))
    warmup_ratio = float(tr_cfg.get("warmup_ratio", 0.1))
    max_grad_norm = float(tr_cfg.get("max_grad_norm", 1.0))
    dropout = float(tr_cfg.get("dropout", 0.1))
    num_workers = 0 if (args.dry_run or device.type == "cpu") else int(hw_cfg.get("num_workers", 2))
    save_steps = 0 if args.dry_run else int(args.save_steps or 0)

    output_dir = Path(args.output_root) / f"stage4_{task}_{variant}_seed{seed}"
    seed_everything(seed, rank=rank)
    if is_main:
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Stage 4 Run | task=%s | variant=%s | seed=%d | output=%s", task, variant, seed, output_dir)

    # 1. Tokenizer & Dataset
    if args.tiny_dummy_model:
        tokenizer = SimpleArabicTokenizer(vocab_size=2048)
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    label_schema: Optional[WojoodLabelSchema] = None
    val_examples = None
    ner_mode = ds_cfg.get("mode", "nested")
    if task == "wojood_ner":
        max_len = args.max_length or int(ds_cfg.get("max_length", 128 if args.tiny_dummy_model else 512))
        if args.dry_run or args.tiny_dummy_model:
            train_ex, label_schema = create_synthetic_wojood_examples(24)
            val_ex, _ = create_synthetic_wojood_examples(12)
        else:
            splits, label_schema = load_wojood_splits(
                dataset_name=ds_cfg.get("hf_name", "SinaLab/Wojood"),
                data_dir=ds_cfg.get("data_dir"),
            )
            train_ex, val_ex = splits["train"], splits["validation"]
        train_ds = WojoodDataset(train_ex, tokenizer, label_schema, max_length=max_len)
        val_ds = WojoodDataset(val_ex, tokenizer, label_schema, max_length=max_len)
        collate_fn = partial(wojood_collate_fn, pad_token_id=tokenizer.pad_token_id or 0)
        num_labels = label_schema.num_labels
    else:
        max_len = args.max_length or int(ds_cfg.get("max_length", 128 if args.tiny_dummy_model else 2048))
        stride = min(max_len // 2, int(ds_cfg.get("doc_stride", 512)))
        if args.dry_run or args.tiny_dummy_model:
            train_ex = create_synthetic_qa_examples(24, long_context=(task == "tydiqa_ar"))
            val_ex = create_synthetic_qa_examples(12, long_context=(task == "tydiqa_ar"))
        elif task == "tydiqa_ar":
            train_ex = load_tydiqa_arabic(split="train", config_name=ds_cfg.get("hf_config", "primary_task"))
            val_ex = load_tydiqa_arabic(split="validation", config_name=ds_cfg.get("hf_config", "primary_task"))
        else:
            train_ex = load_arabicaqa(split="train", data_dir=ds_cfg.get("data_dir"))
            val_ex = load_arabicaqa(split="validation", data_dir=ds_cfg.get("data_dir"))
        val_examples = val_ex
        train_ds = ArabicQADataset(train_ex, tokenizer, max_length=max_len, doc_stride=stride, is_training=True)
        val_ds = ArabicQADataset(val_ex, tokenizer, max_length=max_len, doc_stride=stride, is_training=False)
        collate_fn = partial(qa_collate_fn, pad_token_id=tokenizer.pad_token_id or 0)
        num_labels = 2

    # Resolve optional 'auto' no_ans_pos_weight consistently with Stage 2/3
    raw_pos_w = tr_cfg.get("no_ans_pos_weight", "auto" if task == "arabicaqa" else 1.0)
    if str(raw_pos_w).lower() == "auto" and task != "wojood_ner":
        n_no = sum(1 for f in train_ds.features if f["is_impossible"] > 0.5)
        resolved_no_ans_pos_weight = float(min(25.0, max(1.0, (len(train_ds.features) - n_no) / max(1, n_no))))
    else:
        resolved_no_ans_pos_weight = float(raw_pos_w) if str(raw_pos_w).lower() != "auto" else 1.0

    # 2. Build unified Stage 4 model
    model: torch.nn.Module = build_stage4_model(
        variant=variant,
        task=task,
        num_labels=num_labels,
        ner_mode=ner_mode,
        model_name_or_path=model_name,
        attn_implementation=attn_impl,
        freeze_embeddings=args.freeze_embeddings,
        gradient_checkpointing=args.gradient_checkpointing,
        split_layer=int(args.split_layer or rt_cfg.get("split_layer", 11)),
        router_hidden_dim=int(rt_cfg.get("router_hidden_dim", 128)),
        snn_hidden_dim=int(hd_cfg.get("snn_hidden_dim", 128)),
        target_tau=float(args.target_tau if args.target_tau is not None else rt_cfg.get("target_tau", 0.6)),
        lambda_rate=float(rt_cfg.get("lambda_rate", 0.5)),
        routing_mode=str(rt_cfg.get("routing_mode", "packed")),
        upper_local_mask_mode=str(rt_cfg.get("upper_local_mask_mode", "distance_based")),
        dropout=dropout,
        pos_weight=float(tr_cfg.get("bce_pos_weight", 2.0)),
        no_ans_loss_weight=float(tr_cfg.get("no_ans_loss_weight", 1.0)),
        no_ans_pos_weight=resolved_no_ans_pos_weight,
        tiny_dummy_model=args.tiny_dummy_model,
    ).to(device)

    if is_main:
        summary = {"task": task, "variant": variant, "seed": seed, **model.parameter_summary()}
        with open(output_dir / "architecture_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    if is_distributed:
        model = DDP(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            find_unused_parameters=True,
        )

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if is_distributed else None
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=(train_sampler is None),
        sampler=train_sampler, num_workers=num_workers, pin_memory=(device.type == "cuda"), collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds, batch_size=eval_batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=(device.type == "cuda"), collate_fn=collate_fn,
    )

    steps_per_epoch = 6 if args.dry_run else max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = steps_per_epoch * epochs
    optimizer, scheduler = build_optimizer_and_scheduler(model, lr, head_lr, weight_decay, total_steps, warmup_ratio)
    scaler = create_grad_scaler(device, use_fp16)

    raw_ref = model.module if isinstance(model, DDP) else model
    start_epoch, global_step, best_metric, resume_step = 1, 0, -1.0, 0
    history: List[Dict[str, Any]] = []
    run_subdir = output_dir.name

    resume_path = (output_dir / "latest_checkpoint.pt") if args.resume_from == "auto" else (Path(args.resume_from) if args.resume_from else None)
    if args.resume_from == "auto" and (resume_path is None or not resume_path.exists()):
        if is_main and args.hf_backup_repo:
            _hf_auto_restore(output_dir, args.hf_backup_repo, run_subdir)
        if is_distributed:
            dist.barrier()
        if (output_dir / "latest_checkpoint.pt").exists():
            resume_path = output_dir / "latest_checkpoint.pt"

    if resume_path and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        raw_ref.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        ep_done = bool(ckpt.get("epoch_finished", True))
        start_epoch = int(ckpt["epoch"]) + (1 if ep_done else 0)
        resume_step = 0 if ep_done else int(ckpt.get("step_in_epoch", 0))
        global_step = int(ckpt["global_step"])
        best_metric = float(ckpt.get("best_metric", -1.0))

    hist_path = output_dir / "metrics_history.json"
    if hist_path.exists() and start_epoch > 1:
        with open(hist_path, "r", encoding="utf-8") as f:
            history = json.load(f)

    final_metrics: Dict[str, Any] = history[-1] if history else {}
    for epoch in range(start_epoch, epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss, opt_steps = 0.0, 0
        t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        skip_micro = (resume_step * grad_accum) if (epoch == start_epoch and resume_step > 0) else 0
        opt_steps = resume_step if (epoch == start_epoch and resume_step > 0) else 0

        for step_idx, batch in enumerate(train_loader, start=1):
            if step_idx <= skip_micro:
                continue
            prog = min(1.0, float(opt_steps) / float(max(1, steps_per_epoch))) if epoch == 1 else 1.0
            raw_ref.set_gamma_scale(0.1 + 0.9 * prog if epoch == 1 else 1.0)
            raw_ref.set_rate_loss_scale(0.1 + 0.9 * prog if epoch == 1 else 1.0)

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            protected_mask = batch.get("protected_mask")
            if protected_mask is not None:
                protected_mask = protected_mask.to(device, non_blocking=True)
            else:
                protected_mask = torch.zeros_like(attention_mask)
                protected_mask[:, 0] = 1

            with get_amp_autocast(device, use_fp16):
                if task == "wojood_ner":
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        protected_mask=protected_mask,
                        labels=batch["labels"].to(device, non_blocking=True),
                        loss_mask=batch["loss_mask"].to(device, non_blocking=True),
                    )
                else:
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        protected_mask=protected_mask,
                        start_positions=batch["start_positions"].to(device, non_blocking=True),
                        end_positions=batch["end_positions"].to(device, non_blocking=True),
                        is_impossible=batch["is_impossible"].to(device, non_blocking=True),
                    )
                loss = outputs["loss"] / grad_accum

            scaler.scale(loss).backward()
            epoch_loss += float(outputs["loss"].item())

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
                opt_steps += 1

                if is_main and (global_step % 50 == 0 or args.dry_run):
                    rt_msg = ""
                    if "keep_rate" in outputs:
                        rt_msg = (
                            f" | keep={float(outputs['keep_rate'].item()):.3f}"
                            f" | adj={float(outputs['token_adjacency_rate'].item()):.3f}"
                        )
                    logger.info(
                        "Stage 4 (%s, seed=%d) Epoch %d | Step %d | loss=%.4f | lr=%.2e%s",
                        variant, seed, epoch, global_step, float(outputs["loss"].item()),
                        scheduler.get_last_lr()[0], rt_msg,
                    )

                if is_main and save_steps > 0 and (opt_steps % save_steps == 0):
                    mid_path = output_dir / "latest_checkpoint.pt"
                    torch.save(
                        {
                            "epoch": epoch,
                            "step_in_epoch": opt_steps,
                            "epoch_finished": False,
                            "global_step": global_step,
                            "model_state_dict": raw_ref.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "scheduler_state_dict": scheduler.state_dict(),
                            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                            "best_metric": best_metric,
                        },
                        mid_path,
                    )
                    _hf_auto_upload([mid_path], args.hf_backup_repo, run_subdir)

                if args.dry_run and opt_steps >= steps_per_epoch:
                    break

        if is_distributed:
            dist.barrier()

        if is_main:
            eval_model = raw_ref
            if task == "wojood_ner":
                assert label_schema is not None
                eval_metrics = evaluate_wojood_ner(eval_model, val_loader, label_schema, device, use_fp16)
                primary = float(eval_metrics.get("nested_micro_f1", eval_metrics.get("flat_micro_f1", 0.0)))
            else:
                eval_metrics = evaluate_extractive_qa(eval_model, val_loader, val_examples, device, use_fp16, tune_no_ans_threshold=True)
                primary = float(eval_metrics.get("tuned_f1", eval_metrics.get("f1", 0.0)))

            peak_vram = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
            epoch_record = {
                "epoch": epoch,
                "variant": variant,
                "seed": seed,
                "train_loss": round(epoch_loss / max(1, step_idx), 6),
                "epoch_time_sec": round(time.perf_counter() - t0, 2),
                "peak_vram_mb": round(peak_vram, 2),
                "primary_metric": primary,
                **eval_metrics,
            }
            history.append(epoch_record)
            final_metrics = epoch_record

            with open(output_dir / f"metrics_epoch_{epoch}.json", "w", encoding="utf-8") as f:
                json.dump(epoch_record, f, indent=2)
            with open(hist_path, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

            is_best = primary > best_metric
            if is_best:
                best_metric = primary
            save_checkpoint(
                output_dir=output_dir,
                model=raw_ref,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                global_step=global_step,
                metrics=epoch_record,
                best_metric=best_metric,
                is_best=is_best,
                keep_last_n=2,
            )
            _hf_auto_upload(
                [output_dir / "latest_checkpoint.pt", output_dir / "best_checkpoint.pt", hist_path],
                args.hf_backup_repo,
                run_subdir,
            )
            logger.info("Stage 4 (%s, seed=%d) Epoch %d Done | primary=%.4f", variant, seed, epoch, primary)

        if is_distributed:
            dist.barrier()

    # Export per-example predictions on Rank 0 for paired bootstrap / Wilcoxon / ECE
    if is_main:
        pred_path = output_dir / "predictions_val.jsonl"
        export_per_example_predictions(
            model=raw_ref,
            val_loader=val_loader,
            task=task,
            device=device,
            use_fp16=use_fp16,
            output_jsonl=pred_path,
            label_schema=label_schema,
            val_examples=val_examples,
            ner_mode=ner_mode,
        )
        final_metrics["predictions_jsonl"] = str(pred_path)
    return final_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 4 Multi-Seed Experiment Orchestrator")
    parser.add_argument("--task", type=str, choices=["wojood_ner", "tydiqa_ar", "arabicaqa"], default="tydiqa_ar")
    parser.add_argument("--variants", nargs="+", default=["dense_linear", "topk_mlp_router", "dense_dual_gru", "lif_static_full", "alif_full"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 102, 202])
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--stage4_config", type=str, default="configs/stage4_full.yaml")
    parser.add_argument("--hardware_config", type=str, default="configs/kaggle_t4x2.yaml")
    parser.add_argument("--model_name_or_path", type=str, default=None)
    parser.add_argument("--attn_implementation", type=str, choices=list(ALLOWED_T4_ATTN_IMPLS), default="sdpa")
    parser.add_argument("--freeze_embeddings", type=str2bool, default=True)
    parser.add_argument("--gradient_checkpointing", type=str2bool, default=True)
    parser.add_argument("--fp16", type=str2bool, default=True)
    parser.add_argument("--split_layer", type=int, default=11)
    parser.add_argument("--target_tau", type=float, default=0.6)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--grad_accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--head_lr", type=float, default=None)
    parser.add_argument("--output_root", type=str, default="outputs/stage4_multiseed")
    parser.add_argument("--resume_from", type=str, default="auto")
    parser.add_argument("--save_steps", type=int, default=250)
    parser.add_argument("--hf_backup_repo", type=str, default=None)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--tiny_dummy_model", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    is_distributed, rank, local_rank, world_size, device = setup_distributed()
    is_main = rank == 0
    logging.basicConfig(
        level=logging.INFO if is_main else logging.WARNING,
        format=f"[Rank {rank}] %(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    try:
        per_variant_runs: Dict[str, List[Dict[str, Any]]] = {}
        first_seed = args.seeds[0]
        for variant in args.variants:
            get_variant_spec(variant)  # Validate upfront
            per_variant_runs[variant] = []
            for seed in args.seeds:
                res = run_single_variant_seed(args, variant, seed, is_distributed, rank, local_rank, world_size, device)
                if is_main:
                    per_variant_runs[variant].append(res)

        if is_main:
            out_root = Path(args.output_root)
            out_root.mkdir(parents=True, exist_ok=True)
            summary: Dict[str, Any] = {"task": args.task, "seeds": args.seeds, "variants": {}}
            for variant, runs in per_variant_runs.items():
                primaries = [float(r.get("primary_metric", 0.0)) for r in runs]
                summary["variants"][variant] = {
                    "primary_metric": summarize_seeds(primaries),
                    "runs": runs,
                }
            with open(out_root / f"multiseed_summary_{args.task}.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)

            # Run paired significance tests for seed 0 if alif_full + baselines exist
            target_jsonl = out_root / f"stage4_{args.task}_alif_full_seed{first_seed}" / "predictions_val.jsonl"
            if target_jsonl.exists():
                baselines = {
                    v: out_root / f"stage4_{args.task}_{v}_seed{first_seed}" / "predictions_val.jsonl"
                    for v in args.variants
                    if v != "alif_full"
                }
                compare_prediction_files(
                    target_name="alif_full",
                    target_jsonl=target_jsonl,
                    baseline_files=baselines,
                    score_key="f1",
                    n_resamples=1000 if args.dry_run else 10000,
                    output_json=out_root / f"significance_{args.task}_seed{first_seed}.json",
                )
            logger.info("Stage 4 multi-seed orchestration complete -> %s", out_root)
    finally:
        cleanup_distributed(is_distributed)


if __name__ == "__main__":
    main()
