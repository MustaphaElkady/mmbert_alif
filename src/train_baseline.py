"""Unified Stage 1 DDP-ready FP16 training & evaluation script for mmBERT Arabic NLP baselines.

Supports:
- Tasks: `wojood_ner` (Flat & Nested NER), `tydiqa_ar` (Long-context Arabic QA), `arabicaqa` (HasAns + NoAns QA)
- Hardware: Single-GPU, Kaggle GPU T4 x2 via `torchrun --nproc_per_node=2`, and CPU (for local tests)
- Mandatory T4 rules:
  - FP16 AMP (`autocast(dtype=torch.float16)` + `GradScaler`) — never BF16
  - `attn_implementation` in `{"sdpa", "eager"}` — never Flash Attention 2
  - `--freeze_embeddings True` (default True) to save ~3 GB AdamW VRAM
  - `--gradient_checkpointing True` (default True) with input-grad preservation
- Checkpointing & JSON metric logs after every epoch for clean resume within Kaggle's 12h limit
- `--dry_run`: 10 training steps + 1 eval pass on synthetic/tiny subset for < 60s verification
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

# Allow running directly as `python src/train_baseline.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.qa_loader import (
    ArabicQADataset,
    QAExample,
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
    decode_flat_bio_to_spans,
    decode_multilabel_bio_to_spans,
    load_wojood_splits,
    wojood_collate_fn,
)
from src.metrics.arabic_metrics import (
    compute_ece,
    compute_ner_metrics,
    compute_qa_em_f1_single,
    compute_qa_metrics,
    normalize_arabic_text,
)
from src.models.mmbert_baseline import (
    ALLOWED_T4_ATTN_IMPLS,
    MmBertForExtractiveQA,
    MmBertForNestedNER,
    TinyModernBertBackbone,
    enable_gradient_checkpointing_safe,
    freeze_embedding_table,
    inspect_mmbert_architecture,
    load_mmbert_backbone,
)
from src.utils.hf_checkpoint import upload_compact_checkpoint_to_hf

logger = logging.getLogger("stage1_train")


def str2bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("true", "t", "yes", "y", "1"):
        return True
    if s in ("false", "f", "no", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got '{v}'.")


def seed_everything(seed: int, rank: int = 0) -> None:
    """Deterministic seeding across Python, NumPy, and PyTorch."""
    full_seed = seed + rank
    random.seed(full_seed)
    np.random.seed(full_seed)
    torch.manual_seed(full_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(full_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_distributed() -> Tuple[bool, int, int, int, torch.device]:
    """Initialize DDP if launched via `torchrun`, else single-GPU or CPU."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed = world_size > 1

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"

    if is_distributed and not dist.is_initialized():
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=60))

    return is_distributed, rank, local_rank, world_size, device


def cleanup_distributed(is_distributed: bool) -> None:
    if is_distributed and dist.is_initialized():
        dist.destroy_process_group()


def get_amp_autocast(device: torch.device, use_fp16: bool):
    """Return FP16 autocast context manager on CUDA, or a no-op context on CPU."""
    enabled = use_fp16 and device.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled)
    return torch.cuda.amp.autocast(dtype=torch.float16, enabled=enabled)


def create_grad_scaler(device: torch.device, use_fp16: bool):
    enabled = use_fp16 and device.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def load_yaml_config(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def build_optimizer_and_scheduler(
    model: nn.Module,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
    total_steps: int,
    warmup_ratio: float,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    """Create AdamW over ONLY trainable parameters (frozen embeddings take 0 optimizer VRAM)."""
    no_decay_keywords = ("bias", "norm", "LayerNorm", "layer_norm")

    backbone_decay, backbone_no_decay = [], []
    head_decay, head_no_decay = [], []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = any(k in name for k in no_decay_keywords)
        is_backbone = name.startswith("backbone.") or name.startswith("module.backbone.")
        if is_backbone:
            (backbone_no_decay if is_no_decay else backbone_decay).append(param)
        else:
            (head_no_decay if is_no_decay else head_decay).append(param)

    param_groups = []
    if backbone_decay:
        param_groups.append({"params": backbone_decay, "lr": backbone_lr, "weight_decay": weight_decay})
    if backbone_no_decay:
        param_groups.append({"params": backbone_no_decay, "lr": backbone_lr, "weight_decay": 0.0})
    if head_decay:
        param_groups.append({"params": head_decay, "lr": head_lr, "weight_decay": weight_decay})
    if head_no_decay:
        param_groups.append({"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0})

    optimizer = torch.optim.AdamW(param_groups)

    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


@torch.no_grad()
def evaluate_wojood_ner(
    model: nn.Module,
    dataloader: DataLoader,
    schema: WojoodLabelSchema,
    device: torch.device,
    use_fp16: bool,
    pred_threshold: float = 0.5,
) -> Dict[str, float]:
    """Evaluate Flat/Nested NER, Partial Boundary Error Rate, and ECE."""
    model.eval()
    total_loss = 0.0
    n_batches = 0

    all_gold_spans = []
    all_pred_spans = []
    ece_confidences: List[float] = []
    ece_accuracies: List[float] = []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        loss_mask = batch["loss_mask"].to(device, non_blocking=True)

        with get_amp_autocast(device, use_fp16):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                loss_mask=loss_mask,
            )

        if outputs["loss"] is not None:
            total_loss += float(outputs["loss"].item())
            n_batches += 1

        logits = outputs["logits"].float().cpu()
        labels_cpu = labels.cpu()
        mask_cpu = loss_mask.cpu()

        for i in range(logits.size(0)):
            word_ids = batch["word_ids"][i]
            num_words = batch["num_words"][i]
            gold_spans = batch["gold_spans"][i]
            all_gold_spans.append(gold_spans)

            if schema.mode == "nested":
                probs = torch.sigmoid(logits[i])  # [L, C]
                pred_spans = decode_multilabel_bio_to_spans(
                    probs, word_ids, num_words, schema.id2label, threshold=pred_threshold
                )
                # Calibration on supervised subword positions
                valid_pos = mask_cpu[i] > 0.5
                if valid_pos.any():
                    p_valid = probs[valid_pos]
                    y_valid = labels_cpu[i][valid_pos]
                    # Confidence of predicted binary decision per (token, class)
                    pred_bin = (p_valid >= pred_threshold).float()
                    conf = torch.where(pred_bin > 0.5, p_valid, 1.0 - p_valid)
                    acc = (pred_bin == y_valid).float()
                    ece_confidences.extend(conf.flatten().tolist())
                    ece_accuracies.extend(acc.flatten().tolist())
            else:
                probs = torch.softmax(logits[i], dim=-1)
                max_probs, pred_ids = probs.max(dim=-1)
                pred_spans = decode_flat_bio_to_spans(
                    pred_ids, word_ids, num_words, schema.id2label
                )
                valid_pos = labels_cpu[i] != -100
                if valid_pos.any():
                    ece_confidences.extend(max_probs[valid_pos].tolist())
                    ece_accuracies.extend((pred_ids[valid_pos] == labels_cpu[i][valid_pos]).float().tolist())

            all_pred_spans.append(pred_spans)

    ner_metrics = compute_ner_metrics(all_gold_spans, all_pred_spans)
    ece_metrics = compute_ece(ece_confidences, ece_accuracies, n_bins=15)

    metrics = {
        "eval_loss": round(total_loss / max(1, n_batches), 6),
        **ner_metrics,
        "ece": ece_metrics["ece"],
    }
    return metrics


@torch.no_grad()
def evaluate_extractive_qa(
    model: nn.Module,
    dataloader: DataLoader,
    examples: List[QAExample],
    device: torch.device,
    use_fp16: bool,
    max_answer_length: int = 64,
    no_ans_threshold: float = 0.5,
    tune_no_ans_threshold: bool = True,
) -> Dict[str, float]:
    """Evaluate Arabic Extractive QA (EM, F1, HasAns, NoAns, ECE) across sliding windows.

    Also supports dev-set abstention threshold tuning (`tune_no_ans_threshold=True`) to handle
    ArabicaQA's ~4% NoAns class imbalance.
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0

    # Aggregate best chunk prediction per example_id
    best_per_example: Dict[str, Dict[str, Any]] = {}

    import inspect

    raw_eval_m = model.module if isinstance(model, DDP) else model
    fwd_sig = inspect.signature(raw_eval_m.forward)
    accepts_protected_mask = "protected_mask" in fwd_sig.parameters

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        start_positions = batch["start_positions"].to(device, non_blocking=True)
        end_positions = batch["end_positions"].to(device, non_blocking=True)
        is_impossible = batch["is_impossible"].to(device, non_blocking=True)

        fwd_kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "start_positions": start_positions,
            "end_positions": end_positions,
            "is_impossible": is_impossible,
        }
        if accepts_protected_mask and "protected_mask" in batch:
            fwd_kwargs["protected_mask"] = batch["protected_mask"].to(device, non_blocking=True)

        with get_amp_autocast(device, use_fp16):
            outputs = model(**fwd_kwargs)

        if outputs["loss"] is not None:
            total_loss += float(outputs["loss"].item())
            n_batches += 1

        start_logits = outputs["start_logits"].float().cpu()
        end_logits = outputs["end_logits"].float().cpu()
        no_ans_probs = torch.sigmoid(outputs["no_ans_logit"].float()).cpu()
        context_masks = batch["context_mask"]

        for i in range(start_logits.size(0)):
            ex_id = batch["example_ids"][i]
            ex_idx = batch["example_indices"][i]
            offsets = batch["offset_mapping"][i]
            cls_idx = batch["cls_indices"][i]
            ctx_mask = context_masks[i].bool()
            no_ans_p = float(no_ans_probs[i].item())

            s_log = start_logits[i].clone()
            e_log = end_logits[i].clone()
            s_log[~ctx_mask] = -1e4
            e_log[~ctx_mask] = -1e4

            s_probs = torch.softmax(s_log, dim=-1)
            e_probs = torch.softmax(e_log, dim=-1)

            # Top-k span search excluding CLS
            top_k = min(15, s_log.size(0))
            top_starts = torch.topk(s_log, k=top_k).indices.tolist()
            top_ends = torch.topk(e_log, k=top_k).indices.tolist()

            best_span_score = -1e9
            best_span_prob = 0.0
            best_text = ""
            context_text = examples[ex_idx].context

            for s_idx in top_starts:
                if s_idx == cls_idx or not ctx_mask[s_idx]:
                    continue
                for e_idx in top_ends:
                    if e_idx == cls_idx or not ctx_mask[e_idx]:
                        continue
                    if e_idx < s_idx or (e_idx - s_idx + 1) > max_answer_length:
                        continue
                    char_s, char_e = offsets[s_idx][0], offsets[e_idx][1]
                    if char_e <= char_s:
                        continue
                    score = float(s_log[s_idx].item() + e_log[e_idx].item())
                    if score > best_span_score:
                        best_span_score = score
                        best_span_prob = float(math.sqrt(max(0.0, s_probs[s_idx].item() * e_probs[e_idx].item())))
                        best_text = context_text[char_s:char_e]

            # Prefer chunk with highest answerability confidence `(1 - no_ans_p) * best_span_prob`
            cand_rank_score = (1.0 - no_ans_p) * max(best_span_prob, 1e-6)
            prev = best_per_example.get(ex_id)
            if prev is None or cand_rank_score > prev["rank_score"]:
                abstain = (no_ans_p >= no_ans_threshold) or (best_text.strip() == "")
                pred_text = "" if abstain else best_text
                conf = no_ans_p if abstain else (1.0 - no_ans_p) * best_span_prob
                best_per_example[ex_id] = {
                    "id": ex_id,
                    "raw_best_text": best_text,
                    "prediction_text": pred_text,
                    "no_ans_prob": no_ans_p,
                    "confidence": float(np.clip(conf, 0.0, 1.0)),
                    "rank_score": cand_rank_score,
                }

    predictions = []
    references = []
    ece_confs = []
    ece_accs = []

    for ex in examples:
        pred_entry = best_per_example.get(
            ex.example_id,
            {"id": ex.example_id, "raw_best_text": "", "prediction_text": "", "no_ans_prob": 0.5, "confidence": 0.5},
        )
        predictions.append({"id": ex.example_id, "prediction_text": pred_entry["prediction_text"]})
        references.append(
            {
                "id": ex.example_id,
                "answers": ex.answer_texts,
                "is_impossible": ex.is_impossible,
            }
        )

        # Binary exact correctness for ECE
        if ex.is_impossible:
            is_correct = 1.0 if normalize_arabic_text(pred_entry["prediction_text"]) == "" else 0.0
        else:
            is_correct = max(
                (compute_qa_em_f1_single(pred_entry["prediction_text"], ga)[0] for ga in ex.answer_texts),
                default=0.0,
            )
        ece_confs.append(pred_entry["confidence"])
        ece_accs.append(is_correct)

    qa_metrics = compute_qa_metrics(predictions, references)
    ece_metrics = compute_ece(ece_confs, ece_accs, n_bins=15)

    extra_tuned: Dict[str, float] = {}
    if tune_no_ans_threshold and examples:
        best_thr = no_ans_threshold
        best_tuned_f1 = qa_metrics["f1"]
        best_tuned_no_ans_f1 = qa_metrics["no_ans_f1"]
        for thr in np.linspace(0.1, 0.9, 17):
            thr_preds = []
            for ex in examples:
                entry = best_per_example.get(ex.example_id)
                if entry is None:
                    txt = ""
                else:
                    abstain = (entry["no_ans_prob"] >= float(thr)) or (entry["raw_best_text"].strip() == "")
                    txt = "" if abstain else entry["raw_best_text"]
                thr_preds.append({"id": ex.example_id, "prediction_text": txt})
            res_thr = compute_qa_metrics(thr_preds, references)
            if res_thr["f1"] > best_tuned_f1:
                best_tuned_f1 = res_thr["f1"]
                best_tuned_no_ans_f1 = res_thr["no_ans_f1"]
                best_thr = float(thr)
        extra_tuned = {
            "best_no_ans_threshold": round(best_thr, 4),
            "tuned_f1": round(best_tuned_f1, 6),
            "tuned_no_ans_f1": round(best_tuned_no_ans_f1, 6),
        }

    return {
        "eval_loss": round(total_loss / max(1, n_batches), 6),
        **qa_metrics,
        **extra_tuned,
        "ece": ece_metrics["ece"],
    }


def save_checkpoint(
    output_dir: Path,
    epoch: int,
    global_step: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    best_metric: float,
    metrics: Dict[str, Any],
    is_best: bool,
    keep_last_n: int = 2,
) -> Path:
    """Save resumable checkpoint and prune older epoch checkpoints to save Kaggle disk space."""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_model = model.module if isinstance(model, DDP) else model

    state = {
        "epoch": epoch,
        "global_step": global_step,
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "best_metric": best_metric,
        "metrics": metrics,
    }

    epoch_path = output_dir / f"checkpoint_epoch_{epoch}.pt"
    latest_path = output_dir / "latest_checkpoint.pt"
    torch.save(state, epoch_path)
    torch.save(state, latest_path)

    if is_best:
        torch.save(state, output_dir / "best_checkpoint.pt")

    # Prune old epoch checkpoints beyond `keep_last_n`
    if keep_last_n > 0:
        existing = sorted(
            output_dir.glob("checkpoint_epoch_*.pt"),
            key=lambda p: int(p.stem.split("_")[-1]),
        )
        for old_ckpt in existing[:-keep_last_n]:
            try:
                old_ckpt.unlink()
            except OSError:
                pass

    return latest_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 1 Baseline Trainer for mmBERT Arabic NLP (Kaggle T4 x2 FP16 + DDP)"
    )
    parser.add_argument("--task", type=str, choices=["wojood_ner", "tydiqa_ar", "arabicaqa"], default=None)
    parser.add_argument("--config", type=str, default=None, help="Path to task YAML config.")
    parser.add_argument("--hardware_config", type=str, default="configs/kaggle_t4x2.yaml")
    parser.add_argument("--model_name_or_path", type=str, default=None)
    parser.add_argument("--attn_implementation", type=str, choices=list(ALLOWED_T4_ATTN_IMPLS), default=None)
    parser.add_argument("--freeze_embeddings", type=str2bool, default=True)
    parser.add_argument("--gradient_checkpointing", type=str2bool, default=True)
    parser.add_argument("--fp16", type=str2bool, default=True)
    parser.add_argument("--ner_mode", type=str, choices=["nested", "flat"], default=None)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--grad_accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--resume_from", type=str, default=None, help="Checkpoint path or 'auto'.")
    parser.add_argument("--dry_run", action="store_true", help="Run 10 steps on synthetic/tiny subset.")
    parser.add_argument(
        "--tiny_dummy_model",
        action="store_true",
        help="Use TinyModernBertBackbone + SimpleArabicTokenizer (offline smoke testing).",
    )
    parser.add_argument("--save_checkpoints", type=str2bool, default=True)
    parser.add_argument(
        "--hf_backup_repo",
        type=str,
        default=None,
        help="Optional HF Hub repo ID for zero-disk compact FP16 trainable-weights backup (uses HF_TOKEN).",
    )
    return parser.parse_args()


def run_training(args: argparse.Namespace) -> Dict[str, Any]:
    is_distributed, rank, local_rank, world_size, device = setup_distributed()
    is_main = rank == 0

    logging.basicConfig(
        level=logging.INFO if is_main else logging.WARNING,
        format=f"[Rank {rank}] %(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )

    try:
        hw_cfg = load_yaml_config(args.hardware_config).get("hardware", {}) if Path(args.hardware_config).exists() else {}
        if hw_cfg.get("bf16", False):
            raise ValueError("BF16 is strictly forbidden on NVIDIA T4 (sm_75). Set bf16: false and fp16: true.")
        task_cfg = load_yaml_config(args.config) if args.config else {}

        task = args.task or task_cfg.get("task")
        if not task:
            raise ValueError("Please specify --task {wojood_ner, tydiqa_ar, arabicaqa} or --config.")

        ds_cfg = task_cfg.get("dataset", {})
        tr_cfg = task_cfg.get("training", {})

        model_name = args.model_name_or_path or task_cfg.get("model_name_or_path", "jhu-clsp/mmbert-base")
        attn_impl = args.attn_implementation or hw_cfg.get("attn_implementation", "sdpa")
        freeze_emb = args.freeze_embeddings
        grad_ckpt = args.gradient_checkpointing
        use_fp16 = args.fp16 and device.type == "cuda"
        seed = args.seed if args.seed is not None else int(hw_cfg.get("seed", 42))
        output_dir = Path(args.output_dir or task_cfg.get("output_dir", f"outputs/stage1_{task}"))

        epochs = 1 if args.dry_run else (args.epochs or int(tr_cfg.get("epochs", 5)))
        batch_size = args.batch_size or int(tr_cfg.get("per_device_train_batch_size", 4 if not args.dry_run else 2))
        eval_batch_size = int(tr_cfg.get("per_device_eval_batch_size", max(2, batch_size)))
        grad_accum = 1 if args.dry_run else (args.grad_accum or int(tr_cfg.get("gradient_accumulation_steps", 2)))
        lr = args.lr or float(tr_cfg.get("learning_rate", 2e-5))
        head_lr = float(tr_cfg.get("head_learning_rate", lr * 3.0))
        weight_decay = float(tr_cfg.get("weight_decay", 0.01))
        warmup_ratio = float(tr_cfg.get("warmup_ratio", 0.1))
        max_grad_norm = float(tr_cfg.get("max_grad_norm", 1.0))
        dropout = float(tr_cfg.get("dropout", 0.1))
        num_workers = 0 if (args.dry_run or device.type == "cpu") else int(hw_cfg.get("num_workers", 2))
        keep_last_n = int(hw_cfg.get("keep_last_n_checkpoints", 2))

        seed_everything(seed, rank=rank)
        if is_main:
            output_dir.mkdir(parents=True, exist_ok=True)
            logger.info(
                "Starting Stage 1 Baseline | task=%s | device=%s | world_size=%d | fp16=%s | "
                "attn=%s | freeze_emb=%s | grad_ckpt=%s | dry_run=%s",
                task,
                device,
                world_size,
                use_fp16,
                attn_impl,
                freeze_emb,
                grad_ckpt,
                args.dry_run,
            )

        # 1. Load Tokenizer & Backbone
        if args.tiny_dummy_model:
            tokenizer = SimpleArabicTokenizer(vocab_size=2048)
            backbone: nn.Module = TinyModernBertBackbone(vocab_size=2048, hidden_size=128, num_hidden_layers=2)
            if freeze_emb:
                freeze_embedding_table(backbone)
            if grad_ckpt:
                enable_gradient_checkpointing_safe(backbone, embeddings_frozen=freeze_emb)
            arch_info = inspect_mmbert_architecture(backbone)
        else:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
            backbone, arch_info = load_mmbert_backbone(
                model_name_or_path=model_name,
                attn_implementation=attn_impl,
                freeze_embeddings=freeze_emb,
                gradient_checkpointing=grad_ckpt,
            )

        pad_token_id = getattr(tokenizer, "pad_token_id", 0) or 0

        if is_main:
            logger.info("Inspected Backbone Architecture: %s", json.dumps(arch_info, indent=2))
            with open(output_dir / "architecture_summary.json", "w", encoding="utf-8") as f:
                json.dump(arch_info, f, indent=2)

        # 2. Load Datasets & Build Task Model
        schema: Optional[WojoodLabelSchema] = None
        eval_qa_examples: Optional[List[QAExample]] = None

        if task == "wojood_ner":
            ner_mode = args.ner_mode or ds_cfg.get("ner_mode", "nested")
            max_length = args.max_length or int(ds_cfg.get("max_length", 512))
            if args.dry_run:
                train_ex, schema = create_synthetic_wojood_examples(num_examples=40, ner_mode=ner_mode)
                val_ex, _ = create_synthetic_wojood_examples(num_examples=12, ner_mode=ner_mode)
            else:
                splits, schema = load_wojood_splits(
                    dataset_name=ds_cfg.get("name", "SinaLab/Wojood"),
                    ner_mode=ner_mode,
                    entity_types=ds_cfg.get("entity_types"),
                    data_dir=ds_cfg.get("data_dir"),
                )
                train_ex = splits["train"]
                val_ex = splits.get("validation", splits.get("test", train_ex[:100]))

            train_ds = WojoodDataset(
                train_ex,
                tokenizer,
                schema,
                max_length=max_length,
                label_all_tokens=bool(ds_cfg.get("label_all_tokens", False)),
            )
            val_ds = WojoodDataset(
                val_ex,
                tokenizer,
                schema,
                max_length=max_length,
                label_all_tokens=bool(ds_cfg.get("label_all_tokens", False)),
            )
            collate_fn = partial(wojood_collate_fn, pad_token_id=pad_token_id)

            model: nn.Module = MmBertForNestedNER(
                backbone=backbone,
                num_labels=schema.num_labels,
                ner_mode=ner_mode,
                dropout=dropout,
                pos_weight=float(tr_cfg.get("pos_weight", 2.0)),
            )
            eval_metric_key = tr_cfg.get("eval_metric", "nested_micro_f1" if ner_mode == "nested" else "flat_micro_f1")

        else:
            # Extractive QA (`tydiqa_ar` or `arabicaqa`)
            default_max_len = 2048 if task == "tydiqa_ar" else 512
            max_length = args.max_length or int(ds_cfg.get("max_length", default_max_len))
            doc_stride = int(ds_cfg.get("doc_stride", 512 if task == "tydiqa_ar" else 128))
            if args.dry_run:
                # Keep dry_run snappy while still testing multi-chunk / Arabic alignment
                max_length = min(max_length, 512 if args.tiny_dummy_model else max_length)
                train_qa = create_synthetic_qa_examples(num_examples=32, long_context=(task == "tydiqa_ar"))
                eval_qa_examples = create_synthetic_qa_examples(num_examples=12, long_context=(task == "tydiqa_ar"))
            elif task == "tydiqa_ar":
                train_qa = load_tydiqa_arabic(
                    split="train",
                    dataset_name=ds_cfg.get("name", "google-research-datasets/tydiqa"),
                    config_name=ds_cfg.get("config_name", "primary_task"),
                    language=ds_cfg.get("language", "arabic"),
                    keep_unanswerable=bool(ds_cfg.get("keep_unanswerable", True)),
                )
                eval_qa_examples = load_tydiqa_arabic(
                    split="validation",
                    dataset_name=ds_cfg.get("name", "google-research-datasets/tydiqa"),
                    config_name=ds_cfg.get("config_name", "primary_task"),
                    language=ds_cfg.get("language", "arabic"),
                    keep_unanswerable=bool(ds_cfg.get("keep_unanswerable", True)),
                )
            else:
                train_qa = load_arabicaqa(
                    split="train",
                    data_dir=ds_cfg.get("data_dir", "data/arabicaqa"),
                    file_name=ds_cfg.get("train_file"),
                    hf_fallback=ds_cfg.get("hf_fallback"),
                    keep_unanswerable=bool(ds_cfg.get("keep_unanswerable", True)),
                )
                eval_qa_examples = load_arabicaqa(
                    split="validation",
                    data_dir=ds_cfg.get("data_dir", "data/arabicaqa"),
                    file_name=ds_cfg.get("validation_file"),
                    hf_fallback=ds_cfg.get("hf_fallback"),
                    keep_unanswerable=bool(ds_cfg.get("keep_unanswerable", True)),
                )

            train_ds = ArabicQADataset(
                train_qa, tokenizer, max_length=max_length, doc_stride=doc_stride, is_training=True
            )
            del train_qa
            val_ds = (
                ArabicQADataset(
                    eval_qa_examples, tokenizer, max_length=max_length, doc_stride=doc_stride, is_training=False
                )
                if is_main
                else ArabicQADataset([], tokenizer, max_length=max_length, doc_stride=doc_stride, is_training=False)
            )
            if not is_main:
                eval_qa_examples = []
            collate_fn = partial(qa_collate_fn, pad_token_id=pad_token_id)

            # Compute class-weighted NoAns pos_weight for imbalanced QA splits (e.g. ArabicaQA ~4% NoAns)
            raw_pos_w = tr_cfg.get("no_ans_pos_weight", "auto" if task == "arabicaqa" else 1.0)
            if str(raw_pos_w).lower() == "auto":
                n_no_ans = sum(1 for f in train_ds.features if f["is_impossible"] > 0.5)
                n_has_ans = len(train_ds.features) - n_no_ans
                no_ans_pos_weight = float(min(25.0, max(1.0, n_has_ans / max(1, n_no_ans))))
            else:
                no_ans_pos_weight = float(raw_pos_w)

            model = MmBertForExtractiveQA(
                backbone=backbone,
                dropout=dropout,
                no_ans_loss_weight=float(tr_cfg.get("no_ans_loss_weight", 1.0)),
                no_ans_pos_weight=no_ans_pos_weight,
            )
            eval_metric_key = tr_cfg.get("eval_metric", "f1")

        model.to(device)
        if is_distributed:
            model = DDP(
                model,
                device_ids=[local_rank] if device.type == "cuda" else None,
                output_device=local_rank if device.type == "cuda" else None,
                find_unused_parameters=bool(hw_cfg.get("ddp_find_unused_parameters", False)),
            )

        train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if is_distributed else None
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_fn,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_fn,
        )

        steps_per_epoch = 10 if args.dry_run else max(1, math.ceil(len(train_loader) / grad_accum))
        total_steps = steps_per_epoch * epochs

        optimizer, scheduler = build_optimizer_and_scheduler(
            model=model,
            backbone_lr=lr,
            head_lr=head_lr,
            weight_decay=weight_decay,
            total_steps=total_steps,
            warmup_ratio=warmup_ratio,
        )
        scaler = create_grad_scaler(device, use_fp16)

        # 3. Optional Resume from Checkpoint
        start_epoch = 1
        global_step = 0
        best_metric = -1.0
        history: List[Dict[str, Any]] = []

        resume_path: Optional[Path] = None
        if args.resume_from == "auto":
            candidate = output_dir / "latest_checkpoint.pt"
            if candidate.exists():
                resume_path = candidate
        elif args.resume_from:
            resume_path = Path(args.resume_from)

        if resume_path and resume_path.exists():
            ckpt = torch.load(resume_path, map_location=device, weights_only=False)
            raw_model = model.module if isinstance(model, DDP) else model
            raw_model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if ckpt.get("scaler_state_dict") is not None and scaler is not None:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch = int(ckpt["epoch"]) + 1
            global_step = int(ckpt["global_step"])
            best_metric = float(ckpt.get("best_metric", -1.0))
            if is_main:
                logger.info("Resumed from %s (next epoch=%d, global_step=%d)", resume_path, start_epoch, global_step)

        history_path = output_dir / "metrics_history.json"
        if history_path.exists() and start_epoch > 1:
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)

        # 4. Training Loop
        max_dry_run_steps = 10
        final_metrics: Dict[str, Any] = {}

        for epoch in range(start_epoch, epochs + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            epoch_loss = 0.0
            opt_steps_in_epoch = 0
            t0 = time.perf_counter()

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            for step_idx, batch in enumerate(train_loader, start=1):
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)

                with get_amp_autocast(device, use_fp16):
                    if task == "wojood_ner":
                        outputs = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=batch["labels"].to(device, non_blocking=True),
                            loss_mask=batch["loss_mask"].to(device, non_blocking=True),
                        )
                    else:
                        outputs = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            start_positions=batch["start_positions"].to(device, non_blocking=True),
                            end_positions=batch["end_positions"].to(device, non_blocking=True),
                            is_impossible=batch["is_impossible"].to(device, non_blocking=True),
                        )
                    loss = outputs["loss"] / grad_accum

                scaler.scale(loss).backward()
                epoch_loss += float(outputs["loss"].item())

                if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], max_grad_norm
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    global_step += 1
                    opt_steps_in_epoch += 1

                    if is_main and (global_step % int(tr_cfg.get("logging_steps", 25)) == 0 or args.dry_run):
                        logger.info(
                            "Epoch %d | Step %d | loss=%.4f | lr=%.2e",
                            epoch,
                            global_step,
                            float(outputs["loss"].item()),
                            scheduler.get_last_lr()[0],
                        )

                    if args.dry_run and opt_steps_in_epoch >= max_dry_run_steps:
                        break

            elapsed_sec = time.perf_counter() - t0
            avg_train_loss = epoch_loss / max(1, step_idx)
            peak_vram_mb = (
                torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
            )

            # 5. Evaluate on Rank 0 & Save Epoch Checkpoint + JSON Logs
            if is_distributed:
                dist.barrier()

            if is_main:
                eval_model = model.module if isinstance(model, DDP) else model
                if task == "wojood_ner":
                    eval_metrics = evaluate_wojood_ner(
                        eval_model,
                        val_loader,
                        schema=schema,  # type: ignore[arg-type]
                        device=device,
                        use_fp16=use_fp16,
                        pred_threshold=float(tr_cfg.get("pred_threshold", 0.5)),
                    )
                else:
                    eval_metrics = evaluate_extractive_qa(
                        eval_model,
                        val_loader,
                        examples=eval_qa_examples or [],
                        device=device,
                        use_fp16=use_fp16,
                        max_answer_length=int(ds_cfg.get("max_answer_length", 64)),
                        no_ans_threshold=float(tr_cfg.get("no_ans_threshold", 0.5)),
                        tune_no_ans_threshold=bool(tr_cfg.get("tune_no_ans_threshold", True)),
                    )

                current_score = float(eval_metrics.get(eval_metric_key, 0.0))
                is_best = current_score >= best_metric
                if is_best:
                    best_metric = current_score

                epoch_record = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "train_loss": round(avg_train_loss, 6),
                    "epoch_time_sec": round(elapsed_sec, 2),
                    "peak_vram_mb": round(peak_vram_mb, 2),
                    "best_metric_name": eval_metric_key,
                    "best_metric_value": round(best_metric, 6),
                    **eval_metrics,
                }
                history.append(epoch_record)
                final_metrics = epoch_record

                with open(output_dir / f"metrics_epoch_{epoch}.json", "w", encoding="utf-8") as f:
                    json.dump(epoch_record, f, indent=2, ensure_ascii=False)
                with open(history_path, "w", encoding="utf-8") as f:
                    json.dump(history, f, indent=2, ensure_ascii=False)

                if getattr(args, "save_checkpoints", True):
                    save_checkpoint(
                        output_dir=output_dir,
                        epoch=epoch,
                        global_step=global_step,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        best_metric=best_metric,
                        metrics=epoch_record,
                        is_best=is_best,
                        keep_last_n=keep_last_n,
                    )

                hf_backup_repo = getattr(args, "hf_backup_repo", None)
                if hf_backup_repo:
                    upload_compact_checkpoint_to_hf(
                        model,
                        repo_id=hf_backup_repo,
                        stage_prefix="stage1",
                        run_subdir=output_dir.name,
                        epoch=epoch,
                        global_step=global_step,
                        best_metric=best_metric,
                        metrics=epoch_record,
                        is_best=is_best,
                        extra_files=[output_dir / f"metrics_epoch_{epoch}.json", history_path],
                    )

                logger.info(
                    "Epoch %d Done (%.1fs, peak VRAM=%.1f MB) | train_loss=%.4f | %s=%.4f | ece=%.4f",
                    epoch,
                    elapsed_sec,
                    peak_vram_mb,
                    avg_train_loss,
                    eval_metric_key,
                    current_score,
                    eval_metrics.get("ece", 0.0),
                )

            if is_distributed:
                dist.barrier()

        return final_metrics
    finally:
        cleanup_distributed(is_distributed)


if __name__ == "__main__":
    cli_args = parse_args()
    run_training(cli_args)
