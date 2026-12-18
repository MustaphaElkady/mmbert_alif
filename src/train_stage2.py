"""Stage 2 DDP-ready FP16 Trainer: Multi-Timescale ALIF Head & Matched Non-Spiking Controls.

Supports `--head_type {linear, dual_gru, multi_lif, multi_alif}` on:
- `wojood_ner` (Arabic Flat & Nested NER)
- `arabicaqa` (Arabic Extractive QA: HasAns + NoAns)
- `tydiqa_ar` (Arabic Long-Context Extractive QA up to 2048-4096)

Strictly enforces ANTIGRAVITY_GUARDRAILS.md:
- FP16 AMP + GradScaler (no BF16), SDPA/eager only (no Flash Attention 2)
- Frozen 256k embedding table by default (`--freeze_embeddings True`)
- FP32 membrane dynamics inside `autocast(enabled=False)` + Chunked ALIF for L >= 1024
- Epoch-1 `gamma_warmup` scheduling
- Logs `fast_firing_rate`, `slow_firing_rate`, `fast_dead_neuron_pct`, `slow_dead_neuron_pct`
  every 50 steps and emits a WARNING if firing rate falls outside `[0.05, 0.95]`
- Resumable epoch checkpoints + JSON metric logs + `--dry_run` (10 steps)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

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
    load_wojood_splits,
    wojood_collate_fn,
)
from src.models.heads.control_heads import (
    MmBertStage2Model,
    build_stage2_ner_head,
    build_stage2_qa_head,
    count_trainable_params,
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
from src.utils.hf_checkpoint import (
    extract_compact_trainable_state,
    load_compact_trainable_state,
    upload_compact_checkpoint_to_hf,
)

logger = logging.getLogger("stage2_train")

ALLOWED_HEAD_TYPES = ("linear", "dual_gru", "multi_lif", "multi_alif")


def parse_stage2_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 2 Trainer: Multi-Timescale ALIF Head & Matched Controls (Kaggle T4 x2)"
    )
    parser.add_argument("--task", type=str, choices=["wojood_ner", "tydiqa_ar", "arabicaqa"], default=None)
    parser.add_argument("--head_type", type=str, choices=list(ALLOWED_HEAD_TYPES), default="multi_alif")
    parser.add_argument("--config", type=str, default=None, help="Path to task YAML config.")
    parser.add_argument("--snn_config", type=str, default="configs/stage2_alif.yaml")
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
    parser.add_argument("--head_lr", type=float, default=None)
    parser.add_argument("--branch_hidden_dim", type=int, default=None)
    parser.add_argument("--fused_dim", type=int, default=None)
    parser.add_argument("--surrogate_type", type=str, choices=["atan", "fast_sigmoid"], default=None)
    parser.add_argument("--surrogate_alpha", type=float, default=None)
    parser.add_argument("--chunk_size", type=int, default=None)
    parser.add_argument("--focal_gamma", type=float, default=None)
    parser.add_argument("--gamma_warmup", type=str2bool, default=True)
    parser.add_argument(
        "--alif_spike_mode",
        type=str,
        choices=["hard", "continuous_soft", "hard_reset", "soft_reset", "state_reset"],
        default="hard",
        help="Decisive SNN falsification mode: hard, continuous_soft, hard_reset, soft_reset, or state_reset.",
    )
    parser.add_argument(
        "--alif_readout_mode",
        type=str,
        choices=["both", "spikes_only"],
        default="both",
        help="Decisive readout ablation: both (spikes + membranes) vs spikes_only (membranes zeroed).",
    )
    parser.add_argument(
        "--eval_arabic_noise",
        type=str2bool,
        default=False,
        help="If True on wojood_ner, evaluate best-epoch weights on Arabic orthographic noise p in {0.0, 0.05, 0.10, 0.20} and save robustness_noise.json.",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--resume_from", type=str, default=None)
    parser.add_argument("--save_checkpoints", type=str2bool, default=True)
    parser.add_argument(
        "--hf_backup_repo",
        type=str,
        default=None,
        help="Optional HF Hub repo ID for zero-disk compact FP16 trainable-weights backup (uses HF_TOKEN).",
    )
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--tiny_dummy_model", action="store_true")
    return parser.parse_args()


def _check_firing_rate_health(
    fast_fr: float,
    slow_fr: float,
    fast_dead: float,
    slow_dead: float,
    step: int,
) -> None:
    """Guardrail §3.2: Emit a warning if firing rate falls outside [0.05, 0.95]."""
    if fast_fr < 0.05 or fast_fr > 0.95:
        logger.warning(
            "Step %d | Fast ALIF firing_rate=%.4f outside healthy [0.05, 0.95] (dead=%.1f%%)!",
            step,
            fast_fr,
            fast_dead,
        )
    if slow_fr < 0.05 or slow_fr > 0.95:
        logger.warning(
            "Step %d | Slow ALIF firing_rate=%.4f outside healthy [0.05, 0.95] (dead=%.1f%%)!",
            step,
            slow_fr,
            slow_dead,
        )


def run_stage2_training(args: argparse.Namespace) -> Dict[str, Any]:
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
        snn_cfg = load_yaml_config(args.snn_config).get("snn", {}) if Path(args.snn_config).exists() else {}

        task = args.task or task_cfg.get("task")
        if not task:
            raise ValueError("Please specify --task {wojood_ner, tydiqa_ar, arabicaqa} or --config.")

        head_type = args.head_type or snn_cfg.get("head_type", "multi_alif")
        ds_cfg = task_cfg.get("dataset", {})
        tr_cfg = task_cfg.get("training", {})

        model_name = args.model_name_or_path or task_cfg.get("model_name_or_path", "jhu-clsp/mmbert-base")
        attn_impl = args.attn_implementation or hw_cfg.get("attn_implementation", "sdpa")
        freeze_emb = args.freeze_embeddings
        grad_ckpt = args.gradient_checkpointing
        use_fp16 = args.fp16 and device.type == "cuda"
        seed = args.seed if args.seed is not None else int(hw_cfg.get("seed", 42))
        output_dir = Path(args.output_dir or f"outputs/stage2_{task}_{head_type}")

        epochs = 1 if args.dry_run else (args.epochs or int(tr_cfg.get("epochs", 5)))
        batch_size = args.batch_size or int(tr_cfg.get("per_device_train_batch_size", 4 if not args.dry_run else 2))
        eval_batch_size = int(tr_cfg.get("per_device_eval_batch_size", max(2, batch_size)))
        grad_accum = 1 if args.dry_run else (args.grad_accum or int(tr_cfg.get("gradient_accumulation_steps", 2)))
        lr = args.lr or float(tr_cfg.get("learning_rate", 2e-5))
        head_lr = args.head_lr or float(tr_cfg.get("head_learning_rate", 2e-4))
        weight_decay = float(tr_cfg.get("weight_decay", 0.01))
        warmup_ratio = float(tr_cfg.get("warmup_ratio", 0.1))
        max_grad_norm = float(tr_cfg.get("max_grad_norm", 1.0))
        dropout = float(tr_cfg.get("dropout", 0.1))
        num_workers = 0 if (args.dry_run or device.type == "cpu") else int(hw_cfg.get("num_workers", 2))
        keep_last_n = int(hw_cfg.get("keep_last_n_checkpoints", 2))

        # SNN hyperparameters
        branch_hidden_dim = args.branch_hidden_dim or int(
            snn_cfg.get("branch_hidden_dim", 32 if args.tiny_dummy_model else 192)
        )
        fused_dim = args.fused_dim or int(
            snn_cfg.get("fused_dim", 64 if args.tiny_dummy_model else 384)
        )
        surrogate_type = args.surrogate_type or snn_cfg.get("surrogate_type", "atan")
        surrogate_alpha = args.surrogate_alpha or float(snn_cfg.get("surrogate_alpha", 2.0))
        chunk_size = args.chunk_size or int(snn_cfg.get("chunk_size", 256))
        focal_gamma = args.focal_gamma if args.focal_gamma is not None else float(snn_cfg.get("focal_gamma", 1.0))
        gamma_warmup = args.gamma_warmup
        alif_spike_mode = getattr(args, "alif_spike_mode", "hard")
        alif_readout_mode = getattr(args, "alif_readout_mode", "both")
        eval_arabic_noise = bool(getattr(args, "eval_arabic_noise", False))
        snn_log_interval = int(snn_cfg.get("snn_log_interval", 50))

        seed_everything(seed, rank=rank)
        if is_main:
            output_dir.mkdir(parents=True, exist_ok=True)
            logger.info(
                "Starting Stage 2 | task=%s | head=%s | device=%s | world_size=%d | fp16=%s | "
                "attn=%s | freeze_emb=%s | grad_ckpt=%s | dry_run=%s",
                task,
                head_type,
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

        hidden_size = int(backbone.config.hidden_size)
        pad_token_id = getattr(tokenizer, "pad_token_id", 0) or 0

        # 2. Load Datasets & Build Stage 2 Model
        schema: Optional[WojoodLabelSchema] = None
        eval_qa_examples: Optional[List[QAExample]] = None
        head_info: Dict[str, Any] = {}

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
                train_ex, tokenizer, schema, max_length=max_length,
                label_all_tokens=bool(ds_cfg.get("label_all_tokens", False)),
            )
            val_ds = WojoodDataset(
                val_ex, tokenizer, schema, max_length=max_length,
                label_all_tokens=bool(ds_cfg.get("label_all_tokens", False)),
            )
            collate_fn = partial(wojood_collate_fn, pad_token_id=pad_token_id)

            if head_type == "linear":
                model: nn.Module = MmBertForNestedNER(
                    backbone=backbone,
                    num_labels=schema.num_labels,
                    ner_mode=ner_mode,
                    dropout=dropout,
                    pos_weight=float(tr_cfg.get("pos_weight", 2.0)),
                )
                head_info = {"head_type": "linear", "trainable_params": count_trainable_params(model.classifier)}
            else:
                head, head_info = build_stage2_ner_head(
                    head_type=head_type,
                    input_dim=hidden_size,
                    num_labels=schema.num_labels,
                    ner_mode=ner_mode,
                    branch_hidden_dim=branch_hidden_dim,
                    fused_dim=fused_dim,
                    surrogate_type=surrogate_type,
                    surrogate_alpha=surrogate_alpha,
                    chunk_size=chunk_size,
                    dropout=dropout,
                    pos_weight=float(tr_cfg.get("pos_weight", 2.0)),
                    focal_gamma=focal_gamma,
                    spike_mode=alif_spike_mode,
                    readout_mode=alif_readout_mode,
                )
                model = MmBertStage2Model(backbone=backbone, head=head, task_type="ner")
            eval_metric_key = tr_cfg.get("eval_metric", "nested_micro_f1" if ner_mode == "nested" else "flat_micro_f1")

        else:
            default_max_len = 2048 if task == "tydiqa_ar" else 512
            max_length = args.max_length or int(ds_cfg.get("max_length", default_max_len))
            doc_stride = int(ds_cfg.get("doc_stride", 512 if task == "tydiqa_ar" else 128))
            if args.dry_run:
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

            raw_pos_w = tr_cfg.get("no_ans_pos_weight", "auto" if task == "arabicaqa" else 1.0)
            if str(raw_pos_w).lower() == "auto":
                n_no_ans = sum(1 for f in train_ds.features if f["is_impossible"] > 0.5)
                n_has_ans = len(train_ds.features) - n_no_ans
                no_ans_pos_weight = float(min(25.0, max(1.0, n_has_ans / max(1, n_no_ans))))
            else:
                no_ans_pos_weight = float(raw_pos_w)

            if head_type == "linear":
                model = MmBertForExtractiveQA(
                    backbone=backbone,
                    dropout=dropout,
                    no_ans_loss_weight=float(tr_cfg.get("no_ans_loss_weight", 1.0)),
                    no_ans_pos_weight=no_ans_pos_weight,
                    spike_mode=alif_spike_mode,
                    readout_mode=alif_readout_mode,
                )
                head_info = {
                    "head_type": "linear",
                    "trainable_params": count_trainable_params(model.qa_outputs) + count_trainable_params(model.no_ans_head),
                }
            else:
                head, head_info = build_stage2_qa_head(
                    head_type=head_type,
                    input_dim=hidden_size,
                    branch_hidden_dim=branch_hidden_dim,
                    fused_dim=fused_dim,
                    surrogate_type=surrogate_type,
                    surrogate_alpha=surrogate_alpha,
                    chunk_size=chunk_size,
                    dropout=dropout,
                    no_ans_loss_weight=float(tr_cfg.get("no_ans_loss_weight", 1.0)),
                    no_ans_pos_weight=no_ans_pos_weight,
                    spike_mode=alif_spike_mode,
                    readout_mode=alif_readout_mode,
                )
                model = MmBertStage2Model(backbone=backbone, head=head, task_type="qa")
            eval_metric_key = tr_cfg.get("eval_metric", "f1")

        if is_main:
            arch_payload = {"backbone": arch_info, "head": head_info}
            logger.info("Stage 2 Head Summary: %s", json.dumps(head_info, indent=2))
            with open(output_dir / "architecture_summary.json", "w", encoding="utf-8") as f:
                json.dump(arch_payload, f, indent=2)

        model.to(device)
        if is_distributed:
            model = DDP(
                model,
                device_ids=[local_rank] if device.type == "cuda" else None,
                output_device=local_rank if device.type == "cuda" else None,
                find_unused_parameters=bool(hw_cfg.get("ddp_find_unused_parameters", False)),
            )

        train_sampler = (
            DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
            if is_distributed
            else None
        )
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

        # 3. Optional Resume
        start_epoch = 1
        global_step = 0
        best_metric = -1.0
        history: List[Dict[str, Any]] = []

        resume_path: Optional[Path] = None
        if args.resume_from == "auto":
            cand = output_dir / "latest_checkpoint.pt"
            if cand.exists():
                resume_path = cand
        elif args.resume_from:
            resume_path = Path(args.resume_from)

        if resume_path and resume_path.exists():
            ckpt = torch.load(resume_path, map_location=device, weights_only=False)
            raw_m = model.module if isinstance(model, DDP) else model
            raw_m.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if ckpt.get("scaler_state_dict") is not None and scaler is not None:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch = int(ckpt["epoch"]) + 1
            global_step = int(ckpt["global_step"])
            best_metric = float(ckpt.get("best_metric", -1.0))
            if is_main:
                logger.info("Resumed Stage 2 from %s (next epoch=%d)", resume_path, start_epoch)

        history_path = output_dir / "metrics_history.json"
        if history_path.exists() and start_epoch > 1:
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)

        # 4. Training Loop
        max_dry_run_steps = 10
        final_metrics: Dict[str, Any] = {}
        raw_model_ref = model.module if isinstance(model, DDP) else model
        best_compact_state: Optional[Dict[str, Any]] = None

        for epoch in range(start_epoch, epochs + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            epoch_loss = 0.0
            opt_steps_in_epoch = 0
            t0 = time.perf_counter()

            fast_fr_acc, slow_fr_acc = 0.0, 0.0
            fast_dead_acc, slow_dead_acc = 0.0, 0.0
            snn_stat_batches = 0

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            for step_idx, batch in enumerate(train_loader, start=1):
                # Epoch-1 gamma warmup: smoothly ramp adaptive threshold strength 0.1 -> 1.0
                if gamma_warmup and hasattr(raw_model_ref, "set_gamma_scale"):
                    if epoch == 1:
                        prog = min(1.0, float(opt_steps_in_epoch) / float(max(1, steps_per_epoch)))
                        raw_model_ref.set_gamma_scale(0.1 + 0.9 * prog)
                    else:
                        raw_model_ref.set_gamma_scale(1.0)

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

                if "fast_firing_rate" in outputs:
                    ffr = float(outputs["fast_firing_rate"].item())
                    sfr = float(outputs["slow_firing_rate"].item())
                    fdead = float(outputs["fast_dead_neuron_pct"].item())
                    sdead = float(outputs["slow_dead_neuron_pct"].item())
                    fast_fr_acc += ffr
                    slow_fr_acc += sfr
                    fast_dead_acc += fdead
                    slow_dead_acc += sdead
                    snn_stat_batches += 1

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

                    if is_main and (global_step % snn_log_interval == 0 or args.dry_run):
                        snn_msg = ""
                        if "fast_firing_rate" in outputs:
                            ffr = float(outputs["fast_firing_rate"].item())
                            sfr = float(outputs["slow_firing_rate"].item())
                            fdead = float(outputs["fast_dead_neuron_pct"].item())
                            sdead = float(outputs["slow_dead_neuron_pct"].item())
                            snn_msg = (
                                f" | fast_fr={ffr:.3f} (dead={fdead:.1f}%) "
                                f"| slow_fr={sfr:.3f} (dead={sdead:.1f}%)"
                            )
                            _check_firing_rate_health(ffr, sfr, fdead, sdead, global_step)
                        logger.info(
                            "Epoch %d | Step %d | loss=%.4f | lr=%.2e%s",
                            epoch,
                            global_step,
                            float(outputs["loss"].item()),
                            scheduler.get_last_lr()[0],
                            snn_msg,
                        )

                    if args.dry_run and opt_steps_in_epoch >= max_dry_run_steps:
                        break

            elapsed_sec = time.perf_counter() - t0
            avg_train_loss = epoch_loss / max(1, step_idx)
            peak_vram_mb = (
                torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
            )

            snn_epoch_stats: Dict[str, float] = {}
            if snn_stat_batches > 0:
                snn_epoch_stats = {
                    "fast_firing_rate": round(fast_fr_acc / snn_stat_batches, 6),
                    "slow_firing_rate": round(slow_fr_acc / snn_stat_batches, 6),
                    "fast_dead_neuron_pct": round(fast_dead_acc / snn_stat_batches, 4),
                    "slow_dead_neuron_pct": round(slow_dead_acc / snn_stat_batches, 4),
                }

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
                    if eval_arabic_noise and task == "wojood_ner":
                        best_compact_state = extract_compact_trainable_state(
                            raw_model_ref,
                            epoch=epoch,
                            global_step=global_step,
                            best_metric=best_metric,
                            fp16_matrices=False,
                        )

                epoch_record = {
                    "epoch": epoch,
                    "head_type": head_type,
                    "alif_spike_mode": alif_spike_mode,
                    "alif_readout_mode": alif_readout_mode,
                    "global_step": global_step,
                    "train_loss": round(avg_train_loss, 6),
                    "epoch_time_sec": round(elapsed_sec, 2),
                    "peak_vram_mb": round(peak_vram_mb, 2),
                    "best_metric_name": eval_metric_key,
                    "best_metric_value": round(best_metric, 6),
                    **snn_epoch_stats,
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
                        stage_prefix="stage2",
                        run_subdir=output_dir.name,
                        epoch=epoch,
                        global_step=global_step,
                        best_metric=best_metric,
                        metrics=epoch_record,
                        is_best=is_best,
                        extra_files=[output_dir / f"metrics_epoch_{epoch}.json", history_path],
                    )

                logger.info(
                    "Stage 2 (%s) Epoch %d Done (%.1fs, VRAM=%.1f MB) | loss=%.4f | %s=%.4f | ece=%.4f",
                    head_type,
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

        if is_main and eval_arabic_noise and task == "wojood_ner" and schema is not None:
            from src.eval.arabic_robustness import perturb_wojood_examples

            if best_compact_state is not None:
                load_compact_trainable_state(
                    raw_model_ref,
                    best_compact_state,
                    map_location=device,
                    strict_trainable=False,
                )
            raw_model_ref.eval()
            noise_levels = (0.0, 0.05, 0.10, 0.20)
            noise_rows: List[Dict[str, Any]] = []
            t_rob = time.perf_counter()
            for p_noise in noise_levels:
                p_ex = perturb_wojood_examples(val_ex, noise_prob=float(p_noise), seed=seed)
                p_ds = WojoodDataset(
                    p_ex,
                    tokenizer,
                    schema,
                    max_length=max_length,
                    label_all_tokens=bool(ds_cfg.get("label_all_tokens", False)),
                )
                p_loader = DataLoader(
                    p_ds,
                    batch_size=eval_batch_size,
                    shuffle=False,
                    num_workers=0,
                    collate_fn=collate_fn,
                )
                p_metrics = evaluate_wojood_ner(
                    raw_model_ref,
                    p_loader,
                    schema=schema,
                    device=device,
                    use_fp16=use_fp16,
                    pred_threshold=float(tr_cfg.get("pred_threshold", 0.5)),
                )
                noise_rows.append({"noise_prob": float(p_noise), **p_metrics})

            clean_f1 = float(noise_rows[0].get("nested_micro_f1", 0.0))
            noisy20_f1 = float(noise_rows[-1].get("nested_micro_f1", 0.0))
            inner20_f1 = float(noise_rows[-1].get("inner_nested_micro_f1", 0.0))
            rob_payload = {
                "head_type": head_type,
                "alif_spike_mode": alif_spike_mode,
                "alif_readout_mode": alif_readout_mode,
                "seed": seed,
                "best_clean_metric": round(best_metric, 6),
                "drop_0_to_20": round(noisy20_f1 - clean_f1, 6),
                "elapsed_sec": round(time.perf_counter() - t_rob, 2),
                "results": noise_rows,
            }
            rob_path = output_dir / "robustness_noise.json"
            with open(rob_path, "w", encoding="utf-8") as f:
                json.dump(rob_payload, f, indent=2, ensure_ascii=False)
            logger.info(
                "Wojood Robustness [%s|%s|%s] (%.1fs): p=0.00 %.2f%% -> p=0.05 %.2f%% -> p=0.10 %.2f%% -> p=0.20 %.2f%% (drop %+.2f%%, inner@0.20=%.2f%%)",
                head_type,
                alif_spike_mode,
                alif_readout_mode,
                rob_payload["elapsed_sec"],
                100.0 * float(noise_rows[0].get("nested_micro_f1", 0.0)),
                100.0 * float(noise_rows[1].get("nested_micro_f1", 0.0)),
                100.0 * float(noise_rows[2].get("nested_micro_f1", 0.0)),
                100.0 * noisy20_f1,
                100.0 * (noisy20_f1 - clean_f1),
                100.0 * inner20_f1,
            )
            hf_backup_repo = getattr(args, "hf_backup_repo", None)
            if hf_backup_repo:
                try:
                    import os
                    from huggingface_hub import HfApi

                    token = os.environ.get("HF_TOKEN")
                    if token:
                        HfApi(token=token).upload_file(
                            path_or_fileobj=str(rob_path),
                            path_in_repo=f"stage2/{output_dir.name}/robustness_noise.json",
                            repo_id=hf_backup_repo,
                            repo_type="model",
                            commit_message=f"Add robustness_noise.json for {output_dir.name}",
                        )
                except Exception as exc:
                    logger.warning("Failed uploading robustness_noise.json to HF (local file saved): %s", exc)

        return final_metrics
    finally:
        cleanup_distributed(is_distributed)


if __name__ == "__main__":
    cli_args = parse_stage2_args()
    run_stage2_training(cli_args)
