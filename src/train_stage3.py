"""Stage 3 DDP-ready FP16 Trainer: Mid-Network Bi-ALIF Token Router with Residual Bypass.

Supports:
- `--router_type {none, bi_alif, bi_lif, topk_mlp}` at `--split_layer 11`
- `--target_tau {0.4, 0.6, 0.8}` with spike-rate budget loss & Epoch-1 annealing
- `--head_type {linear, multi_alif}` (enabling both Stage 3 standalone and Stage 4 full integration)
- Long-context `tydiqa_ar` (2048-4096), `arabicaqa`, and `wojood_ner` on Kaggle GPU T4 x2
- Logs empirical `keep_rate`, `token_adjacency_rate`, `rate_loss`, `router_firing_rate`,
  `f1`, `tuned_f1`, `no_ans_f1`, `ece`, and `peak_vram_mb` every epoch.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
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
    build_stage2_ner_head,
    build_stage2_qa_head,
)
from src.models.mmbert_baseline import (
    ALLOWED_T4_ATTN_IMPLS,
    TinyModernBertBackbone,
    enable_gradient_checkpointing_safe,
    freeze_embedding_table,
    inspect_mmbert_architecture,
    load_mmbert_backbone,
)
from src.models.snn.routed_mmbert import RoutedMmBertEncoder, RoutedMmBertTaskModel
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
    load_compact_trainable_state,
    load_dense_teacher_weights,
    upload_compact_checkpoint_to_hf,
)

logger = logging.getLogger("stage3_train")


class _LinearNERHeadAdapter(nn.Module):
    """Thin linear NER head matching Stage 2/3 `(hidden_states, attention_mask, ...)` contract."""

    def __init__(self, hidden_size: int, num_labels: int, ner_mode: str = "nested", dropout: float = 0.1, pos_weight: float = 2.0) -> None:
        super().__init__()
        self.ner_mode = ner_mode
        self.num_labels = num_labels
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.register_buffer("pos_weight_tensor", torch.full((num_labels,), float(pos_weight), dtype=torch.float32), persistent=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        logits = self.classifier(self.dropout(hidden_states))
        loss = None
        if labels is not None:
            if self.ner_mode == "nested":
                bce = F.binary_cross_entropy_with_logits(
                    logits.float(), labels.float(),
                    pos_weight=self.pos_weight_tensor.to(device=logits.device, dtype=torch.float32),
                    reduction="none",
                )
                if loss_mask is not None:
                    mask = loss_mask.float().unsqueeze(-1)
                    loss = (bce * mask).sum() / (mask.sum().clamp_min(1.0) * self.num_labels)
                else:
                    loss = bce.mean()
            else:
                loss = F.cross_entropy(logits.float().view(-1, self.num_labels), labels.long().view(-1), ignore_index=-100)
        return {"loss": loss, "logits": logits}


class _LinearQAHeadAdapter(nn.Module):
    """Thin linear Extractive QA + NoAns head matching Stage 2/3 contract."""

    def __init__(self, hidden_size: int, dropout: float = 0.1, no_ans_loss_weight: float = 1.0, no_ans_pos_weight: float = 1.0) -> None:
        super().__init__()
        self.no_ans_loss_weight = float(no_ans_loss_weight)
        self.dropout = nn.Dropout(dropout)
        self.qa_outputs = nn.Linear(hidden_size, 2)
        self.no_ans_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )
        self.register_buffer("no_ans_pos_weight_tensor", torch.tensor([float(no_ans_pos_weight)], dtype=torch.float32), persistent=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        start_positions: Optional[torch.Tensor] = None,
        end_positions: Optional[torch.Tensor] = None,
        is_impossible: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        span_logits = self.qa_outputs(self.dropout(hidden_states))
        start_logits, end_logits = span_logits.split(1, dim=-1)
        start_logits, end_logits = start_logits.squeeze(-1), end_logits.squeeze(-1)
        no_ans_logit = self.no_ans_head(hidden_states[:, 0, :]).squeeze(-1)

        loss, span_loss, no_ans_loss = None, None, None
        if start_positions is not None and end_positions is not None:
            seq_len = start_logits.size(1)
            s_for_loss = start_logits.float()
            e_for_loss = end_logits.float()
            if attention_mask is not None:
                valid_ce = attention_mask.bool().clone()
                valid_ce[:, 0] = True
                s_for_loss = s_for_loss.masked_fill(~valid_ce, -1e4)
                e_for_loss = e_for_loss.masked_fill(~valid_ce, -1e4)
            span_loss = 0.5 * (
                F.cross_entropy(s_for_loss, start_positions.clamp(0, seq_len - 1))
                + F.cross_entropy(e_for_loss, end_positions.clamp(0, seq_len - 1))
            )
            loss = span_loss
            if is_impossible is not None:
                no_ans_loss = F.binary_cross_entropy_with_logits(
                    no_ans_logit.float(),
                    is_impossible.float(),
                    pos_weight=self.no_ans_pos_weight_tensor.to(device=no_ans_logit.device, dtype=torch.float32),
                )
                loss = span_loss + self.no_ans_loss_weight * no_ans_loss
        return {
            "loss": loss,
            "span_loss": span_loss,
            "no_ans_loss": no_ans_loss,
            "start_logits": start_logits,
            "end_logits": end_logits,
            "no_ans_logit": no_ans_logit,
        }


def parse_stage3_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3 Trainer: Bi-ALIF Token Router (Kaggle T4 x2)")
    parser.add_argument("--task", type=str, choices=["tydiqa_ar", "arabicaqa", "wojood_ner"], default=None)
    parser.add_argument("--router_type", type=str, choices=["none", "bi_alif", "bi_lif", "topk_mlp", "bi_gru"], default="bi_alif")
    parser.add_argument("--head_type", type=str, choices=["linear", "multi_alif"], default="linear")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--router_config", type=str, default="configs/stage3_router.yaml")
    parser.add_argument("--hardware_config", type=str, default="configs/kaggle_t4x2.yaml")
    parser.add_argument("--model_name_or_path", type=str, default=None)
    parser.add_argument("--attn_implementation", type=str, choices=list(ALLOWED_T4_ATTN_IMPLS), default=None)
    parser.add_argument("--freeze_embeddings", type=str2bool, default=True)
    parser.add_argument("--gradient_checkpointing", type=str2bool, default=True)
    parser.add_argument("--fp16", type=str2bool, default=True)
    parser.add_argument("--split_layer", type=int, default=None)
    parser.add_argument("--router_hidden_dim", type=int, default=None)
    parser.add_argument("--target_tau", type=float, default=None)
    parser.add_argument("--lambda_rate", type=float, default=None)
    parser.add_argument("--routing_mode", type=str, choices=["packed", "soft_mask"], default=None)
    parser.add_argument("--upper_local_mask_mode", type=str, choices=["distance_based", "anchor_global"], default=None)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--grad_accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--head_lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--resume_from", type=str, default=None)
    parser.add_argument("--save_steps", type=int, default=250, help="Save mid-epoch checkpoint every N optimizer steps (0 to disable).")
    parser.add_argument("--save_checkpoints", type=str2bool, default=True, help="Save heavy .pt checkpoints (set False on tight-quota HPC to save JSON metrics only).")
    parser.add_argument("--hf_backup_repo", type=str, default=None, help="Optional HF repo ID for live auto-upload/auto-restore (uses HF_TOKEN env var).")
    parser.add_argument(
        "--init_from_dense",
        type=str,
        default=None,
        help="Optional local path or hf://<owner>/<repo>/<path> URI of a trained Dense Teacher checkpoint for Warm-Start + KD.",
    )
    parser.add_argument("--distill_alpha", type=float, default=0.0, help="Weight on Dense Teacher logit/NoAns KD loss (0.0 disables teacher KD; e.g. 0.5).")
    parser.add_argument("--distill_temp", type=float, default=2.0, help="Softmax temperature T for Dense Teacher knowledge distillation.")
    parser.add_argument("--distill_hidden_beta", type=float, default=0.0, help="Weight on valid-token cosine hidden-state alignment vs Dense Teacher (e.g. 0.1).")
    parser.add_argument("--tau_anneal_epochs", type=float, default=0.0, help="Linearly anneal routing keep-rate tau from 1.0 -> target_tau over first N epochs (e.g. 0.5).")
    parser.add_argument(
        "--freeze_backbone_for_router",
        type=str2bool,
        default=False,
        help="Plug-and-play mode: freeze trained Dense backbone & head (in eval mode) and train ONLY the 0.9M router + residual bypass.",
    )
    parser.add_argument(
        "--eval_before_train",
        type=str2bool,
        default=False,
        help="Evaluate Epoch-0 zero-shot metrics on validation before Step 1 (useful with --init_from_dense).",
    )
    parser.add_argument(
        "--alif_spike_mode",
        type=str,
        choices=["hard", "continuous_soft", "hard_reset", "soft_reset", "state_reset"],
        default="hard",
        help="Decisive SNN falsification mode for Bi-ALIF/Bi-LIF router: hard, continuous_soft, hard_reset, soft_reset, or state_reset.",
    )
    parser.add_argument(
        "--alif_readout_mode",
        type=str,
        choices=["both", "spikes_only"],
        default="both",
        help="Decisive readout ablation for Bi-ALIF/Bi-LIF router: both (spikes + margins) vs spikes_only (margins zeroed).",
    )
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--tiny_dummy_model", action="store_true")
    return parser.parse_args()


def compute_qa_distillation_loss(
    student_out: Dict[str, Any],
    teacher_out: Dict[str, Any],
    attention_mask: torch.Tensor,
    *,
    temperature: float = 2.0,
    hidden_beta: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute FP32 masked span-logit KL + NoAns soft-target KD + cosine hidden-state alignment."""
    t = max(1e-3, float(temperature))
    valid = attention_mask.bool()
    neg_inf = torch.tensor(-1e4, device=attention_mask.device, dtype=torch.float32)

    s_start = student_out["start_logits"].float().masked_fill(~valid, neg_inf)
    t_start = teacher_out["start_logits"].detach().float().masked_fill(~valid, neg_inf)
    s_end = student_out["end_logits"].float().masked_fill(~valid, neg_inf)
    t_end = teacher_out["end_logits"].detach().float().masked_fill(~valid, neg_inf)

    kl_start = F.kl_div(
        F.log_softmax(s_start / t, dim=-1),
        F.softmax(t_start / t, dim=-1),
        reduction="batchmean",
    ) * (t * t)
    kl_end = F.kl_div(
        F.log_softmax(s_end / t, dim=-1),
        F.softmax(t_end / t, dim=-1),
        reduction="batchmean",
    ) * (t * t)
    kl_span = 0.5 * (kl_start + kl_end)

    # Calibrated NoAns exact Bernoulli KL divergence (minimum 0.0 when s_no == t_no)
    s_no = student_out["no_ans_logit"].float()
    t_no = teacher_out["no_ans_logit"].detach().float()
    p_t = torch.sigmoid(t_no / t).clamp(1e-6, 1.0 - 1e-6)
    ce_no = F.binary_cross_entropy_with_logits(s_no / t, p_t)
    ent_t = -(p_t * torch.log(p_t) + (1.0 - p_t) * torch.log(1.0 - p_t)).mean()
    kd_no_ans = (ce_no - ent_t).clamp_min(0.0) * (t * t)
    logit_kd = kl_span + 0.5 * kd_no_ans

    hid_loss = torch.zeros((), device=attention_mask.device, dtype=torch.float32)
    if hidden_beta > 0.0 and "last_hidden_state" in student_out and "last_hidden_state" in teacher_out:
        h_s = student_out["last_hidden_state"].float()
        h_t = teacher_out["last_hidden_state"].detach().float()
        cos = F.cosine_similarity(h_s, h_t, dim=-1, eps=1e-6)
        mask_f = valid.float()
        hid_loss = ((1.0 - cos) * mask_f).sum() / mask_f.sum().clamp_min(1.0)

    return logit_kd, hid_loss


def _hf_auto_upload(local_files: List[Path], repo_id: Optional[str], run_subdir: str) -> None:
    """Safely upload checkpoints/metrics to private HF Hub from Rank 0 without crashing training."""
    if not repo_id:
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        is_private = "public" not in repo_id.lower()
        try:
            api.create_repo(repo_id=repo_id, repo_type="model", private=is_private, exist_ok=True)
        except Exception:
            pass
        for fpath in local_files:
            if fpath.exists():
                api.upload_file(
                    path_or_fileobj=str(fpath),
                    path_in_repo=f"stage3/{run_subdir}/{fpath.name}",
                    repo_id=repo_id,
                    repo_type="model",
                    commit_message=f"Auto-backup {run_subdir}/{fpath.name}",
                )
        logger.info("HF auto-backup uploaded %d files to %s/stage3/%s", len(local_files), repo_id, run_subdir)
    except Exception as exc:
        logger.warning("HF auto-backup failed (training continues safely): %s", exc)


def _hf_auto_restore(output_dir: Path, repo_id: Optional[str], run_subdir: str) -> Optional[Path]:
    """If local latest_checkpoint.pt is missing on a fresh session, try restoring from HF Hub."""
    if not repo_id:
        return None
    token = os.environ.get("HF_TOKEN")
    if not token:
        return None
    try:
        from huggingface_hub import hf_hub_download

        output_dir.mkdir(parents=True, exist_ok=True)
        dl_ckpt = hf_hub_download(
            repo_id=repo_id,
            filename=f"stage3/{run_subdir}/latest_checkpoint.pt",
            repo_type="model",
            token=token,
            local_dir=str(output_dir / "_hf_cache"),
        )
        dest_ckpt = output_dir / "latest_checkpoint.pt"
        import shutil

        shutil.copy2(dl_ckpt, dest_ckpt)
        # Also try restoring metrics_history.json if available
        try:
            dl_hist = hf_hub_download(
                repo_id=repo_id,
                filename=f"stage3/{run_subdir}/metrics_history.json",
                repo_type="model",
                token=token,
                local_dir=str(output_dir / "_hf_cache"),
            )
            shutil.copy2(dl_hist, output_dir / "metrics_history.json")
        except Exception:
            pass
        logger.info("Restored latest_checkpoint.pt from HF Hub (%s/stage3/%s)!", repo_id, run_subdir)
        return dest_ckpt
    except Exception:
        return None


def run_stage3_training(args: argparse.Namespace) -> Dict[str, Any]:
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
        rt_cfg = load_yaml_config(args.router_config).get("router", {}) if Path(args.router_config).exists() else {}

        task = args.task or task_cfg.get("task")
        if not task:
            raise ValueError("Please specify --task {tydiqa_ar, arabicaqa, wojood_ner} or --config.")

        ds_cfg = task_cfg.get("dataset", {})
        tr_cfg = task_cfg.get("training", {})

        router_type = args.router_type or rt_cfg.get("router_type", "bi_alif")
        head_type = args.head_type or rt_cfg.get("head_type", "linear")
        split_layer = args.split_layer if args.split_layer is not None else int(rt_cfg.get("split_layer", 11))
        router_hidden_dim = args.router_hidden_dim or int(
            rt_cfg.get("router_hidden_dim", 32 if args.tiny_dummy_model else 128)
        )
        target_tau = args.target_tau if args.target_tau is not None else float(rt_cfg.get("target_tau", 0.6))
        lambda_rate = args.lambda_rate if args.lambda_rate is not None else float(rt_cfg.get("lambda_rate", 0.5))
        routing_mode = args.routing_mode or rt_cfg.get("routing_mode", "packed")
        upper_local_mask_mode = args.upper_local_mask_mode or rt_cfg.get("upper_local_mask_mode", "distance_based")
        alif_spike_mode = getattr(args, "alif_spike_mode", "hard")
        alif_readout_mode = getattr(args, "alif_readout_mode", "both")
        lambda_rate_warmup = bool(rt_cfg.get("lambda_rate_warmup", True))
        log_interval = int(rt_cfg.get("log_interval", 50))

        model_name = args.model_name_or_path or task_cfg.get("model_name_or_path", "jhu-clsp/mmbert-base")
        attn_impl = args.attn_implementation or hw_cfg.get("attn_implementation", "sdpa")
        freeze_emb = args.freeze_embeddings
        grad_ckpt = args.gradient_checkpointing
        use_fp16 = args.fp16 and device.type == "cuda"
        seed = args.seed if args.seed is not None else int(hw_cfg.get("seed", 42))
        tau_tag = str(target_tau).replace(".", "p")
        output_dir = Path(args.output_dir or f"outputs/stage3_{task}_{router_type}_tau{tau_tag}_{head_type}")

        epochs = 1 if args.dry_run else (args.epochs or int(tr_cfg.get("epochs", 3)))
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
        keep_last_n = int(hw_cfg.get("keep_last_n_checkpoints", 2))

        seed_everything(seed, rank=rank)
        if is_main:
            output_dir.mkdir(parents=True, exist_ok=True)
            logger.info(
                "Starting Stage 3 | task=%s | router=%s | head=%s | split=%d | tau=%.2f | mode=%s | "
                "device=%s | world_size=%d | fp16=%s | dry_run=%s",
                task, router_type, head_type, split_layer, target_tau, routing_mode,
                device, world_size, use_fp16, args.dry_run,
            )

        # 1. Load Tokenizer & Backbone
        if args.tiny_dummy_model:
            tokenizer = SimpleArabicTokenizer(vocab_size=2048)
            backbone: nn.Module = TinyModernBertBackbone(vocab_size=2048, hidden_size=128, num_hidden_layers=4)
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

        routed_encoder = RoutedMmBertEncoder(
            backbone=backbone,
            router_type=router_type,
            split_layer=split_layer,
            router_hidden_dim=router_hidden_dim,
            target_tau=target_tau,
            lambda_rate=lambda_rate,
            surrogate_type=str(rt_cfg.get("surrogate_type", "atan")),
            surrogate_alpha=float(rt_cfg.get("surrogate_alpha", 2.0)),
            chunk_size=int(rt_cfg.get("chunk_size", 256)),
            routing_mode=routing_mode,
            upper_local_mask_mode=upper_local_mask_mode,
            spike_mode=alif_spike_mode,
            readout_mode=alif_readout_mode,
        )

        # 2. Load Datasets & Task Head
        schema: Optional[WojoodLabelSchema] = None
        eval_qa_examples: Optional[List[QAExample]] = None

        if task == "wojood_ner":
            ner_mode = ds_cfg.get("ner_mode", "nested")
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

            train_ds = WojoodDataset(train_ex, tokenizer, schema, max_length=max_length)
            val_ds = WojoodDataset(val_ex, tokenizer, schema, max_length=max_length)
            collate_fn = partial(wojood_collate_fn, pad_token_id=pad_token_id)

            if head_type == "multi_alif":
                head, _ = build_stage2_ner_head(
                    head_type="multi_alif",
                    input_dim=hidden_size,
                    num_labels=schema.num_labels,
                    ner_mode=ner_mode,
                    branch_hidden_dim=32 if args.tiny_dummy_model else 192,
                    fused_dim=64 if args.tiny_dummy_model else 384,
                    dropout=dropout,
                )
            else:
                head = _LinearNERHeadAdapter(hidden_size, schema.num_labels, ner_mode=ner_mode, dropout=dropout)
            model: nn.Module = RoutedMmBertTaskModel(routed_encoder, head, task_type="ner")
            eval_metric_key = tr_cfg.get("eval_metric", "nested_micro_f1")
        else:
            default_max_len = 2048 if task == "tydiqa_ar" else 512
            max_length = args.max_length or int(ds_cfg.get("max_length", default_max_len))
            doc_stride = int(ds_cfg.get("doc_stride", 512 if task == "tydiqa_ar" else 128))
            if args.dry_run:
                max_length = min(max_length, 256 if args.tiny_dummy_model else max_length)
                train_qa = create_synthetic_qa_examples(num_examples=32, long_context=(task == "tydiqa_ar"))
                eval_qa_examples = create_synthetic_qa_examples(num_examples=12, long_context=(task == "tydiqa_ar"))
            elif task == "tydiqa_ar":
                train_qa = load_tydiqa_arabic(split="train", keep_unanswerable=True)
                eval_qa_examples = load_tydiqa_arabic(split="validation", keep_unanswerable=True)
            else:
                train_qa = load_arabicaqa(
                    split="train",
                    data_dir=ds_cfg.get("data_dir", "data/arabicaqa"),
                    file_name=ds_cfg.get("train_file"),
                    hf_fallback=ds_cfg.get("hf_fallback"),
                )
                eval_qa_examples = load_arabicaqa(
                    split="validation",
                    data_dir=ds_cfg.get("data_dir", "data/arabicaqa"),
                    file_name=ds_cfg.get("validation_file"),
                    hf_fallback=ds_cfg.get("hf_fallback"),
                )

            train_ds = ArabicQADataset(train_qa, tokenizer, max_length=max_length, doc_stride=doc_stride, is_training=True)
            del train_qa
            val_ds = (
                ArabicQADataset(eval_qa_examples, tokenizer, max_length=max_length, doc_stride=doc_stride, is_training=False)
                if is_main
                else ArabicQADataset([], tokenizer, max_length=max_length, doc_stride=doc_stride, is_training=False)
            )
            if not is_main:
                eval_qa_examples = []
            collate_fn = partial(qa_collate_fn, pad_token_id=pad_token_id)

            raw_pos_w = tr_cfg.get("no_ans_pos_weight", "auto" if task == "arabicaqa" else 1.0)
            if str(raw_pos_w).lower() == "auto":
                n_no = sum(1 for f in train_ds.features if f["is_impossible"] > 0.5)
                no_ans_pos_weight = float(min(25.0, max(1.0, (len(train_ds.features) - n_no) / max(1, n_no))))
            else:
                no_ans_pos_weight = float(raw_pos_w)

            if head_type == "multi_alif":
                head, _ = build_stage2_qa_head(
                    head_type="multi_alif",
                    input_dim=hidden_size,
                    branch_hidden_dim=32 if args.tiny_dummy_model else 192,
                    fused_dim=64 if args.tiny_dummy_model else 384,
                    dropout=dropout,
                    no_ans_loss_weight=float(tr_cfg.get("no_ans_loss_weight", 1.0)),
                    no_ans_pos_weight=no_ans_pos_weight,
                )
            else:
                head = _LinearQAHeadAdapter(
                    hidden_size, dropout=dropout,
                    no_ans_loss_weight=float(tr_cfg.get("no_ans_loss_weight", 1.0)),
                    no_ans_pos_weight=no_ans_pos_weight,
                )
            model = RoutedMmBertTaskModel(routed_encoder, head, task_type="qa")
            eval_metric_key = tr_cfg.get("eval_metric", "f1")

        if is_main:
            with open(output_dir / "architecture_summary.json", "w", encoding="utf-8") as f:
                json.dump({"backbone": arch_info, "router": routed_encoder.router_info, "head_type": head_type}, f, indent=2)

        # Optional Stage-3 Two-Stage Recovery: Warm-Start from trained Dense Teacher + Frozen Teacher KD
        init_from_dense = getattr(args, "init_from_dense", None)
        distill_alpha = float(getattr(args, "distill_alpha", 0.0) or 0.0)
        distill_temp = float(getattr(args, "distill_temp", 2.0) or 2.0)
        distill_hidden_beta = float(getattr(args, "distill_hidden_beta", 0.0) or 0.0)
        tau_anneal_epochs = float(getattr(args, "tau_anneal_epochs", 0.0) or 0.0)
        use_kd = bool(init_from_dense) and (distill_alpha > 0.0 or distill_hidden_beta > 0.0) and task != "wojood_ner"

        teacher_model: Optional[nn.Module] = None
        if init_from_dense:
            teacher_backbone_copy = copy.deepcopy(backbone) if use_kd else None
            teacher_head_copy = copy.deepcopy(head) if use_kd else None

            warm_info = load_dense_teacher_weights(model, init_from_dense, map_location="cpu")
            if is_main:
                logger.info(
                    "Warm-started Stage 3 (%s) from Dense Teacher '%s' | loaded=%d params | KD=%s (alpha=%.2f, T=%.1f, hid_beta=%.2f, tau_anneal=%.2f ep)",
                    router_type, init_from_dense, warm_info["loaded_params"],
                    use_kd, distill_alpha, distill_temp, distill_hidden_beta, tau_anneal_epochs,
                )

            if use_kd and teacher_backbone_copy is not None and teacher_head_copy is not None:
                if hasattr(teacher_backbone_copy, "gradient_checkpointing_disable"):
                    teacher_backbone_copy.gradient_checkpointing_disable()
                teacher_enc = RoutedMmBertEncoder(teacher_backbone_copy, router_type="none", split_layer=split_layer)
                teacher_model = RoutedMmBertTaskModel(teacher_enc, teacher_head_copy, task_type="qa")
                load_compact_trainable_state(teacher_model, warm_info["payload"], map_location="cpu", strict_trainable=False)
                teacher_model.to(device)
                teacher_model.eval()
                for p in teacher_model.parameters():
                    p.requires_grad_(False)

        freeze_backbone_for_router = bool(getattr(args, "freeze_backbone_for_router", False))
        eval_before_train = bool(getattr(args, "eval_before_train", False))
        if freeze_backbone_for_router:
            trainable_router_params = 0
            frozen_dense_params = 0
            for name, param in model.named_parameters():
                if ".router." in name or ".residual_bypass." in name or name.startswith("router."):
                    param.requires_grad_(True)
                    trainable_router_params += param.numel()
                else:
                    param.requires_grad_(False)
                    frozen_dense_params += param.numel()
            if is_main:
                logger.info(
                    "Plug-and-Play Router Mode: froze %d Dense backbone+head params; training ONLY %d router+bypass params (%.2f%%)",
                    frozen_dense_params,
                    trainable_router_params,
                    100.0 * trainable_router_params / max(1, trainable_router_params + frozen_dense_params),
                )

        model.to(device)
        if is_distributed:
            model = DDP(
                model,
                device_ids=[local_rank] if device.type == "cuda" else None,
                output_device=local_rank if device.type == "cuda" else None,
                find_unused_parameters=True,  # Safe when residual_bypass or unused router branches exist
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

        steps_per_epoch = 10 if args.dry_run else max(1, math.ceil(len(train_loader) / grad_accum))
        total_steps = steps_per_epoch * epochs
        optimizer, scheduler = build_optimizer_and_scheduler(model, lr, head_lr, weight_decay, total_steps, warmup_ratio)
        scaler = create_grad_scaler(device, use_fp16)

        start_epoch, global_step, best_metric = 1, 0, -1.0
        resume_step_in_epoch = 0
        history: List[Dict[str, Any]] = []
        raw_model_ref = model.module if isinstance(model, DDP) else model
        save_steps = 0 if args.dry_run else int(getattr(args, "save_steps", 250) or 0)
        hf_backup_repo = getattr(args, "hf_backup_repo", None)
        run_subdir = output_dir.name

        resume_path = (output_dir / "latest_checkpoint.pt") if args.resume_from == "auto" else (Path(args.resume_from) if args.resume_from else None)
        if args.resume_from == "auto" and (resume_path is None or not resume_path.exists()):
            if is_main and hf_backup_repo:
                _hf_auto_restore(output_dir, hf_backup_repo, run_subdir)
            if is_distributed:
                dist.barrier()
            if (output_dir / "latest_checkpoint.pt").exists():
                resume_path = output_dir / "latest_checkpoint.pt"

        if resume_path and resume_path.exists():
            ckpt = torch.load(resume_path, map_location=device, weights_only=False)
            raw_model_ref.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if ckpt.get("scaler_state_dict") is not None:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            epoch_finished = bool(ckpt.get("epoch_finished", True))
            start_epoch = int(ckpt["epoch"]) + (1 if epoch_finished else 0)
            resume_step_in_epoch = 0 if epoch_finished else int(ckpt.get("step_in_epoch", 0))
            global_step = int(ckpt["global_step"])
            best_metric = float(ckpt.get("best_metric", -1.0))
            if is_main:
                logger.info(
                    "Resumed from %s | epoch=%d | step_in_epoch=%d | global_step=%d",
                    resume_path, start_epoch, resume_step_in_epoch, global_step,
                )

        history_path = output_dir / "metrics_history.json"
        if history_path.exists() and start_epoch > 1:
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)

        final_metrics: Dict[str, Any] = {}
        if eval_before_train and is_main and start_epoch == 1 and task != "wojood_ner":
            z_metrics = evaluate_extractive_qa(
                raw_model_ref, val_loader, examples=eval_qa_examples or [], device=device, use_fp16=use_fp16,
                max_answer_length=int(ds_cfg.get("max_answer_length", 64)),
                no_ans_threshold=float(tr_cfg.get("no_ans_threshold", 0.5)),
                tune_no_ans_threshold=bool(tr_cfg.get("tune_no_ans_threshold", True)),
            )
            logger.info(
                "Epoch 0 (Zero-Shot Warm-Start @ tau=%.2f) | f1=%.4f | tuned_f1=%.4f | has_ans_f1=%.4f | eval_loss=%.4f | ece=%.4f",
                target_tau, z_metrics.get("f1", 0.0), z_metrics.get("tuned_f1", 0.0),
                z_metrics.get("has_ans_f1", 0.0), z_metrics.get("eval_loss", 0.0), z_metrics.get("ece", 0.0),
            )
            with open(output_dir / "metrics_epoch_0_zeroshot.json", "w", encoding="utf-8") as f:
                json.dump({"epoch": 0, "router_type": router_type, "target_tau": target_tau, **z_metrics}, f, indent=2, ensure_ascii=False)

        for epoch in range(start_epoch, epochs + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            model.train()
            if freeze_backbone_for_router:
                # Keep frozen Dense backbone & QA head in deterministic eval() (zero dropout noise!)
                raw_model_ref.backbone.backbone.eval()
                raw_model_ref.head.eval()
            optimizer.zero_grad(set_to_none=True)
            epoch_loss = 0.0
            kd_loss_acc = 0.0
            keep_acc, adj_acc, rloss_acc, rfr_acc = 0.0, 0.0, 0.0, 0.0
            stat_n = 0
            opt_steps = 0
            t0 = time.perf_counter()

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            skip_micro_batches = (resume_step_in_epoch * grad_accum) if (epoch == start_epoch and resume_step_in_epoch > 0) else 0
            opt_steps = resume_step_in_epoch if (epoch == start_epoch and resume_step_in_epoch > 0) else 0
            if skip_micro_batches > 0 and is_main:
                logger.info("Fast-forwarding %d micro-batches to resume at step %d of Epoch %d...", skip_micro_batches, opt_steps, epoch)

            for step_idx, batch in enumerate(train_loader, start=1):
                if step_idx <= skip_micro_batches:
                    continue
                if epoch == 1:
                    prog = min(1.0, float(opt_steps) / float(max(1, steps_per_epoch)))
                    raw_model_ref.set_gamma_scale(0.1 + 0.9 * prog)
                    if lambda_rate_warmup:
                        raw_model_ref.set_rate_loss_scale(0.1 + 0.9 * prog)
                else:
                    raw_model_ref.set_gamma_scale(1.0)
                    raw_model_ref.set_rate_loss_scale(1.0)

                # Optional gradual tau annealing: smoothly tighten 1.0 -> target_tau over tau_anneal_epochs
                step_tau: Optional[float] = None
                if tau_anneal_epochs > 0.0 and router_type != "none":
                    ep_prog = (epoch - 1) + float(opt_steps) / float(max(1, steps_per_epoch))
                    if ep_prog < tau_anneal_epochs:
                        frac = ep_prog / tau_anneal_epochs
                        step_tau = float(1.0 - frac * (1.0 - target_tau))
                    else:
                        step_tau = float(target_tau)

                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)

                if "protected_mask" in batch:
                    protected_mask = batch["protected_mask"].to(device, non_blocking=True)
                else:
                    protected_mask = torch.zeros_like(attention_mask)
                    protected_mask[:, 0] = 1  # Always protect [CLS]

                teacher_out = None
                if teacher_model is not None:
                    with torch.no_grad(), get_amp_autocast(device, use_fp16):
                        teacher_out = teacher_model(input_ids=input_ids, attention_mask=attention_mask)

                with get_amp_autocast(device, use_fp16):
                    if task == "wojood_ner":
                        outputs = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            protected_mask=protected_mask,
                            target_tau=step_tau,
                            labels=batch["labels"].to(device, non_blocking=True),
                            loss_mask=batch["loss_mask"].to(device, non_blocking=True),
                        )
                    else:
                        outputs = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            protected_mask=protected_mask,
                            target_tau=step_tau,
                            start_positions=batch["start_positions"].to(device, non_blocking=True),
                            end_positions=batch["end_positions"].to(device, non_blocking=True),
                            is_impossible=batch["is_impossible"].to(device, non_blocking=True),
                        )

                    if teacher_out is not None:
                        logit_kd, hid_loss = compute_qa_distillation_loss(
                            outputs,
                            teacher_out,
                            attention_mask,
                            temperature=distill_temp,
                            hidden_beta=distill_hidden_beta,
                        )
                        task_loss = outputs.get("task_loss", outputs["loss"])
                        rate_loss = outputs.get("rate_loss", 0.0)
                        total_loss = (
                            (1.0 - distill_alpha) * task_loss
                            + distill_alpha * logit_kd
                            + distill_hidden_beta * hid_loss
                            + rate_loss
                        )
                        outputs["loss"] = total_loss
                        outputs["kd_loss"] = logit_kd.detach()
                        kd_loss_acc += float(logit_kd.item())
                        loss = total_loss / grad_accum
                    else:
                        loss = outputs["loss"] / grad_accum

                scaler.scale(loss).backward()
                epoch_loss += float(outputs["loss"].item())

                if "keep_rate" in outputs:
                    keep_acc += float(outputs["keep_rate"].item())
                    adj_acc += float(outputs["token_adjacency_rate"].item())
                    rloss_acc += float(outputs["rate_loss"].item())
                    rfr_acc += float(outputs["router_firing_rate"].item())
                    stat_n += 1

                if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    global_step += 1
                    opt_steps += 1

                    if is_main and (global_step % log_interval == 0 or args.dry_run):
                        rt_msg = ""
                        if "keep_rate" in outputs:
                            rt_msg = (
                                f" | keep={float(outputs['keep_rate'].item()):.3f}"
                                f" | adj={float(outputs['token_adjacency_rate'].item()):.3f}"
                                f" | r_loss={float(outputs['rate_loss'].item()):.4f}"
                            )
                        if "kd_loss" in outputs:
                            rt_msg += f" | kd={float(outputs['kd_loss'].item()):.4f}"
                        if step_tau is not None:
                            rt_msg += f" | cur_tau={step_tau:.2f}"
                        logger.info(
                            "Epoch %d | Step %d | loss=%.4f | lr=%.2e%s",
                            epoch, global_step, float(outputs["loss"].item()), scheduler.get_last_lr()[0], rt_msg,
                        )

                    # Mid-epoch checkpoint + live HF Hub auto-backup so progress survives sudden disconnects
                    if is_main and save_steps > 0 and (opt_steps % save_steps == 0):
                        mid_state = {
                            "epoch": epoch,
                            "step_in_epoch": opt_steps,
                            "epoch_finished": False,
                            "global_step": global_step,
                            "model_state_dict": raw_model_ref.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "scheduler_state_dict": scheduler.state_dict(),
                            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                            "best_metric": best_metric,
                        }
                        mid_path = output_dir / "latest_checkpoint.pt"
                        torch.save(mid_state, mid_path)
                        logger.info("Saved mid-epoch checkpoint at Epoch %d Step %d -> %s", epoch, opt_steps, mid_path)
                        _hf_auto_upload([mid_path], hf_backup_repo, run_subdir)

                    if args.dry_run and opt_steps >= 10:
                        break

            elapsed_sec = time.perf_counter() - t0
            avg_train_loss = epoch_loss / max(1, step_idx)
            peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0

            router_epoch_stats = (
                {
                    "empirical_keep_rate": round(keep_acc / stat_n, 4),
                    "token_adjacency_rate": round(adj_acc / stat_n, 4),
                    "mean_rate_loss": round(rloss_acc / stat_n, 6),
                    "router_firing_rate": round(rfr_acc / stat_n, 4),
                }
                if stat_n > 0
                else {}
            )

            if is_distributed:
                dist.barrier()

            if is_main:
                if task == "wojood_ner":
                    eval_metrics = evaluate_wojood_ner(
                        raw_model_ref, val_loader, schema=schema, device=device, use_fp16=use_fp16,  # type: ignore[arg-type]
                        pred_threshold=float(tr_cfg.get("pred_threshold", 0.5)),
                    )
                else:
                    eval_metrics = evaluate_extractive_qa(
                        raw_model_ref, val_loader, examples=eval_qa_examples or [], device=device, use_fp16=use_fp16,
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
                    "router_type": router_type,
                    "alif_spike_mode": alif_spike_mode,
                    "alif_readout_mode": alif_readout_mode,
                    "head_type": head_type,
                    "target_tau": target_tau,
                    "init_from_dense": bool(init_from_dense),
                    "distill_alpha": distill_alpha if use_kd else 0.0,
                    "mean_kd_loss": round(kd_loss_acc / max(1, step_idx), 6) if use_kd else 0.0,
                    "global_step": global_step,
                    "train_loss": round(avg_train_loss, 6),
                    "epoch_time_sec": round(elapsed_sec, 2),
                    "peak_vram_mb": round(peak_vram_mb, 2),
                    "best_metric_name": eval_metric_key,
                    "best_metric_value": round(best_metric, 6),
                    **router_epoch_stats,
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
                        output_dir, epoch, global_step, model, optimizer, scheduler, scaler,
                        best_metric, epoch_record, is_best, keep_last_n=keep_last_n,
                    )
                    _hf_auto_upload(
                        [
                            output_dir / "latest_checkpoint.pt",
                            output_dir / "best_checkpoint.pt",
                            output_dir / f"metrics_epoch_{epoch}.json",
                            history_path,
                        ],
                        hf_backup_repo,
                        run_subdir,
                    )
                elif hf_backup_repo:
                    # Zero-disk-footprint mode: save compact FP16 trainable-only weights (~220 MB)
                    # to node-local /tmp, upload to HF Hub, and immediately delete local .pt!
                    upload_compact_checkpoint_to_hf(
                        model,
                        repo_id=hf_backup_repo,
                        stage_prefix="stage3",
                        run_subdir=run_subdir,
                        epoch=epoch,
                        global_step=global_step,
                        best_metric=best_metric,
                        metrics=epoch_record,
                        is_best=is_best,
                        extra_files=[output_dir / f"metrics_epoch_{epoch}.json", history_path],
                    )
                logger.info(
                    "Stage 3 (%s, tau=%.2f) Epoch %d Done (%.1fs, VRAM=%.1f MB) | %s=%.4f | keep=%.3f | adj=%.3f",
                    router_type, target_tau, epoch, elapsed_sec, peak_vram_mb,
                    eval_metric_key, current_score,
                    router_epoch_stats.get("empirical_keep_rate", 1.0),
                    router_epoch_stats.get("token_adjacency_rate", 1.0),
                )

            if is_distributed:
                dist.barrier()

        return final_metrics
    finally:
        cleanup_distributed(is_distributed)


if __name__ == "__main__":
    run_stage3_training(parse_stage3_args())
