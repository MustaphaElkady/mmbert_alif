"""Decisive Frozen-Encoder Wojood 1.1 SNN Falsification Pilot (Pages 10-13 of Review).

Implements the exact pre-registered falsification & control protocol:
1. Shared Frozen `mmBERT` Backbone in `.eval()` mode:
   - Encodes a deterministic training subset (default 2,048 sentences) + FULL validation
     (clean `p=0.0` + 3 independent orthographic noise seeds `301, 302, 303` at `p=0.20`)
     EXACTLY ONCE, storing trimmed FP16 hidden states, masks, labels, gold spans, and
     SHA256 integrity fingerprints.
2. Exact Paired Initialization, Unified Loss (`Focal BCE`, gamma=1.0, pos_weight=2.0),
   Identical Batch Order & Optimizer (`AdamW`, lr=1e-3, bs=16, 5 epochs, eval final epoch):
   - Core ALIF arms (exact parameter parity):
       `hard_carry`, `soft_carry`, `hard_reset`, `soft_reset`, `spikes_only`
   - Adaptation isolation arms (`gamma=0` frozen):
       `lif_hard_carry`, `lif_soft_carry`
   - Parameter-matched conventional controls (same Focal BCE loss):
       `linear_focal`, `mlp_matched`, `dual_gru_matched`, `dual_lstm_matched`, `self_attn_matched`
3. Statistical Inference & Uncertainty Separation:
   - Paired Micro-F1 Bootstrap (10,000 resamples) over unique paired sentences (`N` sentences,
     NEVER inflating `N` by seed replicates), with pre-registered practical margin
     `delta = 0.005` (0.50 percentage points).
   - Explicitly separates data-sampling uncertainty (bootstrap 95% CI) from training-seed
     variance (`42, 102, 202`) and noise-seed variance (`301, 302, 303`).
   - Saves all outputs into an isolated directory (`results/pilot_wojood_falsification_v1/`)
     with full provenance (`git_commit`, seeds, configs, parameter table, paired counts).
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import logging
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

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
from src.eval.stat_tests import (
    paired_micro_f1_bootstrap,
    paired_micro_f1_interaction_bootstrap,
    summarize_seeds,
)
from src.metrics.arabic_metrics import (
    compute_ece,
    compute_ner_metrics,
    filter_inner_nested_spans,
)
from src.models.heads.control_heads import build_pilot_ner_head
from src.models.mmbert_baseline import (
    TinyModernBertBackbone,
    freeze_embedding_table,
    load_mmbert_backbone,
)
from src.train_baseline import load_yaml_config, seed_everything, str2bool

logger = logging.getLogger("wojood_falsification_pilot")

CORE_ALIF_ARMS = ("hard_carry", "soft_carry", "hard_reset", "soft_reset", "spikes_only")
STATIC_LIF_ARMS = ("lif_hard_carry", "lif_soft_carry")
CONVENTIONAL_CONTROLS = (
    "linear_focal",
    "mlp_matched",
    "dual_gru_matched",
    "dual_lstm_matched",
    "self_attn_matched",
)
ALL_PILOT_ARMS = CORE_ALIF_ARMS + STATIC_LIF_ARMS + CONVENTIONAL_CONTROLS


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PROJECT_ROOT),
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def compute_realized_perturbation_stats(
    clean_examples: Sequence[WojoodExample],
    noisy_examples: Sequence[WojoodExample],
    tokenizer: Any,
) -> Dict[str, float]:
    """Measure realized character, word, subword, and entity-token perturbation rates (Page 8)."""
    total_words = 0
    changed_words = 0
    total_chars = 0
    changed_chars = 0
    total_entity_words = 0
    changed_entity_words = 0
    clean_subwords = 0
    noisy_subwords = 0

    for c_ex, n_ex in zip(clean_examples, noisy_examples):
        ent_positions = set()
        for s_idx, e_idx, _ in c_ex.gold_spans:
            for p in range(s_idx, e_idx):
                ent_positions.add(p)

        for idx, (cw, nw) in enumerate(zip(c_ex.tokens, n_ex.tokens)):
            total_words += 1
            if cw != nw:
                changed_words += 1
            max_len = max(len(cw), len(nw))
            total_chars += max_len
            changed_chars += sum(1 for a, b in zip(cw, nw) if a != b) + abs(len(cw) - len(nw))
            if idx in ent_positions:
                total_entity_words += 1
                if cw != nw:
                    changed_entity_words += 1

        # Count subword tokens using the same word-split interface as WojoodDataset
        if hasattr(tokenizer, "tokenize"):
            for cw, nw in zip(c_ex.tokens, n_ex.tokens):
                clean_subwords += max(1, len(tokenizer.tokenize(cw)))
                noisy_subwords += max(1, len(tokenizer.tokenize(nw)))

    return {
        "n_sentences": len(clean_examples),
        "word_change_rate": round(changed_words / max(1, total_words), 5),
        "char_change_rate": round(changed_chars / max(1, total_chars), 5),
        "entity_word_change_rate": round(changed_entity_words / max(1, total_entity_words), 5),
        "clean_subwords_per_word": round(clean_subwords / max(1, total_words), 4),
        "noisy_subwords_per_word": round(noisy_subwords / max(1, total_words), 4),
        "subword_expansion_ratio": round(noisy_subwords / max(1, clean_subwords), 5),
    }


def _count_same_type_nested_entities(examples: Sequence[WojoodExample]) -> Dict[str, int]:
    """Audit how many gold nested pairs share the exact same entity type (Page 8)."""
    total_spans = 0
    nested_spans = 0
    same_type_nested = 0
    for ex in examples:
        spans = ex.gold_spans
        total_spans += len(spans)
        for i, (s1, e1, t1) in enumerate(spans):
            has_outer = False
            has_same_type_outer = False
            for j, (s2, e2, t2) in enumerate(spans):
                if i == j:
                    continue
                if s2 <= s1 and e1 <= e2 and (s2 < s1 or e1 < e2):
                    has_outer = True
                    if t1 == t2:
                        has_same_type_outer = True
            if has_outer:
                nested_spans += 1
            if has_same_type_outer:
                same_type_nested += 1
    return {
        "total_gold_spans": total_spans,
        "total_inner_nested_spans": nested_spans,
        "same_type_nested_spans": same_type_nested,
    }


@torch.no_grad()
def encode_split_with_frozen_backbone(
    backbone: nn.Module,
    examples: Sequence[WojoodExample],
    tokenizer: Any,
    schema: WojoodLabelSchema,
    max_length: int,
    encode_batch_size: int,
    device: torch.device,
    use_fp16: bool,
    split_tag: str,
    label_all_tokens: bool = False,
) -> Dict[str, Any]:
    """Run frozen `mmBERT` in `.eval()` ONCE and store trimmed FP16 hidden states + exact targets."""
    t0 = time.perf_counter()
    backbone.eval()
    ds = WojoodDataset(
        examples,
        tokenizer,
        schema,
        max_length=max_length,
        label_all_tokens=label_all_tokens,
    )
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    collate = lambda b: wojood_collate_fn(b, pad_token_id=pad_id)
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=encode_batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )

    items: List[Dict[str, Any]] = []
    total_bytes = 0
    total_tokens = 0
    hasher = hashlib.sha256()

    idx_global = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
            out = backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state.detach().to(dtype=torch.float16, device="cpu")
        lengths = batch["attention_mask"].long().sum(dim=1).tolist()

        for b, seq_l in enumerate(lengths):
            seq_l = int(seq_l)
            h_trim = hidden[b, :seq_l].contiguous()  # [L_i, D] FP16
            lm_trim = batch["loss_mask"][b, :seq_l].to(torch.bool).contiguous()
            lbl_trim = batch["labels"][b, :seq_l].to(torch.uint8 if schema.mode == "nested" else torch.int16).contiguous()
            wids_trim = batch["word_ids"][b][:seq_l]
            gold_spans = [tuple(sp) for sp in batch["gold_spans"][b]]
            sent_id = f"{split_tag}_{idx_global:05d}"

            total_bytes += h_trim.numel() * h_trim.element_size()
            total_bytes += lm_trim.numel() * lm_trim.element_size()
            total_bytes += lbl_trim.numel() * lbl_trim.element_size()
            total_tokens += seq_l

            # Hash summary bytes for deterministic integrity check
            if idx_global < 64:
                hasher.update(h_trim[: min(4, seq_l)].numpy().tobytes())
                hasher.update(lbl_trim.numpy().tobytes())

            items.append(
                {
                    "sentence_id": sent_id,
                    "orig_index": idx_global,
                    "hidden": h_trim,
                    "loss_mask": lm_trim,
                    "labels": lbl_trim,
                    "word_ids": wids_trim,
                    "num_words": int(batch["num_words"][b]),
                    "gold_spans": gold_spans,
                }
            )
            idx_global += 1

    elapsed = time.perf_counter() - t0
    return {
        "split_tag": split_tag,
        "items": items,
        "n_sentences": len(items),
        "mean_seq_len": round(total_tokens / max(1, len(items)), 2),
        "cache_mb": round(total_bytes / (1024**2), 3),
        "encode_sec": round(elapsed, 3),
        "sha256_prefix": hasher.hexdigest()[:16],
    }


def verify_cache_integrity(
    train_cache: Dict[str, Any],
    val_clean_cache: Dict[str, Any],
    val_noisy_caches: Dict[int, Dict[str, Any]],
    expected_hidden_dim: int,
    expected_num_labels: int,
) -> Dict[str, Any]:
    """Verify frozen feature cache integrity, alignment, finiteness, and non-triviality (Condition 5)."""
    all_caches = [("train", train_cache), ("val_clean", val_clean_cache)] + [
        (f"val_noise_{ns}", c) for ns, c in val_noisy_caches.items()
    ]
    report: Dict[str, Any] = {"ok": True, "splits": {}}
    clean_n = len(val_clean_cache["items"])
    clean_golds = [it["gold_spans"] for it in val_clean_cache["items"]]

    for name, cache in all_caches:
        items = cache["items"]
        assert len(items) > 0, f"Empty cache for split '{name}'"
        for it in items:
            h = it["hidden"]
            assert h.ndim == 2 and h.size(1) == expected_hidden_dim, f"Bad hidden shape in {name}: {h.shape}"
            assert torch.isfinite(h).all(), f"Non-finite hidden states found in {name}"
            assert float(h.float().norm().item()) > 0.0, f"Zero hidden norm in {name}"
            assert it["loss_mask"].size(0) == h.size(0), f"loss_mask length mismatch in {name}"
            assert it["labels"].size(0) == h.size(0), f"labels length mismatch in {name}"
            if it["labels"].ndim == 2:
                assert it["labels"].size(1) == expected_num_labels
            assert len(it["word_ids"]) == h.size(0), f"word_ids length mismatch in {name}"

        if name.startswith("val_noise_"):
            assert len(items) == clean_n, f"Sentence count mismatch in {name}: {len(items)} != {clean_n}"
            for i, it in enumerate(items):
                assert it["orig_index"] == i, f"Index misalignment in {name} at {i}"
                assert it["gold_spans"] == clean_golds[i], f"Gold span mismatch between clean and {name} at {i}"

        report["splits"][name] = {
            "n_sentences": cache["n_sentences"],
            "mean_seq_len": cache["mean_seq_len"],
            "cache_mb": cache["cache_mb"],
            "encode_sec": cache["encode_sec"],
            "sha256_prefix": cache["sha256_prefix"],
        }

    report["total_cache_mb"] = round(sum(c["cache_mb"] for _, c in all_caches), 3)
    return report


def _collate_cached_batch(
    batch_items: Sequence[Dict[str, Any]],
    num_labels: int,
    ner_mode: str,
    device: torch.device,
) -> Dict[str, Any]:
    bsz = len(batch_items)
    max_len = max(it["hidden"].size(0) for it in batch_items)
    hidden_dim = batch_items[0]["hidden"].size(1)

    hidden = torch.zeros((bsz, max_len, hidden_dim), dtype=torch.float32)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    loss_mask = torch.zeros((bsz, max_len), dtype=torch.float32)
    if ner_mode == "nested":
        labels = torch.zeros((bsz, max_len, num_labels), dtype=torch.float32)
    else:
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)

    word_ids_list: List[List[Optional[int]]] = []
    num_words_list: List[int] = []
    gold_spans_list: List[List[Tuple[int, int, str]]] = []
    sent_ids: List[str] = []

    for b, it in enumerate(batch_items):
        L = it["hidden"].size(0)
        hidden[b, :L] = it["hidden"].float()
        attn_mask[b, :L] = 1
        loss_mask[b, :L] = it["loss_mask"].float()
        if ner_mode == "nested":
            labels[b, :L] = it["labels"].float()
        else:
            labels[b, :L] = it["labels"].long()
        word_ids_list.append(it["word_ids"])
        num_words_list.append(int(it["num_words"]))
        gold_spans_list.append(it["gold_spans"])
        sent_ids.append(it["sentence_id"])

    return {
        "hidden_states": hidden.to(device, non_blocking=True),
        "attention_mask": attn_mask.to(device, non_blocking=True),
        "loss_mask": loss_mask.to(device, non_blocking=True),
        "labels": labels.to(device, non_blocking=True),
        "word_ids": word_ids_list,
        "num_words": num_words_list,
        "gold_spans": gold_spans_list,
        "sentence_ids": sent_ids,
    }


@torch.no_grad()
def evaluate_cached_ner_head(
    head: nn.Module,
    cache: Dict[str, Any],
    schema: WojoodLabelSchema,
    device: torch.device,
    eval_batch_size: int = 32,
    pred_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Evaluate a head on cached frozen representations and return BOTH corpus metrics & per-sentence (TP, FP, FN)."""
    head.eval()
    items = cache["items"]
    all_gold_spans: List[List[Tuple[int, int, str]]] = []
    all_pred_spans: List[List[Tuple[int, int, str]]] = []
    all_probs_conf: List[float] = []
    all_correct_flags: List[int] = []
    brier_sum = 0.0
    brier_n = 0

    sent_ids: List[str] = []
    sent_tp: List[int] = []
    sent_fp: List[int] = []
    sent_fn: List[int] = []
    inner_tp: List[int] = []
    inner_fp: List[int] = []
    inner_fn: List[int] = []

    total_loss = 0.0
    n_batches = 0

    for start in range(0, len(items), eval_batch_size):
        chunk = items[start : start + eval_batch_size]
        batch = _collate_cached_batch(chunk, schema.num_labels, schema.mode, device)
        out = head(
            hidden_states=batch["hidden_states"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            loss_mask=batch["loss_mask"],
        )
        if out.get("loss") is not None:
            total_loss += float(out["loss"].item())
            n_batches += 1

        logits = out["logits"].float().cpu()
        labels_cpu = batch["labels"].cpu()
        lmask_cpu = batch["loss_mask"].cpu()

        for b in range(logits.size(0)):
            wids = batch["word_ids"][b]
            n_words = batch["num_words"][b]
            gold = [tuple(sp) for sp in batch["gold_spans"][b]]
            valid_mask = lmask_cpu[b] > 0.5

            if schema.mode == "nested":
                probs = torch.sigmoid(logits[b])  # [L, C]
                pred = [
                    tuple(sp)
                    for sp in decode_multilabel_bio_to_spans(
                        probs[: len(wids)], wids, n_words, schema.id2label, threshold=pred_threshold
                    )
                ]

                if valid_mask.any():
                    v_probs = probs[valid_mask]
                    v_gold = labels_cpu[b, valid_mask]
                    brier_sum += float(((v_probs - v_gold) ** 2).sum().item())
                    brier_n += int(v_probs.numel())
                    v_pred_bin = (v_probs >= pred_threshold).float()
                    v_conf = torch.where(v_pred_bin > 0.5, v_probs, 1.0 - v_probs)
                    v_corr = (v_pred_bin == v_gold).int()
                    all_probs_conf.extend(v_conf.flatten().tolist())
                    all_correct_flags.extend(v_corr.flatten().tolist())
            else:
                raise NotImplementedError("Pilot evaluator is designed for Wojood nested multi-label mode.")

            all_gold_spans.append(gold)
            all_pred_spans.append(pred)

            g_set = set(gold)
            p_set = set(pred)
            sent_ids.append(batch["sentence_ids"][b])
            sent_tp.append(len(p_set & g_set))
            sent_fp.append(len(p_set - g_set))
            sent_fn.append(len(g_set - p_set))

            g_inner = set(filter_inner_nested_spans(gold))
            p_inner = set(filter_inner_nested_spans(pred))
            inner_tp.append(len(p_inner & g_inner))
            inner_fp.append(len(p_inner - g_inner))
            inner_fn.append(len(g_inner - p_inner))

    ner_metrics = compute_ner_metrics(all_gold_spans, all_pred_spans)
    ece_dict = compute_ece(all_probs_conf, all_correct_flags, n_bins=15) if all_probs_conf else {"ece": 0.0}
    ece = float(ece_dict["ece"])
    brier = brier_sum / max(1, brier_n)

    metrics = {
        "eval_loss": round(total_loss / max(1, n_batches), 6),
        **ner_metrics,
        "ece": round(float(ece), 6),
        "brier_score": round(float(brier), 6),
    }
    paired_counts = {
        "sentence_ids": sent_ids,
        "tp": sent_tp,
        "fp": sent_fp,
        "fn": sent_fn,
        "inner_tp": inner_tp,
        "inner_fp": inner_fp,
        "inner_fn": inner_fn,
    }
    return {"metrics": metrics, "paired_counts": paired_counts}


def _train_single_arm_seed(
    arm_name: str,
    train_seed: int,
    train_cache: Dict[str, Any],
    val_clean_cache: Dict[str, Any],
    val_noisy_caches: Dict[int, Dict[str, Any]],
    schema: WojoodLabelSchema,
    input_dim: int,
    branch_hidden_dim: int,
    fused_dim: int,
    epochs: int,
    batch_size: int,
    eval_batch_size: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    pos_weight: float,
    focal_gamma: float,
    pred_threshold: float,
    epoch_batch_orders: List[List[List[int]]],
    paired_alif_init_state: Optional[Dict[str, torch.Tensor]],
    device: torch.device,
    use_jit: bool = True,
) -> Dict[str, Any]:
    """Train one arm for one seed with exact shared batch ordering & paired ALIF initialization."""
    t0 = time.perf_counter()
    seed_everything(train_seed, rank=0)

    head, head_info = build_pilot_ner_head(
        arm_name=arm_name,
        input_dim=input_dim,
        num_labels=schema.num_labels,
        ner_mode=schema.mode,
        branch_hidden_dim=branch_hidden_dim,
        fused_dim=fused_dim,
        dropout=dropout,
        pos_weight=pos_weight,
        focal_gamma=focal_gamma,
        use_jit=use_jit,
    )

    # Load exact paired initial weights for all ALIF/LIF arms so hard_carry vs soft_carry vs reset
    # start from 100% identical initial parameters (Page 11).
    if paired_alif_init_state is not None and arm_name in (CORE_ALIF_ARMS + STATIC_LIF_ARMS):
        state_to_load = copy.deepcopy(paired_alif_init_state)
        if arm_name in STATIC_LIF_ARMS:
            # Keep gamma strictly zero for static LIF
            for k in list(state_to_load.keys()):
                if k.endswith(".gamma"):
                    state_to_load[k] = torch.zeros_like(state_to_load[k])
        head.load_state_dict(state_to_load, strict=True)

    head.to(device)
    trainable_params = [p for p in head.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    train_items = train_cache["items"]
    epoch_train_losses: List[float] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for ep in range(1, epochs + 1):
        head.train()
        batches_idx = epoch_batch_orders[ep - 1]
        n_steps = max(1, len(batches_idx))
        ep_loss_sum = 0.0
        for step_i, idxs in enumerate(batches_idx):
            if hasattr(head, "set_gamma_scale"):
                if ep == 1:
                    prog = min(1.0, float(step_i) / float(n_steps))
                    head.set_gamma_scale(0.1 + 0.9 * prog)
                else:
                    head.set_gamma_scale(1.0)

            batch_items = [train_items[k] for k in idxs]
            batch = _collate_cached_batch(batch_items, schema.num_labels, schema.mode, device)
            optimizer.zero_grad(set_to_none=True)
            out = head(
                hidden_states=batch["hidden_states"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                loss_mask=batch["loss_mask"],
            )
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            ep_loss_sum += float(loss.item())

        epoch_train_losses.append(round(ep_loss_sum / n_steps, 6))

    train_sec = time.perf_counter() - t0
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
    )

    # Evaluate FINAL epoch (Page 11: "قيّم الدورة الأخيرة" — zero cherry-picking across epochs!)
    t_eval = time.perf_counter()
    clean_eval = evaluate_cached_ner_head(
        head, val_clean_cache, schema, device, eval_batch_size=eval_batch_size, pred_threshold=pred_threshold
    )
    noisy_evals: Dict[str, Any] = {}
    for nseed, ncache in sorted(val_noisy_caches.items()):
        noisy_evals[str(nseed)] = evaluate_cached_ner_head(
            head, ncache, schema, device, eval_batch_size=eval_batch_size, pred_threshold=pred_threshold
        )
    eval_sec = time.perf_counter() - t_eval

    return {
        "arm_name": arm_name,
        "train_seed": train_seed,
        "head_info": head_info,
        "train_sec": round(train_sec, 3),
        "eval_sec": round(eval_sec, 3),
        "peak_vram_mb": peak_vram_mb,
        "epoch_train_losses": epoch_train_losses,
        "clean": clean_eval,
        "noisy": noisy_evals,
    }


def _aggregate_paired_comparison(
    arm_a: str,
    arm_b: str,
    runs_by_arm: Dict[str, List[Dict[str, Any]]],
    noise_seeds: Sequence[int],
    n_resamples: int,
    practical_margin: float,
    bootstrap_seed: int = 42,
) -> Dict[str, Any]:
    """Compute Paired Micro-F1 Bootstrap + explicit separation of data-sampling vs train-seed vs noise-seed variance."""
    a_runs = {r["train_seed"]: r for r in runs_by_arm[arm_a]}
    b_runs = {r["train_seed"]: r for r in runs_by_arm[arm_b]}
    common_seeds = sorted(set(a_runs.keys()) & set(b_runs.keys()))
    if not common_seeds:
        raise ValueError(f"No common train seeds between '{arm_a}' and '{arm_b}'.")

    n_units = len(a_runs[common_seeds[0]]["clean"]["paired_counts"]["tp"])

    # 1. Per-train-seed deltas (explicitly quantifies training-seed variance!)
    per_seed_clean_delta: Dict[str, float] = {}
    per_seed_noisy_delta: Dict[str, float] = {}
    per_seed_interaction_D: Dict[str, float] = {}
    per_seed_inner_noisy_delta: Dict[str, float] = {}

    # 2. Per-noise-seed deltas (explicitly quantifies noise-realization variance!)
    per_noise_delta_lists: Dict[int, List[float]] = {ns: [] for ns in noise_seeds}

    # Accumulate sentence-level averaged counts across seeds (keeps N == unique sentences, NEVER inflated!)
    avg_a_clean = [np.zeros(n_units, dtype=np.float64) for _ in range(3)]
    avg_b_clean = [np.zeros(n_units, dtype=np.float64) for _ in range(3)]
    avg_a_noisy = [np.zeros(n_units, dtype=np.float64) for _ in range(3)]
    avg_b_noisy = [np.zeros(n_units, dtype=np.float64) for _ in range(3)]
    avg_a_inner_noisy = [np.zeros(n_units, dtype=np.float64) for _ in range(3)]
    avg_b_inner_noisy = [np.zeros(n_units, dtype=np.float64) for _ in range(3)]

    n_s = float(len(common_seeds))
    n_ns = float(max(1, len(noise_seeds)))

    for s in common_seeds:
        ac = a_runs[s]["clean"]
        bc = b_runs[s]["clean"]
        d_clean = float(ac["metrics"]["nested_micro_f1"]) - float(bc["metrics"]["nested_micro_f1"])
        per_seed_clean_delta[str(s)] = round(d_clean, 6)

        for k, key in enumerate(("tp", "fp", "fn")):
            avg_a_clean[k] += np.asarray(ac["paired_counts"][key], dtype=np.float64) / n_s
            avg_b_clean[k] += np.asarray(bc["paired_counts"][key], dtype=np.float64) / n_s

        ns_deltas_this_seed: List[float] = []
        ns_inner_this_seed: List[float] = []
        for ns in noise_seeds:
            an = a_runs[s]["noisy"][str(ns)]
            bn = b_runs[s]["noisy"][str(ns)]
            dn = float(an["metrics"]["nested_micro_f1"]) - float(bn["metrics"]["nested_micro_f1"])
            di = float(an["metrics"]["inner_nested_micro_f1"]) - float(bn["metrics"]["inner_nested_micro_f1"])
            ns_deltas_this_seed.append(dn)
            ns_inner_this_seed.append(di)
            per_noise_delta_lists[ns].append(dn)

            for k, key in enumerate(("tp", "fp", "fn")):
                avg_a_noisy[k] += np.asarray(an["paired_counts"][key], dtype=np.float64) / (n_s * n_ns)
                avg_b_noisy[k] += np.asarray(bn["paired_counts"][key], dtype=np.float64) / (n_s * n_ns)
            for k, key in enumerate(("inner_tp", "inner_fp", "inner_fn")):
                avg_a_inner_noisy[k] += np.asarray(an["paired_counts"][key], dtype=np.float64) / (n_s * n_ns)
                avg_b_inner_noisy[k] += np.asarray(bn["paired_counts"][key], dtype=np.float64) / (n_s * n_ns)

        mean_dn = float(np.mean(ns_deltas_this_seed))
        per_seed_noisy_delta[str(s)] = round(mean_dn, 6)
        per_seed_interaction_D[str(s)] = round(mean_dn - d_clean, 6)
        per_seed_inner_noisy_delta[str(s)] = round(float(np.mean(ns_inner_this_seed)), 6)

    # Paired Micro-F1 Bootstrap over exact N unique sentences (data-sampling uncertainty, conditioned on seeds)
    boot_clean = paired_micro_f1_bootstrap(
        avg_a_clean[0], avg_a_clean[1], avg_a_clean[2],
        avg_b_clean[0], avg_b_clean[1], avg_b_clean[2],
        n_resamples=n_resamples, practical_margin=practical_margin, seed=bootstrap_seed,
    )
    boot_noisy = paired_micro_f1_bootstrap(
        avg_a_noisy[0], avg_a_noisy[1], avg_a_noisy[2],
        avg_b_noisy[0], avg_b_noisy[1], avg_b_noisy[2],
        n_resamples=n_resamples, practical_margin=practical_margin, seed=bootstrap_seed + 1,
    )
    boot_inner_noisy = paired_micro_f1_bootstrap(
        avg_a_inner_noisy[0], avg_a_inner_noisy[1], avg_a_inner_noisy[2],
        avg_b_inner_noisy[0], avg_b_inner_noisy[1], avg_b_inner_noisy[2],
        n_resamples=n_resamples, practical_margin=practical_margin, seed=bootstrap_seed + 2,
    )
    boot_interaction = paired_micro_f1_interaction_bootstrap(
        tuple(avg_a_noisy), tuple(avg_b_noisy),
        tuple(avg_a_clean), tuple(avg_b_clean),
        n_resamples=n_resamples, practical_margin=practical_margin, seed=bootstrap_seed + 3,
    )

    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "train_seeds": common_seeds,
        "noise_seeds": list(noise_seeds),
        "data_sampling_uncertainty_bootstrap": {
            "clean_delta_p0": boot_clean,
            "noisy_delta_p20": boot_noisy,
            "inner_noisy_delta_p20": boot_inner_noisy,
            "interaction_D_p20_minus_p0": boot_interaction,
        },
        "training_seed_variance": {
            "per_seed_clean_delta": per_seed_clean_delta,
            "clean_delta_summary": summarize_seeds(list(per_seed_clean_delta.values())),
            "per_seed_noisy_delta": per_seed_noisy_delta,
            "noisy_delta_summary": summarize_seeds(list(per_seed_noisy_delta.values())),
            "per_seed_interaction_D": per_seed_interaction_D,
            "interaction_D_summary": summarize_seeds(list(per_seed_interaction_D.values())),
            "per_seed_inner_noisy_delta": per_seed_inner_noisy_delta,
            "inner_noisy_delta_summary": summarize_seeds(list(per_seed_inner_noisy_delta.values())),
        },
        "noise_seed_variance": {
            str(ns): summarize_seeds(vals) for ns, vals in per_noise_delta_lists.items()
        },
        "primary_verdict_p20": boot_noisy["verdict"],
    }


def parse_pilot_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decisive Frozen-Encoder Wojood 1.1 SNN Falsification Pilot (Conditions 2-12)"
    )
    parser.add_argument("--config", type=str, default="configs/wojood_ner.yaml")
    parser.add_argument("--model_name_or_path", type=str, default="jhu-clsp/mmbert-base")
    parser.add_argument("--attn_implementation", type=str, default="sdpa")
    parser.add_argument("--fp16", type=str2bool, default=True)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--encode_batch_size", type=int, default=32)
    parser.add_argument("--train_size", type=int, default=2048, help="Number of training sentences (0 for full split).")
    parser.add_argument("--train_subset_seed", type=int, default=42)
    parser.add_argument("--val_limit", type=int, default=0, help="Optional validation limit for local mini-tests (0 = full val).")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--pos_weight", type=float, default=2.0)
    parser.add_argument("--focal_gamma", type=float, default=1.0)
    parser.add_argument("--pred_threshold", type=float, default=0.5)
    parser.add_argument("--branch_hidden_dim", type=int, default=192)
    parser.add_argument("--fused_dim", type=int, default=384)
    parser.add_argument("--noise_prob", type=float, default=0.20)
    parser.add_argument("--train_seeds", type=int, nargs="+", default=[42, 102, 202])
    parser.add_argument("--noise_seeds", type=int, nargs="+", default=[301, 302, 303])
    parser.add_argument("--arms", type=str, nargs="+", default=list(ALL_PILOT_ARMS))
    parser.add_argument("--bootstrap_resamples", type=int, default=10000)
    parser.add_argument("--practical_margin", type=float, default=0.005, help="Pre-registered delta = 0.005 (0.50 F1 pts).")
    parser.add_argument("--output_dir", type=str, default="results/pilot_wojood_falsification_v1")
    parser.add_argument("--hf_backup_repo", type=str, default=None)
    parser.add_argument("--tiny_dummy_model", action="store_true")
    parser.add_argument("--use_jit", type=str2bool, default=True)
    return parser.parse_args()


def run_wojood_falsification_pilot(args: argparse.Namespace) -> Dict[str, Any]:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    t_total = time.perf_counter()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(args.fp16) and device.type == "cuda"

    task_cfg = load_yaml_config(args.config) if args.config and Path(args.config).exists() else {}
    ds_cfg = task_cfg.get("dataset", {})

    # 1. Load Frozen Base Encoder ONCE in strict .eval() mode
    if args.tiny_dummy_model:
        tokenizer = SimpleArabicTokenizer(vocab_size=2048)
        backbone: nn.Module = TinyModernBertBackbone(vocab_size=2048, hidden_size=128, num_hidden_layers=2)
        freeze_embedding_table(backbone)
        branch_h = min(args.branch_hidden_dim, 32)
        fused_d = min(args.fused_dim, 64)
        max_length = min(args.max_length, 64)
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
        backbone, _ = load_mmbert_backbone(
            model_name_or_path=args.model_name_or_path,
            attn_implementation=args.attn_implementation,
            freeze_embeddings=True,
            gradient_checkpointing=False,
        )
        branch_h = int(args.branch_hidden_dim)
        fused_d = int(args.fused_dim)
        max_length = int(args.max_length)

    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    backbone.to(device)
    hidden_dim = int(backbone.config.hidden_size)

    # 2. Load Wojood 1.1 splits (NEVER silently fall back from validation to test/train!)
    if args.tiny_dummy_model:
        train_all, schema = create_synthetic_wojood_examples(num_examples=max(32, args.train_size), ner_mode="nested")
        val_all, _ = create_synthetic_wojood_examples(num_examples=max(16, args.val_limit or 24), ner_mode="nested")
    else:
        splits, schema = load_wojood_splits(
            dataset_name=ds_cfg.get("name", "SinaLab/Wojood"),
            ner_mode="nested",
            entity_types=ds_cfg.get("entity_types"),
            data_dir=ds_cfg.get("data_dir"),
        )
        if "validation" not in splits or not splits["validation"]:
            raise RuntimeError("Validation split missing! Refusing silent fallback to test or train.")
        train_all = splits["train"]
        val_all = splits["validation"]

    # Deterministic train subset selection (Page 11: 2,048 sentences)
    if args.train_size > 0 and args.train_size < len(train_all):
        rng_sub = random.Random(args.train_subset_seed)
        chosen_idx = sorted(rng_sub.sample(range(len(train_all)), args.train_size))
        train_ex = [train_all[i] for i in chosen_idx]
    else:
        train_ex = list(train_all)

    val_ex = list(val_all[: args.val_limit]) if args.val_limit > 0 else list(val_all)

    # Check exact string overlap between train and validation
    train_texts = {" ".join(ex.tokens) for ex in train_ex}
    val_texts = [" ".join(ex.tokens) for ex in val_ex]
    exact_overlap_count = sum(1 for t in val_texts if t in train_texts)

    # Audit same-type nested entities in validation (Page 8)
    nested_audit = _count_same_type_nested_entities(val_ex)

    # 3. Encode shared frozen representations ONCE for train + val_clean + 3 noisy val sets
    label_all_tokens = bool(ds_cfg.get("label_all_tokens", False))
    logger.info(
        "Encoding shared frozen mmBERT representations (%s, D=%d, C=%d): train=%d, val=%d x (clean + %d noise seeds)...",
        "tiny_dummy" if args.tiny_dummy_model else args.model_name_or_path,
        hidden_dim,
        schema.num_labels,
        len(train_ex),
        len(val_ex),
        len(args.noise_seeds),
    )
    train_cache = encode_split_with_frozen_backbone(
        backbone, train_ex, tokenizer, schema, max_length, args.encode_batch_size,
        device, use_fp16, split_tag="train", label_all_tokens=label_all_tokens,
    )
    val_clean_cache = encode_split_with_frozen_backbone(
        backbone, val_ex, tokenizer, schema, max_length, args.encode_batch_size,
        device, use_fp16, split_tag="val", label_all_tokens=label_all_tokens,
    )

    val_noisy_caches: Dict[int, Dict[str, Any]] = {}
    realized_noise_stats: Dict[str, Any] = {}
    for nseed in args.noise_seeds:
        noisy_ex = perturb_wojood_examples(val_ex, noise_prob=float(args.noise_prob), seed=int(nseed))
        realized_noise_stats[str(nseed)] = compute_realized_perturbation_stats(val_ex, noisy_ex, tokenizer)
        val_noisy_caches[int(nseed)] = encode_split_with_frozen_backbone(
            backbone, noisy_ex, tokenizer, schema, max_length, args.encode_batch_size,
            device, use_fp16, split_tag="val", label_all_tokens=label_all_tokens,
        )

    # Free backbone GPU memory immediately — all subsequent training uses cached representations!
    backbone.to("cpu")
    del backbone
    if device.type == "cuda":
        torch.cuda.empty_cache()

    cache_integrity = verify_cache_integrity(
        train_cache, val_clean_cache, val_noisy_caches, hidden_dim, schema.num_labels
    )
    logger.info(
        "Cache integrity PASSED | total_cache=%.2f MB | train_overlap_with_val=%d | same_type_nested=%d/%d",
        cache_integrity["total_cache_mb"],
        exact_overlap_count,
        nested_audit["same_type_nested_spans"],
        nested_audit["total_inner_nested_spans"],
    )

    # 4. Build exact parameter table for ALL requested arms (Condition 6)
    param_table: List[Dict[str, Any]] = []
    ref_head, ref_info = build_pilot_ner_head(
        "hard_carry", hidden_dim, schema.num_labels,
        branch_hidden_dim=branch_h, fused_dim=fused_d, use_jit=False,
    )
    ref_total = ref_info["trainable_params"]
    del ref_head
    for arm in args.arms:
        h_tmp, h_info = build_pilot_ner_head(
            arm, hidden_dim, schema.num_labels,
            branch_hidden_dim=branch_h, fused_dim=fused_d, use_jit=False,
        )
        rel_diff_pct = round(100.0 * (h_info["trainable_params"] - ref_total) / max(1, ref_total), 3)
        param_table.append({**h_info, "rel_diff_vs_hard_carry_pct": rel_diff_pct})
        del h_tmp

    with open(out_dir / "model_param_table.json", "w", encoding="utf-8") as f:
        json.dump(param_table, f, indent=2)

    # 5. Train ALL arms across all train seeds with IDENTICAL batch orders & paired ALIF initial weights
    runs_by_arm: Dict[str, List[Dict[str, Any]]] = {arm: [] for arm in args.arms}
    n_train = len(train_cache["items"])

    for tseed in args.train_seeds:
        # Canonical epoch-by-epoch batch order shared across EVERY arm for this seed
        rng_ord = random.Random(int(tseed))
        epoch_batch_orders: List[List[List[int]]] = []
        for _ in range(args.epochs):
            perm = list(range(n_train))
            rng_ord.shuffle(perm)
            batches = [perm[i : i + args.batch_size] for i in range(0, n_train, args.batch_size)]
            epoch_batch_orders.append(batches)

        # Canonical initial weights shared across all ALIF/LIF arms for this seed
        seed_everything(int(tseed), rank=0)
        paired_base_head, _ = build_pilot_ner_head(
            "hard_carry", hidden_dim, schema.num_labels,
            branch_hidden_dim=branch_h, fused_dim=fused_d,
            dropout=args.dropout, pos_weight=args.pos_weight, focal_gamma=args.focal_gamma, use_jit=False,
        )
        paired_init_state = {k: v.detach().cpu().clone() for k, v in paired_base_head.state_dict().items()}
        del paired_base_head

        for arm in args.arms:
            res = _train_single_arm_seed(
                arm_name=arm,
                train_seed=int(tseed),
                train_cache=train_cache,
                val_clean_cache=val_clean_cache,
                val_noisy_caches=val_noisy_caches,
                schema=schema,
                input_dim=hidden_dim,
                branch_hidden_dim=branch_h,
                fused_dim=fused_d,
                epochs=args.epochs,
                batch_size=args.batch_size,
                eval_batch_size=args.eval_batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                dropout=args.dropout,
                pos_weight=args.pos_weight,
                focal_gamma=args.focal_gamma,
                pred_threshold=args.pred_threshold,
                epoch_batch_orders=epoch_batch_orders,
                paired_alif_init_state=paired_init_state,
                device=device,
                use_jit=args.use_jit,
            )
            runs_by_arm[arm].append(res)
            clean_f1 = res["clean"]["metrics"]["nested_micro_f1"]
            noisy_f1_mean = float(np.mean([res["noisy"][str(ns)]["metrics"]["nested_micro_f1"] for ns in args.noise_seeds]))
            inner_f1_mean = float(np.mean([res["noisy"][str(ns)]["metrics"]["inner_nested_micro_f1"] for ns in args.noise_seeds]))
            logger.info(
                "[seed=%d] %-18s | clean=%.2f%% | p=0.20=%.2f%% | inner@0.20=%.2f%% | drop=%+.2f%% | train=%.1fs eval=%.1fs",
                tseed, arm, clean_f1 * 100.0, noisy_f1_mean * 100.0, inner_f1_mean * 100.0,
                (noisy_f1_mean - clean_f1) * 100.0, res["train_sec"], res["eval_sec"],
            )

    # 6. Aggregate per-arm summary & run Pre-Registered Paired Micro-F1 Bootstrap comparisons
    arm_summaries: Dict[str, Any] = {}
    for arm, runs in runs_by_arm.items():
        clean_f1s = [r["clean"]["metrics"]["nested_micro_f1"] for r in runs]
        noisy_f1s = [
            float(np.mean([r["noisy"][str(ns)]["metrics"]["nested_micro_f1"] for ns in args.noise_seeds]))
            for r in runs
        ]
        inner_f1s = [
            float(np.mean([r["noisy"][str(ns)]["metrics"]["inner_nested_micro_f1"] for ns in args.noise_seeds]))
            for r in runs
        ]
        pbers_noisy = [
            float(np.mean([r["noisy"][str(ns)]["metrics"]["partial_boundary_error_rate"] for ns in args.noise_seeds]))
            for r in runs
        ]
        eces_noisy = [
            float(np.mean([r["noisy"][str(ns)]["metrics"]["ece"] for ns in args.noise_seeds]))
            for r in runs
        ]
        briers_noisy = [
            float(np.mean([r["noisy"][str(ns)]["metrics"]["brier_score"] for ns in args.noise_seeds]))
            for r in runs
        ]
        arm_summaries[arm] = {
            "head_info": runs[0]["head_info"],
            "clean_nested_f1": summarize_seeds(clean_f1s),
            "noisy_p20_nested_f1": summarize_seeds(noisy_f1s),
            "noisy_p20_inner_f1": summarize_seeds(inner_f1s),
            "drop_0_to_20": summarize_seeds([nf - cf for nf, cf in zip(noisy_f1s, clean_f1s)]),
            "noisy_p20_pber": summarize_seeds(pbers_noisy),
            "noisy_p20_ece": summarize_seeds(eces_noisy),
            "noisy_p20_brier": summarize_seeds(briers_noisy),
            "mean_train_sec_per_seed": round(float(np.mean([r["train_sec"] for r in runs])), 3),
            "mean_eval_sec_per_seed": round(float(np.mean([r["eval_sec"] for r in runs])), 3),
            "peak_vram_mb": max(r["peak_vram_mb"] for r in runs),
        }

    # Pre-registered paired comparisons (Condition 8 & 9)
    comparison_pairs = [
        ("hard_carry", "soft_carry"),          # PRIMARY: Discrete spikes vs Continuous-Soft with identical memory
        ("hard_carry", "hard_reset"),          # Temporal memory effect (binary)
        ("soft_carry", "soft_reset"),          # Temporal memory effect (continuous)
        ("hard_reset", "soft_reset"),          # Memoryless binarization effect
        ("hard_carry", "spikes_only"),         # Continuous readout ablation
        ("hard_carry", "lif_hard_carry"),      # Adaptation effect (binary)
        ("soft_carry", "lif_soft_carry"),      # Adaptation effect (continuous)
        ("hard_carry", "linear_focal"),        # vs Focal-matched Linear
        ("hard_carry", "mlp_matched"),         # vs Matched MLP
        ("hard_carry", "dual_gru_matched"),    # vs Matched Dual-GRU
        ("hard_carry", "dual_lstm_matched"),   # vs Matched Dual-LSTM
        ("hard_carry", "self_attn_matched"),   # vs Matched Self-Attention
        ("soft_carry", "dual_gru_matched"),    # Continuous ALIF vs Dual-GRU
    ]
    paired_comparisons: Dict[str, Any] = {}
    for a, b in comparison_pairs:
        if a in runs_by_arm and b in runs_by_arm:
            paired_comparisons[f"{a}_vs_{b}"] = _aggregate_paired_comparison(
                a, b, runs_by_arm, args.noise_seeds,
                n_resamples=args.bootstrap_resamples,
                practical_margin=args.practical_margin,
            )

    total_sec = round(time.perf_counter() - t_total, 2)
    manifest = {
        "git_commit": _get_git_commit(),
        "model_name_or_path": "tiny_dummy" if args.tiny_dummy_model else args.model_name_or_path,
        "device": str(device),
        "torch_version": torch.__version__,
        "train_size": len(train_ex),
        "val_size": len(val_ex),
        "train_val_exact_overlap": exact_overlap_count,
        "same_type_nested_audit": nested_audit,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "loss": f"FocalBCE(pos_weight={args.pos_weight}, focal_gamma={args.focal_gamma})",
        "pred_threshold": args.pred_threshold,
        "train_seeds": list(args.train_seeds),
        "noise_prob": args.noise_prob,
        "noise_seeds": list(args.noise_seeds),
        "practical_margin_delta": args.practical_margin,
        "bootstrap_resamples": args.bootstrap_resamples,
        "cache_integrity": cache_integrity,
        "realized_noise_stats": realized_noise_stats,
        "total_elapsed_sec": total_sec,
    }
    summary = {
        "manifest": manifest,
        "param_table": param_table,
        "arm_summaries": arm_summaries,
        "paired_comparisons": paired_comparisons,
        "primary_decision": paired_comparisons.get("hard_carry_vs_soft_carry", {}).get("primary_verdict_p20", "N/A"),
    }

    with open(out_dir / "pilot_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    with open(out_dir / "pilot_results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Save compact gzipped paired per-sentence counts for full independent auditability
    compact_counts = {
        arm: [
            {
                "train_seed": r["train_seed"],
                "clean": r["clean"]["paired_counts"],
                "noisy": {ns: r["noisy"][ns]["paired_counts"] for ns in r["noisy"]},
            }
            for r in runs
        ]
        for arm, runs in runs_by_arm.items()
    }
    counts_path = out_dir / "paired_sentence_counts.json.gz"
    with gzip.open(counts_path, "wt", encoding="utf-8") as gz:
        json.dump(compact_counts, gz)

    # Optional zero-disk HF backup of JSON results
    if args.hf_backup_repo and os.environ.get("HF_TOKEN"):
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=os.environ["HF_TOKEN"])
            for fp in (
                out_dir / "pilot_manifest.json",
                out_dir / "model_param_table.json",
                out_dir / "pilot_results_summary.json",
                counts_path,
            ):
                api.upload_file(
                    path_or_fileobj=str(fp),
                    path_in_repo=f"pilot/{out_dir.name}/{fp.name}",
                    repo_id=args.hf_backup_repo,
                    repo_type="model",
                    commit_message=f"Upload Wojood pilot artifact {fp.name}",
                )
            logger.info("Uploaded pilot artifacts to HF Hub: %s/pilot/%s", args.hf_backup_repo, out_dir.name)
        except Exception as exc:
            logger.warning("HF backup upload failed (local files saved safely): %s", exc)

    logger.info(
        "Pilot Complete in %.1fs | Primary Verdict (hard_carry vs soft_carry @ p=0.20, delta=0.005): %s",
        total_sec,
        summary["primary_decision"],
    )
    return summary


if __name__ == "__main__":
    run_wojood_falsification_pilot(parse_pilot_args())
