"""Zero-Disk Arabic Orthographic Noise & Calibration Robustness Benchmark (Inference-Only).

Loads already-trained compact FP16 checkpoints directly from Hugging Face Hub into
node-local `/tmp` (0 MB on home quota) and evaluates ALL models on identical
controlled Arabic orthographic perturbations p in {0.0, 0.05, 0.10, 0.20}:
- Task A (TyDi QA Arabic Span-Only, L=2048):
    Dense mmBERT (none) vs. Plug-and-Play {bi_alif, bi_lif, bi_gru, topk_mlp} @ tau in {0.6, 0.4}
- Task B (Wojood 1.1 Nested NER, L=512):
    Dense Linear vs. {dual_gru, multi_lif, multi_alif}

Saves clean JSON tables to:
- `results/hpc_robustness_tydiqa.json`
- `results/hpc_robustness_wojood.json`
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.qa_loader import ArabicQADataset, create_synthetic_qa_examples, load_tydiqa_arabic, qa_collate_fn
from src.data.simple_tokenizer import SimpleArabicTokenizer
from src.data.wojood_loader import (
    WojoodDataset,
    create_synthetic_wojood_examples,
    load_wojood_splits,
    wojood_collate_fn,
)
from src.eval.arabic_robustness import perturb_qa_examples, perturb_wojood_examples
from src.models.mmbert_baseline import (
    MmBertForNestedNER,
    TinyModernBertBackbone,
    freeze_embedding_table,
    load_mmbert_backbone,
)
from src.models.heads.control_heads import MmBertStage2Model, build_stage2_ner_head
from src.models.snn.routed_mmbert import RoutedMmBertEncoder, RoutedMmBertTaskModel
from src.train_baseline import evaluate_extractive_qa, evaluate_wojood_ner, load_yaml_config
from src.train_stage3 import _LinearQAHeadAdapter
from src.utils.hf_checkpoint import load_compact_trainable_state, resolve_checkpoint_path

logger = logging.getLogger("hpc_robustness")


def _load_payload(spec: str) -> Dict[str, Any]:
    path = resolve_checkpoint_path(spec)
    return torch.load(str(path), map_location="cpu", weights_only=False)


def _eval_tydiqa_suite(
    args: argparse.Namespace,
    device: torch.device,
    use_fp16: bool,
    noise_levels: Sequence[float],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ds_cfg = load_yaml_config("configs/tydiqa_ar.yaml").get("dataset", {}) if Path("configs/tydiqa_ar.yaml").exists() else {}
    max_length = 128 if args.tiny_dummy_model else int(args.qa_max_length)
    doc_stride = min(512, max_length // 2)

    if args.tiny_dummy_model:
        tokenizer = SimpleArabicTokenizer(vocab_size=2048)
        val_examples = create_synthetic_qa_examples(num_examples=12, long_context=False)
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
        val_examples = load_tydiqa_arabic(
            split="validation",
            dataset_name=ds_cfg.get("name", "google-research-datasets/tydiqa"),
            config_name=ds_cfg.get("config_name", "primary_task"),
            language=ds_cfg.get("language", "arabic"),
            keep_unanswerable=True,
            exclude_yes_no=True,
        )

    pad_token_id = getattr(tokenizer, "pad_token_id", 0) or 0
    collate_fn = partial(qa_collate_fn, pad_token_id=pad_token_id)

    # Pre-build perturbed validation DataLoaders ONCE so every model sees identical noisy inputs
    perturbed_loaders: List[Tuple[float, Any, DataLoader]] = []
    for p in noise_levels:
        p_ex = perturb_qa_examples(val_examples, noise_prob=float(p), seed=args.seed)
        ds = ArabicQADataset(p_ex, tokenizer, max_length=max_length, doc_stride=doc_stride, is_training=False)
        loader = DataLoader(ds, batch_size=args.qa_batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
        perturbed_loaders.append((float(p), p_ex, loader))
        logger.info("Prepared TyDi QA noisy validation loader p=%.2f (%d features)", p, len(ds))

    # Load base backbone ONCE and download Dense Teacher payload ONCE
    if args.tiny_dummy_model:
        base_backbone = TinyModernBertBackbone(vocab_size=2048, hidden_size=128, num_hidden_layers=4)
        freeze_embedding_table(base_backbone)
        dense_payload = None
    else:
        base_backbone, _ = load_mmbert_backbone(
            args.model_name_or_path,
            attn_implementation="sdpa",
            freeze_embeddings=True,
            gradient_checkpointing=False,
        )
        dense_uri = f"hf://{args.hf_repo}/stage3/hpc_tydiqa_none_tau0p6_seed{args.seed}/best_trainable_fp16.pt"
        dense_payload = _load_payload(dense_uri)

    hidden_size = int(base_backbone.config.hidden_size)
    split_layer = 2 if args.tiny_dummy_model else 11
    router_hidden_dim = 32 if args.tiny_dummy_model else 128

    # Model specs: (label, router_type, target_tau, optional_pnp_subpath)
    model_specs: List[Tuple[str, str, float, str | None]] = [
        ("dense_none", "none", 1.0, None),
        ("pnp_bi_alif_tau0p6", "bi_alif", 0.6, f"stage3/hpc_tydiqa_pnp_bi_alif_tau0p6_seed{args.seed}/best_trainable_fp16.pt"),
        ("pnp_bi_lif_tau0p6", "bi_lif", 0.6, f"stage3/hpc_tydiqa_pnp_bi_lif_tau0p6_seed{args.seed}/best_trainable_fp16.pt"),
        ("pnp_bi_gru_tau0p6", "bi_gru", 0.6, f"stage3/hpc_tydiqa_pnp_bi_gru_tau0p6_seed{args.seed}/best_trainable_fp16.pt"),
        ("pnp_topk_mlp_tau0p6", "topk_mlp", 0.6, f"stage3/hpc_tydiqa_pnp_topk_mlp_tau0p6_seed{args.seed}/best_trainable_fp16.pt"),
        ("pnp_bi_alif_tau0p4", "bi_alif", 0.4, f"stage3/hpc_tydiqa_pnp_bi_alif_tau0p4_seed{args.seed}/best_trainable_fp16.pt"),
        ("pnp_bi_lif_tau0p4", "bi_lif", 0.4, f"stage3/hpc_tydiqa_pnp_bi_lif_tau0p4_seed{args.seed}/best_trainable_fp16.pt"),
        ("pnp_bi_gru_tau0p4", "bi_gru", 0.4, f"stage3/hpc_tydiqa_pnp_bi_gru_tau0p4_seed{args.seed}/best_trainable_fp16.pt"),
        ("pnp_topk_mlp_tau0p4", "topk_mlp", 0.4, f"stage3/hpc_tydiqa_pnp_topk_mlp_tau0p4_seed{args.seed}/best_trainable_fp16.pt"),
    ]
    if args.tiny_dummy_model:
        model_specs = model_specs[:3]

    # Load Dense Teacher weights into base_backbone + shared linear head template
    qa_head = _LinearQAHeadAdapter(hidden_size, dropout=0.0)
    if dense_payload is not None:
        dense_wrapper = RoutedMmBertTaskModel(
            RoutedMmBertEncoder(base_backbone, router_type="none", split_layer=split_layer),
            qa_head,
            task_type="qa",
        )
        load_compact_trainable_state(dense_wrapper, dense_payload, map_location="cpu", strict_trainable=False)
        logger.info("Loaded Dense Teacher weights (110.6M params) into shared base backbone & QA head.")

    results_by_model: Dict[str, Any] = {}
    for label, rt, tau, pnp_subpath in model_specs:
        t_m = time.perf_counter()
        enc = RoutedMmBertEncoder(
            base_backbone,
            router_type=rt,
            split_layer=split_layer,
            router_hidden_dim=router_hidden_dim,
            target_tau=tau,
            use_jit=not args.tiny_dummy_model,
        )
        model = RoutedMmBertTaskModel(enc, qa_head, task_type="qa")
        if pnp_subpath is not None and not args.tiny_dummy_model:
            pnp_payload = _load_payload(f"hf://{args.hf_repo}/{pnp_subpath}")
            load_compact_trainable_state(model, pnp_payload, map_location="cpu", strict_trainable=False)

        model.to(device)
        model.eval()

        curve: List[Dict[str, Any]] = []
        clean_f1 = None
        for p, p_ex, loader in perturbed_loaders:
            m = evaluate_extractive_qa(
                model,
                loader,
                examples=p_ex,
                device=device,
                use_fp16=use_fp16,
                max_answer_length=int(ds_cfg.get("max_answer_length", 64)),
                no_ans_threshold=0.5,
                tune_no_ans_threshold=True,
            )
            f1 = float(m.get("f1", 0.0))
            if clean_f1 is None:
                clean_f1 = f1
            curve.append(
                {
                    "noise_prob": p,
                    "f1": round(f1, 6),
                    "tuned_f1": round(float(m.get("tuned_f1", 0.0)), 6),
                    "exact_match": round(float(m.get("exact_match", 0.0)), 6),
                    "has_ans_f1": round(float(m.get("has_ans_f1", 0.0)), 6),
                    "no_ans_f1": round(float(m.get("no_ans_f1", 0.0)), 6),
                    "delta_vs_clean": round(f1 - clean_f1, 6),
                    "rel_retention_pct": round(100.0 * f1 / max(1e-8, clean_f1), 2),
                    "ece": round(float(m.get("ece", 0.0)), 6),
                    "eval_loss": round(float(m.get("eval_loss", 0.0)), 6),
                }
            )
        elapsed = time.perf_counter() - t_m
        results_by_model[label] = {
            "router_type": rt,
            "target_tau": tau,
            "eval_time_sec": round(elapsed, 2),
            "curve": curve,
        }
        logger.info(
            "TyDi QA Robustness [%s] (%.1fs): p=0.00 %.2f%% -> p=0.05 %.2f%% -> p=0.10 %.2f%% -> p=0.20 %.2f%% (drop %.2f%%)",
            label,
            elapsed,
            curve[0]["f1"] * 100,
            curve[1]["f1"] * 100 if len(curve) > 1 else 0.0,
            curve[2]["f1"] * 100 if len(curve) > 2 else 0.0,
            curve[-1]["f1"] * 100,
            curve[-1]["delta_vs_clean"] * 100,
        )
        # Keep base_backbone & qa_head alive; only free router/bypass wrappers
        model.to("cpu")
        del enc, model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del base_backbone, qa_head
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "task": "tydiqa_ar_span_only",
        "seed": args.seed,
        "noise_levels": [float(x) for x in noise_levels],
        "num_val_examples": len(val_examples),
        "total_time_sec": round(time.perf_counter() - t0, 2),
        "models": results_by_model,
    }


def _eval_wojood_suite(
    args: argparse.Namespace,
    device: torch.device,
    use_fp16: bool,
    noise_levels: Sequence[float],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    w_cfg = load_yaml_config("configs/wojood_ner.yaml") if Path("configs/wojood_ner.yaml").exists() else {}
    snn_cfg = load_yaml_config("configs/stage2_alif.yaml").get("snn", {}) if Path("configs/stage2_alif.yaml").exists() else {}
    ds_cfg = w_cfg.get("dataset", {})
    tr_cfg = w_cfg.get("training", {})
    ner_mode = ds_cfg.get("ner_mode", "nested")
    max_length = 64 if args.tiny_dummy_model else int(ds_cfg.get("max_length", 512))

    if args.tiny_dummy_model:
        tokenizer = SimpleArabicTokenizer(vocab_size=2048)
        val_examples, schema = create_synthetic_wojood_examples(num_examples=12, ner_mode=ner_mode)
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
        splits, schema = load_wojood_splits(
            dataset_name=ds_cfg.get("name", "SinaLab/Wojood"),
            ner_mode=ner_mode,
            entity_types=ds_cfg.get("entity_types"),
            data_dir=ds_cfg.get("data_dir"),
        )
        val_examples = splits.get("validation", splits.get("test", []))

    pad_token_id = getattr(tokenizer, "pad_token_id", 0) or 0
    collate_fn = partial(wojood_collate_fn, pad_token_id=pad_token_id)

    perturbed_loaders: List[Tuple[float, DataLoader]] = []
    for p in noise_levels:
        p_ex = perturb_wojood_examples(val_examples, noise_prob=float(p), seed=args.seed)
        ds = WojoodDataset(p_ex, tokenizer, schema, max_length=max_length, label_all_tokens=False)
        loader = DataLoader(ds, batch_size=args.ner_batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
        perturbed_loaders.append((float(p), loader))
        logger.info("Prepared Wojood 1.1 noisy validation loader p=%.2f (%d examples)", p, len(ds))

    if args.tiny_dummy_model:
        base_backbone = TinyModernBertBackbone(vocab_size=2048, hidden_size=128, num_hidden_layers=4)
        freeze_embedding_table(base_backbone)
    else:
        base_backbone, _ = load_mmbert_backbone(
            args.model_name_or_path,
            attn_implementation="sdpa",
            freeze_embeddings=True,
            gradient_checkpointing=False,
        )

    hidden_size = int(base_backbone.config.hidden_size)
    head_specs = [
        ("wojood_linear", "linear", f"stage1/hpc_wojood_linear_seed{args.seed}/best_trainable_fp16.pt"),
        ("wojood_dual_gru", "dual_gru", f"stage2/hpc_wojood_dual_gru_seed{args.seed}/best_trainable_fp16.pt"),
        ("wojood_multi_lif", "multi_lif", f"stage2/hpc_wojood_multi_lif_seed{args.seed}/best_trainable_fp16.pt"),
        ("wojood_multi_alif", "multi_alif", f"stage2/hpc_wojood_multi_alif_seed{args.seed}/best_trainable_fp16.pt"),
    ]
    if args.tiny_dummy_model:
        head_specs = [head_specs[0], head_specs[-1]]

    results_by_model: Dict[str, Any] = {}
    for label, head_type, subpath in head_specs:
        t_m = time.perf_counter()
        if head_type == "linear":
            model: torch.nn.Module = MmBertForNestedNER(
                backbone=base_backbone,
                num_labels=schema.num_labels,
                ner_mode=ner_mode,
                dropout=0.0,
                pos_weight=float(tr_cfg.get("pos_weight", 2.0)),
            )
        else:
            head, _ = build_stage2_ner_head(
                head_type=head_type,
                input_dim=hidden_size,
                num_labels=schema.num_labels,
                ner_mode=ner_mode,
                branch_hidden_dim=32 if args.tiny_dummy_model else int(snn_cfg.get("branch_hidden_dim", 192)),
                fused_dim=64 if args.tiny_dummy_model else int(snn_cfg.get("fused_dim", 384)),
                surrogate_type=str(snn_cfg.get("surrogate_type", "atan")),
                surrogate_alpha=float(snn_cfg.get("surrogate_alpha", 2.0)),
                chunk_size=64 if args.tiny_dummy_model else int(snn_cfg.get("chunk_size", 256)),
                dropout=0.0,
                pos_weight=float(tr_cfg.get("pos_weight", 2.0)),
                focal_gamma=float(snn_cfg.get("focal_gamma", 1.0)),
            )
            model = MmBertStage2Model(backbone=base_backbone, head=head, task_type="ner")

        if not args.tiny_dummy_model:
            payload = _load_payload(f"hf://{args.hf_repo}/{subpath}")
            load_compact_trainable_state(model, payload, map_location="cpu", strict_trainable=False)

        model.to(device)
        model.eval()

        curve: List[Dict[str, Any]] = []
        clean_f1 = None
        for p, loader in perturbed_loaders:
            m = evaluate_wojood_ner(
                model,
                loader,
                schema=schema,
                device=device,
                use_fp16=use_fp16,
                pred_threshold=float(tr_cfg.get("pred_threshold", 0.5)),
            )
            f1 = float(m.get("nested_micro_f1", 0.0))
            if clean_f1 is None:
                clean_f1 = f1
            curve.append(
                {
                    "noise_prob": p,
                    "nested_f1": round(f1, 6),
                    "inner_f1": round(float(m.get("inner_nested_micro_f1", 0.0)), 6),
                    "flat_f1": round(float(m.get("flat_micro_f1", 0.0)), 6),
                    "pber": round(float(m.get("partial_boundary_error_rate", 0.0)), 6),
                    "delta_vs_clean": round(f1 - clean_f1, 6),
                    "rel_retention_pct": round(100.0 * f1 / max(1e-8, clean_f1), 2),
                    "ece": round(float(m.get("ece", 0.0)), 6),
                }
            )
        elapsed = time.perf_counter() - t_m
        results_by_model[label] = {
            "head_type": head_type,
            "eval_time_sec": round(elapsed, 2),
            "curve": curve,
        }
        logger.info(
            "Wojood Robustness [%s] (%.1fs): p=0.00 %.2f%% -> p=0.05 %.2f%% -> p=0.10 %.2f%% -> p=0.20 %.2f%% (drop %.2f%%)",
            label,
            elapsed,
            curve[0]["nested_f1"] * 100,
            curve[1]["nested_f1"] * 100 if len(curve) > 1 else 0.0,
            curve[2]["nested_f1"] * 100 if len(curve) > 2 else 0.0,
            curve[-1]["nested_f1"] * 100,
            curve[-1]["delta_vs_clean"] * 100,
        )
        model.to("cpu")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "task": "wojood_1_1_nested_ner",
        "seed": args.seed,
        "noise_levels": [float(x) for x in noise_levels],
        "num_val_examples": len(val_examples),
        "total_time_sec": round(time.perf_counter() - t0, 2),
        "models": results_by_model,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zero-Disk HF Arabic Orthographic Noise Robustness Evaluator")
    p.add_argument("--hf_repo", type=str, default="mustaphaelkady/mmbert-alif-checkpoints-public")
    p.add_argument("--model_name_or_path", type=str, default="jhu-clsp/mmbert-base")
    p.add_argument("--tasks", nargs="+", choices=["tydiqa", "wojood"], default=["wojood", "tydiqa"])
    p.add_argument("--noise_levels", type=float, nargs="+", default=[0.0, 0.05, 0.10, 0.20])
    p.add_argument("--qa_max_length", type=int, default=2048)
    p.add_argument("--qa_batch_size", type=int, default=8)
    p.add_argument("--ner_batch_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_dir", type=str, default="results")
    p.add_argument("--tiny_dummy_model", action="store_true")
    return p.parse_args()


def main(args: argparse.Namespace | None = None) -> Dict[str, Any]:
    if args is None:
        args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S", force=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.tiny_dummy_model else "cpu")
    use_fp16 = device.type == "cuda"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {}

    if "wojood" in args.tasks:
        w_res = _eval_wojood_suite(args, device, use_fp16, args.noise_levels)
        w_path = out_dir / "hpc_robustness_wojood.json"
        w_path.write_text(json.dumps(w_res, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Saved Wojood robustness results -> %s", w_path)
        summary["wojood"] = w_res

    if "tydiqa" in args.tasks:
        q_res = _eval_tydiqa_suite(args, device, use_fp16, args.noise_levels)
        q_path = out_dir / "hpc_robustness_tydiqa.json"
        q_path.write_text(json.dumps(q_res, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Saved TyDi QA robustness results -> %s", q_path)
        summary["tydiqa"] = q_res

    return summary


if __name__ == "__main__":
    main()
