"""Stage 3 Efficiency & Spatial Dispersion Profiler for Routed mmBERT on Kaggle T4.

Measures across `tau in {0.4, 0.6, 0.8, 1.0}` and `seq_len in {512, 1024, 2048, 4096}`:
1. Analytical upper-layer (layers 12-22) FLOPs reduction (%) accounting for both
   quadratic global attention and linear MLP/projection FLOPs.
2. Real wall-clock inference latency (`ms/doc`) and speedup (`x`) using CUDA events.
3. Peak allocated VRAM (`MB` and `GB`).
4. Empirical keep-rate and Selected-Token Adjacency Rate (spatial dispersion metric).
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.mmbert_baseline import (
    ALLOWED_T4_ATTN_IMPLS,
    TinyModernBertBackbone,
    freeze_embedding_table,
    load_mmbert_backbone,
)
from src.models.snn.routed_mmbert import RoutedMmBertEncoder

logger = logging.getLogger("stage3_efficiency")


def estimate_upper_layer_flops_reduction(
    seq_len: int,
    kept_len: int,
    hidden_size: int = 768,
    intermediate_size: int = 1152,
    num_upper_layers: int = 11,
    global_every_n: int = 3,
    local_window: int = 128,
) -> Dict[str, float]:
    """Estimate upper-layer (layers 12-22) FLOPs for dense `N` vs packed `M` tokens."""

    def _layer_flops(n_tok: int, is_global: bool) -> float:
        # QKV + O projections: 4 * N * D^2; GeGLU MLP: 3 * N * D * I (approx 2x for MACs)
        proj_mlp = 2.0 * n_tok * (4.0 * hidden_size * hidden_size + 3.0 * hidden_size * intermediate_size)
        # Attention score + weighted sum: 4 * N * eff_ctx * D
        eff_ctx = float(n_tok) if is_global else float(min(n_tok, local_window))
        attn = 4.0 * n_tok * eff_ctx * hidden_size
        return proj_mlp + attn

    dense_flops = 0.0
    packed_flops = 0.0
    for offset in range(num_upper_layers):
        layer_idx = num_upper_layers + offset
        is_global = (layer_idx % max(1, global_every_n)) == 0
        dense_flops += _layer_flops(seq_len, is_global)
        packed_flops += _layer_flops(kept_len, is_global)

    reduction_pct = (1.0 - packed_flops / max(dense_flops, 1.0)) * 100.0
    return {
        "dense_upper_gflops": round(dense_flops / 1e9, 4),
        "packed_upper_gflops": round(packed_flops / 1e9, 4),
        "upper_flops_reduction_pct": round(reduction_pct, 2),
    }


def _amp_ctx(device: torch.device, use_fp16: bool):
    enabled = use_fp16 and device.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled)
    return torch.cuda.amp.autocast(dtype=torch.float16, enabled=enabled)


@torch.no_grad()
def profile_routed_encoder(
    routed_encoder: RoutedMmBertEncoder,
    seq_len: int,
    target_tau: float,
    device: torch.device,
    use_fp16: bool,
    batch_size: int = 1,
    question_len: int = 32,
    warmup_iters: int = 3,
    measure_iters: int = 10,
) -> Dict[str, Any]:
    """Benchmark wall-clock latency, peak VRAM, FLOPs reduction, and token adjacency rate."""
    routed_encoder.eval()
    vocab_size = int(getattr(routed_encoder.config, "vocab_size", 2048))
    input_ids = torch.randint(4, min(vocab_size, 32000), (batch_size, seq_len), device=device)
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long, device=device)
    protected_mask = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
    protected_mask[:, : min(question_len, seq_len)] = 1

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    # Warmup
    last_out = None
    for _ in range(warmup_iters):
        with _amp_ctx(device, use_fp16):
            last_out = routed_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                protected_mask=protected_mask,
                target_tau=target_tau,
                routing_mode="packed",
            )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    latencies_ms: List[float] = []
    for _ in range(measure_iters):
        if device.type == "cuda":
            s_evt = torch.cuda.Event(enable_timing=True)
            e_evt = torch.cuda.Event(enable_timing=True)
            s_evt.record()
            with _amp_ctx(device, use_fp16):
                last_out = routed_encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    protected_mask=protected_mask,
                    target_tau=target_tau,
                    routing_mode="packed",
                )
            e_evt.record()
            torch.cuda.synchronize(device)
            latencies_ms.append(s_evt.elapsed_time(e_evt))
        else:
            t0 = time.perf_counter()
            last_out = routed_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                protected_mask=protected_mask,
                target_tau=target_tau,
                routing_mode="packed",
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    import numpy as np

    per_doc_ms = np.asarray(latencies_ms, dtype=np.float64) / float(batch_size)
    ms_per_doc = float(np.mean(per_doc_ms))
    median_ms_per_doc = float(np.median(per_doc_ms))
    p95_ms_per_doc = float(np.percentile(per_doc_ms, 95))
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )

    kept_len = routed_encoder.last_upper_seq_len or seq_len
    cfg = routed_encoder.config
    num_layers = int(getattr(cfg, "num_hidden_layers", 22))
    flops_info = estimate_upper_layer_flops_reduction(
        seq_len=seq_len,
        kept_len=kept_len,
        hidden_size=int(getattr(cfg, "hidden_size", 768)),
        intermediate_size=int(getattr(cfg, "intermediate_size", 1152)),
        num_upper_layers=max(1, num_layers - routed_encoder.split_layer),
        global_every_n=int(getattr(cfg, "global_attn_every_n_layers", 3) or 3),
        local_window=int(getattr(cfg, "local_attention", 128) or 128),
    )

    router_out = last_out.router_outputs if last_out is not None else None
    emp_keep = float(router_out["empirical_keep_rate"].item()) if router_out is not None else 1.0
    ctx_keep = float(router_out["context_keep_rate"].item()) if (router_out is not None and "context_keep_rate" in router_out) else emp_keep
    prot_rate = float(router_out["protected_token_rate"].item()) if (router_out is not None and "protected_token_rate" in router_out) else 0.0
    adj_rate = float(router_out["adjacency_rate"].item()) if router_out is not None else 1.0

    return {
        "router_type": routed_encoder.router_type,
        "seq_len": seq_len,
        "target_tau": target_tau,
        "upper_seq_len": kept_len,
        "empirical_keep_rate": round(emp_keep, 4),
        "context_keep_rate": round(ctx_keep, 4),
        "protected_token_rate": round(prot_rate, 4),
        "token_adjacency_rate": round(adj_rate, 4),
        "ms_per_doc": round(ms_per_doc, 3),
        "median_ms_per_doc": round(median_ms_per_doc, 3),
        "p95_ms_per_doc": round(p95_ms_per_doc, 3),
        "peak_vram_mb": round(peak_vram_mb, 2),
        **flops_info,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile Stage 3 Routed mmBERT vs True Dense mmBERT.")
    parser.add_argument("--model_name_or_path", type=str, default="jhu-clsp/mmbert-base")
    parser.add_argument("--attn_implementation", type=str, choices=list(ALLOWED_T4_ATTN_IMPLS), default="sdpa")
    parser.add_argument("--router_type", type=str, choices=["none", "bi_alif", "bi_lif", "topk_mlp", "bi_gru"], default="bi_alif")
    parser.add_argument("--split_layer", type=int, default=11)
    parser.add_argument("--seq_lengths", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    parser.add_argument("--taus", type=float, nargs="+", default=[0.4, 0.6, 0.8, 1.0])
    parser.add_argument("--warmup_iters", type=int, default=3)
    parser.add_argument("--measure_iters", type=int, default=10)
    parser.add_argument("--output_json", type=str, default="outputs/stage3_efficiency_profile.json")
    parser.add_argument("--tiny_dummy_model", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"

    if args.tiny_dummy_model:
        backbone = TinyModernBertBackbone(vocab_size=2048, hidden_size=128, num_hidden_layers=4)
        freeze_embedding_table(backbone)
        split_layer = 2
        router_dim = 32
    else:
        backbone, _ = load_mmbert_backbone(
            model_name_or_path=args.model_name_or_path,
            attn_implementation=args.attn_implementation,
            freeze_embeddings=True,
            gradient_checkpointing=False,
        )
        split_layer = args.split_layer
        router_dim = 128

    # True unrouted Dense mmBERT reference (zero router, zero residual bypass) on the exact same device
    dense_ref = RoutedMmBertEncoder(
        backbone=backbone,
        router_type="none",
        split_layer=split_layer,
        router_hidden_dim=router_dim,
        target_tau=1.0,
    ).to(device)

    routed = RoutedMmBertEncoder(
        backbone=backbone,
        router_type=args.router_type,
        split_layer=split_layer,
        router_hidden_dim=router_dim,
        target_tau=0.6,
    ).to(device)

    all_results: List[Dict[str, Any]] = []
    for seq_len in args.seq_lengths:
        dense_res = profile_routed_encoder(
            routed_encoder=dense_ref,
            seq_len=seq_len,
            target_tau=1.0,
            device=device,
            use_fp16=use_fp16,
            warmup_iters=args.warmup_iters,
            measure_iters=args.measure_iters,
        )
        true_dense_ms = dense_res["median_ms_per_doc"]
        dense_res["true_dense_median_ms"] = true_dense_ms
        dense_res["speedup_vs_dense"] = 1.0
        all_results.append(dense_res)
        logger.info("L=%d | TRUE DENSE -> %s", seq_len, dense_res)

        if args.router_type == "none":
            continue

        for tau in sorted(args.taus, reverse=True):
            res = profile_routed_encoder(
                routed_encoder=routed,
                seq_len=seq_len,
                target_tau=tau,
                device=device,
                use_fp16=use_fp16,
                warmup_iters=args.warmup_iters,
                measure_iters=args.measure_iters,
            )
            res["true_dense_median_ms"] = true_dense_ms
            res["speedup_vs_dense"] = round(true_dense_ms / max(res["median_ms_per_doc"], 1e-6), 3)
            all_results.append(res)
            logger.info("L=%d | tau=%.1f -> %s", seq_len, tau, res)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    logger.info("Saved Stage 3 efficiency profile to %s", out_path)


if __name__ == "__main__":
    main()
