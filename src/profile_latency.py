"""Benchmark dense `jhu-clsp/mmbert-base` peak VRAM and forward latency on NVIDIA T4.

Profiles sequence lengths `[512, 1024, 2048, 4096]` using FP16 AMP + PyTorch SDPA (or eager),
measuring:
- Forward latency (`ms/doc`) via CUDA events (or perf_counter on CPU)
- Throughput (`docs/sec` and `tokens/sec`)
- Peak allocated and reserved VRAM (`MB` and `GB`)
- Optional forward+backward training VRAM check with frozen embeddings & gradient checkpointing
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.mmbert_baseline import (
    ALLOWED_T4_ATTN_IMPLS,
    TinyModernBertBackbone,
    enable_gradient_checkpointing_safe,
    freeze_embedding_table,
    inspect_mmbert_architecture,
    load_mmbert_backbone,
)

logger = logging.getLogger("stage1_profile")


def _amp_context(device: torch.device, use_fp16: bool):
    enabled = use_fp16 and device.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled)
    return torch.cuda.amp.autocast(dtype=torch.float16, enabled=enabled)


def benchmark_sequence_length(
    backbone: torch.nn.Module,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    use_fp16: bool,
    warmup_iters: int = 3,
    measure_iters: int = 10,
    include_backward: bool = False,
) -> Dict[str, Any]:
    """Measure forward latency (ms/doc) and peak VRAM for one sequence length."""
    vocab_size = int(getattr(backbone.config, "vocab_size", 2048))
    input_ids = torch.randint(4, min(vocab_size, 32000), (batch_size, seq_len), device=device)
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long, device=device)

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    backbone.eval()
    try:
        # Warmup
        with torch.no_grad():
            for _ in range(warmup_iters):
                with _amp_context(device, use_fp16):
                    _ = backbone(input_ids=input_ids, attention_mask=attention_mask)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        # Timed inference passes
        latencies_ms: List[float] = []
        with torch.no_grad():
            for _ in range(measure_iters):
                if device.type == "cuda":
                    start_evt = torch.cuda.Event(enable_timing=True)
                    end_evt = torch.cuda.Event(enable_timing=True)
                    start_evt.record()
                    with _amp_context(device, use_fp16):
                        _ = backbone(input_ids=input_ids, attention_mask=attention_mask)
                    end_evt.record()
                    torch.cuda.synchronize(device)
                    latencies_ms.append(start_evt.elapsed_time(end_evt))
                else:
                    t0 = time.perf_counter()
                    _ = backbone(input_ids=input_ids, attention_mask=attention_mask)
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        mean_batch_ms = sum(latencies_ms) / len(latencies_ms)
        ms_per_doc = mean_batch_ms / batch_size
        docs_per_sec = 1000.0 / max(ms_per_doc, 1e-6)
        tokens_per_sec = docs_per_sec * seq_len

        peak_alloc_mb = (
            torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
        )
        peak_res_mb = (
            torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0
        )

        # Optional forward + backward peak VRAM measurement
        train_peak_alloc_mb = None
        if include_backward:
            backbone.train()
            backbone.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            with _amp_context(device, use_fp16):
                out = backbone(input_ids=input_ids, attention_mask=attention_mask)
                loss = out.last_hidden_state.float().mean()
            loss.backward()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                train_peak_alloc_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
            backbone.zero_grad(set_to_none=True)
            backbone.eval()

        return {
            "seq_len": seq_len,
            "batch_size": batch_size,
            "status": "ok",
            "ms_per_doc": round(ms_per_doc, 3),
            "docs_per_sec": round(docs_per_sec, 2),
            "tokens_per_sec": round(tokens_per_sec, 1),
            "peak_vram_allocated_mb": round(peak_alloc_mb, 2),
            "peak_vram_allocated_gb": round(peak_alloc_mb / 1024.0, 3),
            "peak_vram_reserved_mb": round(peak_res_mb, 2),
            "train_peak_vram_mb": train_peak_alloc_mb,
        }
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return {
                "seq_len": seq_len,
                "batch_size": batch_size,
                "status": "OOM",
                "error": str(exc),
            }
        raise


def format_markdown_table(results: List[Dict[str, Any]]) -> str:
    header = "| Seq Len | Batch | Status | Latency (ms/doc) | Docs/sec | Peak VRAM (MB) | Peak VRAM (GB) |"
    sep = "|---:|---:|:---:|---:|---:|---:|---:|"
    rows = [header, sep]
    for r in results:
        if r["status"] != "ok":
            rows.append(f"| {r['seq_len']} | {r['batch_size']} | **OOM** | - | - | - | - |")
        else:
            rows.append(
                f"| {r['seq_len']} | {r['batch_size']} | ok | "
                f"{r['ms_per_doc']:.2f} | {r['docs_per_sec']:.2f} | "
                f"{r['peak_vram_allocated_mb']:.1f} | {r['peak_vram_allocated_gb']:.3f} |"
            )
    return "\n".join(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile dense mmBERT latency & peak VRAM on T4.")
    parser.add_argument("--model_name_or_path", type=str, default="jhu-clsp/mmbert-base")
    parser.add_argument("--attn_implementation", type=str, choices=list(ALLOWED_T4_ATTN_IMPLS), default="sdpa")
    parser.add_argument("--seq_lengths", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--warmup_iters", type=int, default=3)
    parser.add_argument("--measure_iters", type=int, default=10)
    parser.add_argument("--include_backward", action="store_true")
    parser.add_argument("--output_json", type=str, default="outputs/stage1_latency_profile.json")
    parser.add_argument("--tiny_dummy_model", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    logger.info("Profiling on %s (fp16=%s, attn=%s)", gpu_name, use_fp16, args.attn_implementation)

    if args.tiny_dummy_model:
        backbone = TinyModernBertBackbone(vocab_size=2048, hidden_size=128, num_hidden_layers=2)
        freeze_embedding_table(backbone)
        enable_gradient_checkpointing_safe(backbone, embeddings_frozen=True)
        arch_info = inspect_mmbert_architecture(backbone)
    else:
        backbone, arch_info = load_mmbert_backbone(
            model_name_or_path=args.model_name_or_path,
            attn_implementation=args.attn_implementation,
            freeze_embeddings=True,
            gradient_checkpointing=args.include_backward,
        )

    backbone.to(device)

    results = []
    for seq_len in args.seq_lengths:
        res = benchmark_sequence_length(
            backbone=backbone,
            seq_len=seq_len,
            batch_size=args.batch_size,
            device=device,
            use_fp16=use_fp16,
            warmup_iters=args.warmup_iters,
            measure_iters=args.measure_iters,
            include_backward=args.include_backward,
        )
        results.append(res)
        logger.info("Seq=%d -> %s", seq_len, res)

    table_md = format_markdown_table(results)
    print("\n" + table_md + "\n")

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "device": gpu_name,
        "fp16": use_fp16,
        "attn_implementation": args.attn_implementation,
        "architecture": arch_info,
        "benchmarks": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info("Saved latency profile to %s", out_path)


if __name__ == "__main__":
    main()
