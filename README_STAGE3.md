# Stage 3 — Mid-Network Bidirectional ALIF Token Router with Residual Bypass

Reduces quadratic Global Attention FLOPs in upper `mmbert-base` layers (`12–22`) by 40–60% on long Arabic documents (`2048–4096` tokens) while preserving full `[B, N, D]` sequence alignment for NER and QA span prediction.

---

## Architecture & Guardrail Compliance
- [bialif_router.py](src/models/snn/bialif_router.py): Mid-network `BiALIFTokenRouter` (and static `Bi-LIF` ablation with `gamma = 0`), fixed-budget STE batch packing (`M = ceil(tau * N)`), `protected_mask` guaranteeing 100% retention of `[CLS]`, `[SEP]`, and QA question tokens, spike-rate budget loss, `ResidualBypassModule`, and `compute_token_adjacency_rate`.
- [continuous_router.py](src/models/snn/continuous_router.py): Parameter-matched `TopKMLPRouter` (±2% parity via `assert_router_param_parity`).
- [routed_mmbert.py](src/models/snn/routed_mmbert.py): `RoutedMmBertEncoder` passing exact original **`position_ids[:, idx]`** into `rotary_emb` and upper layers `12–22`, recomputing 4D sliding-window masks from exact distances `|pos_i - pos_j| <= window // 2`, and scatter-merging back with `ResidualBypassModule`.
- [efficiency_profiler.py](src/metrics/efficiency_profiler.py): Benchmarks upper-layer FLOPs reduction, real T4 `ms/doc` speedup, peak VRAM, keep-rate, and token adjacency across `tau ∈ {0.4, 0.6, 0.8, 1.0}`.
- [train_stage3.py](src/train_stage3.py): Unified DDP + FP16 trainer supporting `--router_type {none, bi_alif, bi_lif, topk_mlp}` and `--head_type {linear, multi_alif}`.

---

## Exact CLI Commands for Kaggle GPU T4 x2

```bash
# 1. Run all Stage 1-3 unit tests
pytest -v

# 2. Profile real T4 wall-clock speedup & FLOPs reduction across tau in {0.4, 0.6, 0.8, 1.0}
python src/metrics/efficiency_profiler.py \
  --model_name_or_path jhu-clsp/mmbert-base --router_type bi_alif \
  --seq_lengths 512 1024 2048 4096 --taus 0.4 0.6 0.8 1.0 \
  --output_json outputs/stage3_t4_efficiency_bialif.json

# 3. Train Bi-ALIF Token Router on TyDi QA Arabic (L=2048, tau=0.6)
torchrun --nproc_per_node=2 src/train_stage3.py \
  --task tydiqa_ar --router_type bi_alif --target_tau 0.6 \
  --config configs/tydiqa_ar.yaml --hardware_config configs/kaggle_t4x2.yaml \
  --max_length 2048 --epochs 3 --freeze_embeddings True --gradient_checkpointing True --resume_from auto

# 4. Matched Top-k MLP Router Control (same split_layer=11, tau=0.6)
torchrun --nproc_per_node=2 src/train_stage3.py \
  --task tydiqa_ar --router_type topk_mlp --target_tau 0.6 \
  --config configs/tydiqa_ar.yaml --hardware_config configs/kaggle_t4x2.yaml \
  --max_length 2048 --epochs 3 --freeze_embeddings True --gradient_checkpointing True --resume_from auto
```
