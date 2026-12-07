# Stage 2 — Multi-Timescale ALIF Boundary Recovery Head & Matched Controls

Implements the novel **Multi-Timescale Bidirectional ALIF Head** on top of `jhu-clsp/mmbert-base`, together with strict **parameter-matched non-spiking (`Dual-GRU`, ±2%)** and **static-threshold (`Multi-Timescale LIF`, `gamma = 0`)** controls.

---

## Architecture Highlights
- [src/models/snn/alif_layers.py](src/models/snn/alif_layers.py): FP32-safe (`autocast(enabled=False)`) Bidirectional & **Chunked ALIF** (`L >= 1024`, `chunk_size=256`) with `LayerNorm`, TorchScript-compiled recurrence kernels, `ATan` / `FastSigmoid` surrogates, and epoch-1 `gamma_warmup`.
- [src/models/heads/multitimescale_alif_head.py](src/models/heads/multitimescale_alif_head.py): Fast (`beta ∈ [0.2, 0.5]`) + Slow (`beta ∈ [0.8, 0.95]`) branches, **Cross-Scale Modulation Gate**, continuous **Sub-Threshold Readout** `[s_fast, U_fast, s_slow, U_slow]`, Focal BCE for Nested NER, and Evidence-Accumulator + Native Margin Abstention for Extractive QA.
- [src/models/heads/control_heads.py](src/models/heads/control_heads.py): Parameter-matched `Dual-GRU` (±2% parity via `assert_param_parity`) and static-threshold `Multi-Timescale LIF` (`gamma = 0` frozen).
- [src/train_stage2.py](src/train_stage2.py): Unified DDP-ready FP16 trainer supporting `--head_type {linear, dual_gru, multi_lif, multi_alif}` with live firing-rate / dead-neuron health monitoring every 50 steps.

---

## Exact CLI Commands for Kaggle GPU T4 x2

### 1. Run Unit Tests (Stage 1 + Stage 2)
```bash
pytest -v tests/test_stage1_smoke.py tests/test_stage2_snn.py
```

### 2. Fast `< 60s` Dry-Run on Real `jhu-clsp/mmbert-base` (T4 x2)
```bash
torchrun --nproc_per_node=2 src/train_stage2.py \
  --task wojood_ner --head_type multi_alif \
  --config configs/wojood_ner.yaml \
  --freeze_embeddings True --gradient_checkpointing True \
  --attn_implementation sdpa --dry_run
```

### 3. Full Wojood 1.1 Nested NER Comparison (All 3 Stage 2 Heads)
```bash
# Multi-Timescale ALIF (proposed)
torchrun --nproc_per_node=2 src/train_stage2.py \
  --task wojood_ner --head_type multi_alif \
  --config configs/wojood_ner.yaml --hardware_config configs/kaggle_t4x2.yaml \
  --freeze_embeddings True --gradient_checkpointing True --attn_implementation sdpa --resume_from auto

# Control A: Parameter-Matched Dual-GRU (within ±2% params)
torchrun --nproc_per_node=2 src/train_stage2.py \
  --task wojood_ner --head_type dual_gru \
  --config configs/wojood_ner.yaml --hardware_config configs/kaggle_t4x2.yaml \
  --freeze_embeddings True --gradient_checkpointing True --attn_implementation sdpa --resume_from auto

# Control B: Static-Threshold Multi-Timescale LIF (gamma = 0 frozen)
torchrun --nproc_per_node=2 src/train_stage2.py \
  --task wojood_ner --head_type multi_lif \
  --config configs/wojood_ner.yaml --hardware_config configs/kaggle_t4x2.yaml \
  --freeze_embeddings True --gradient_checkpointing True --attn_implementation sdpa --resume_from auto
```
