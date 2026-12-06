# Stage 1 — Dense `mmBERT` Baseline for Arabic NLP (Kaggle GPU T4 x2)

Master's Thesis Repository: **"Adaptive Spike-Driven Token Routing and Multi-Timescale Boundary Recovery in Long-Context Multilingual Encoders (`mmBERT` + ALIF for Arabic NLP)"**.

---

## Project Structure

```text
├── configs/
│   ├── kaggle_t4x2.yaml        # Shared T4 x2 hardware & runtime defaults (FP16, SDPA, frozen emb)
│   ├── wojood_ner.yaml         # SinaLab/Wojood (Flat & Nested Arabic NER)
│   ├── tydiqa_ar.yaml          # google-research-datasets/tydiqa (Arabic primary_task, 2048–4096)
│   └── arabicaqa.yaml          # ArabicaQA (Arabic Extractive QA: HasAns + NoAns)
├── src/
│   ├── data/
│   │   ├── wojood_loader.py    # Flat & Nested NER loader + subword alignment & span decoding
│   │   ├── qa_loader.py        # TyDi QA (UTF-8 byte->char offsets) & ArabicaQA SQuAD-v2 loader
│   │   └── simple_tokenizer.py # Lightweight offline Arabic subword tokenizer for smoke tests
│   ├── models/
│   │   └── mmbert_baseline.py  # Dynamic inspector, T4-safe loader, Nested NER & Extractive QA heads
│   ├── metrics/
│   │   └── arabic_metrics.py   # Flat/Nested Micro-F1, PBER, Arabic QA EM/F1, HasAns/NoAns F1, ECE
│   ├── train_baseline.py       # Unified DDP-ready FP16 trainer with epoch checkpointing & --dry_run
│   └── profile_latency.py      # Peak VRAM & ms/doc latency profiler across [512, 1024, 2048, 4096]
├── notebooks/
│   └── stage1_kaggle_runner.ipynb
├── tests/
│   └── test_stage1_smoke.py
└── requirements.txt
```

---

## Mandatory Kaggle GPU T4 (`sm_75`) Compatibility Rules

| Rule | Implementation |
|---|---|
| **FP16 AMP only** | `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler`. No BF16. |
| **SDPA / Eager attention** | `--attn_implementation sdpa` (or `eager`). Flash Attention 2 is explicitly blocked. |
| **Frozen 256k embeddings** | `--freeze_embeddings True` (default) freezes `embeddings.tok_embeddings` dynamically, saving ~2.4–3.0 GB of AdamW state VRAM. |
| **Gradient checkpointing** | `--gradient_checkpointing True` + `enable_input_require_grads()` hook so gradients still flow through all 22 ModernBERT layers when embeddings are frozen. |
| **12h session resilience** | Saves `latest_checkpoint.pt`, `checkpoint_epoch_{e}.pt`, `best_checkpoint.pt`, and `metrics_history.json` after every epoch. Resume with `--resume_from auto`. |

---

## Exact CLI Commands for Kaggle GPU T4 x2

### 1. Install Dependencies & Verify Smoke Tests
```bash
pip install -q -U -r requirements.txt
pytest -v tests/test_stage1_smoke.py
```

### 2. Fast `< 60s` Dry-Run (10 Steps on Real `jhu-clsp/mmbert-base`, T4 x2)
```bash
torchrun --nproc_per_node=2 src/train_baseline.py \
  --task wojood_ner \
  --config configs/wojood_ner.yaml \
  --freeze_embeddings True \
  --gradient_checkpointing True \
  --attn_implementation sdpa \
  --dry_run \
  --output_dir outputs/dry_run_wojood
```

*(For offline/CPU-only local smoke testing without downloading Hugging Face weights, add `--tiny_dummy_model`.)*

### 3. Benchmark Dense `mmbert-base` Peak VRAM & Latency (`[512, 1024, 2048, 4096]`)
```bash
python src/profile_latency.py \
  --model_name_or_path jhu-clsp/mmbert-base \
  --attn_implementation sdpa \
  --seq_lengths 512 1024 2048 4096 \
  --batch_size 1 \
  --include_backward \
  --output_json outputs/t4_latency_profile.json
```

### 4. Full Stage 1 Training on Kaggle T4 x2 (DDP + FP16 + Auto-Resume)

**SinaLab/Wojood (Nested NER):**
```bash
torchrun --nproc_per_node=2 src/train_baseline.py \
  --task wojood_ner \
  --config configs/wojood_ner.yaml \
  --hardware_config configs/kaggle_t4x2.yaml \
  --freeze_embeddings True \
  --gradient_checkpointing True \
  --attn_implementation sdpa \
  --resume_from auto
```

**TyDi QA Arabic (`primary_task`, Long-Context 2048 or 4096):**
```bash
torchrun --nproc_per_node=2 src/train_baseline.py \
  --task tydiqa_ar \
  --config configs/tydiqa_ar.yaml \
  --hardware_config configs/kaggle_t4x2.yaml \
  --max_length 2048 \
  --freeze_embeddings True \
  --gradient_checkpointing True \
  --attn_implementation sdpa \
  --resume_from auto
```

**ArabicaQA (`HasAns` + `NoAns`):**
```bash
torchrun --nproc_per_node=2 src/train_baseline.py \
  --task arabicaqa \
  --config configs/arabicaqa.yaml \
  --hardware_config configs/kaggle_t4x2.yaml \
  --freeze_embeddings True \
  --gradient_checkpointing True \
  --attn_implementation sdpa \
  --resume_from auto
```
