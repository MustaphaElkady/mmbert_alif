# MANDATORY ENGINEERING & SCIENTIFIC GUARDRAILS (READ BEFORE EVERY STAGE)

You MUST strictly enforce all of the following rules across Stages 1–4 of the `mmBERT` + ALIF Arabic NLP thesis repository. Never silently skip any check below.

### 1. mmBERT (ModernBERT) Architecture & RoPE Safety
- **Dynamic Module Inspection:** Inspect `AutoModel.from_pretrained("jhu-clsp/mmbert-base")` at runtime; do NOT hardcode BERT attribute names (ModernBERT uses `embeddings.tok_embeddings`, `layers`, and separate local/global `rotary_emb`).
- **Embedding Freezing:** Freeze the 256k Gemma-2 embedding table (`requires_grad_(False)`) by default to save ~3 GB of AdamW state on NVIDIA T4 (16 GB).
- **RoPE + Sliding Window Consistency in Stage 3:** When packing selected tokens `idx` after `split_layer = 11`, ALWAYS pass their original `position_ids[:, idx]` to layers 12–22 so RoPE relative distances remain exact. Explicitly handle or document local sliding-window masks over packed sequences (either recompute local mask from `|pos_i - pos_j| <= window` or treat upper layers as sparse anchor attention).

### 2. Arabic Data & Label Integrity (Zero Silent Bugs)
- **TyDi QA UTF-8 Byte-to-Char Conversion:** TyDi QA Arabic answer spans use **UTF-8 byte offsets**, NOT Python character indices (each Arabic character is 2 bytes). ALWAYS convert byte offsets to character offsets via UTF-8 decoding and add a unit test verifying extracted answer text matches ground truth.
- **WojoodNER Nested Multi-Label Formulation:** Never use single-label Softmax BIO for Nested NER. Use multi-label `BCEWithLogitsLoss` (or per-entity-type BIO/span heads) aligned via tokenizer `offset_mapping` so overlapping inner (`GPE`) and outer (`ORG`) entities coexist cleanly.
- **ArabicaQA NoAns Imbalance:** Because unanswerable (`NoAns`) questions are only ~4% of ArabicaQA, apply class-weighted loss or balanced dev/train sampling and tune the abstention threshold on the dev set.

### 3. SNN Numerical Stability, Speed & Fair Comparison
- **FP32 Membrane Dynamics:** Wrap all ALIF recurrence updates (`U_t`, `b_t`, `theta_t`) inside `torch.cuda.amp.autocast(enabled=False)` in FP32, then cast outputs back to FP16 to prevent NaN/underflow.
- **Prevent Dead Neurons & Vanishing BPTT:**
  - Apply `LayerNorm` before synaptic current projection `I_t` and initialize `theta_0` so initial firing rate is ~0.3–0.5.
  - For long sequences (`L >= 1024`), implement **Chunked ALIF** (configurable chunk size `128` or `256` with detached state carry-over across chunks) to prevent vanishing surrogate gradients and speed up T4 training.
  - Log `firing_rate` and `dead_neuron_pct` every 50 steps; raise a warning if firing rate falls outside `[0.05, 0.95]`.
- **Sub-Threshold Readout:** In Stage 2 (`Multi-Timescale ALIF Head`), ALWAYS fuse both binary spikes AND sub-threshold membrane potentials `[s_fast, U_fast, s_slow, U_slow]` into the output projection so ALIF retains continuous precision comparable to `Dual-GRU`.
- **No Naive Python Loops in Benchmarks:** Use `SpikingJelly` (`cupy-cuda12x` backend) or `torch.jit.script` for ALIF recurrence. Benchmark actual wall-clock latency (`ms/doc`) on T4—the router must achieve real wall-clock speedup at `L = 2048`, not just theoretical FLOP reduction.
- **Fixed-Budget Batch Packing in Training:** During batched training in Stage 3, select exact `M = ceil(tau * N)` tokens per sample ranked by the ALIF adaptive margin `(U_i - theta_i)` using Straight-Through Estimator (STE) to avoid variable-length re-padding overhead; evaluate dynamic threshold routing at `batch_size = 1`.

### 4. Kaggle GPU T4 x2 Runtime Rules
- **Turing (`sm_75`) Compatibility:** Strictly use FP16 (`GradScaler`) and `attn_implementation="sdpa"` or `"eager"`. NEVER use BF16 or Flash Attention 2.
- **Session & DDP Safety:** Support `torchrun --nproc_per_node=2`, save resumable checkpoints after every epoch, and include a `--dry_run` flag (10 steps) in every training script to verify zero OOM before full runs.