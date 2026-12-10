#!/bin/bash
#SBATCH --job-name=mmbert_wojood_s12
#SBATCH --partition=main
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/wojood_s12_%j.out
#SBATCH --error=logs/wojood_s12_%j.err

set -euo pipefail
mkdir -p logs results
cd ~/mmbert_alif
module load pytorch/2.3-cuda12.1

# Disable torch.compile/Triton (prevents ModernBert triton_key mismatch on HPC pytorch module)
export TORCH_COMPILE_DISABLE=1

# Keep ALL heavy caches & transformers==4.49.0 on node-local /tmp (avoids NFS home quota!)
export TMPDIR="/tmp"
export XDG_CACHE_HOME="/tmp/cache_${USER}"
export HF_HOME="/tmp/hf_cache_${USER}"
export HF_HUB_CACHE="/tmp/hf_cache_${USER}/hub"
export TRANSFORMERS_CACHE="/tmp/hf_cache_${USER}/hub"
export HF_DATASETS_CACHE="/tmp/hf_cache_${USER}/datasets"
export PIP_CACHE_DIR="/tmp/pip_cache_${USER}"
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}"
PYDEPS="/tmp/pydeps_449v4_${USER}"
if [ ! -f "${PYDEPS}/.ready" ]; then
    python3 -m pip install --no-cache-dir --target "${PYDEPS}" "datasets==3.3.2" "huggingface-hub==0.29.3" "tokenizers==0.21.1"
    python3 -m pip install --no-cache-dir --target "${PYDEPS}" --no-deps "transformers==4.49.0"
    touch "${PYDEPS}/.ready"
fi
export PYTHONPATH="${PYDEPS}:${PYTHONPATH:-}"

SEED=${1:-42}
echo "=== Running Clean Stages 1 & 2 (Wojood 1.1 Nested NER) | Seed=${SEED} ==="

# 1. Stage 1 Dense Linear Baseline
TMP_LIN="/tmp/mmbert_out_${USER}/hpc_wojood_linear_seed${SEED}"
RES_LIN="results/hpc_wojood_linear_seed${SEED}"
mkdir -p "${TMP_LIN}" "${RES_LIN}"
python3 src/train_baseline.py \
    --task wojood_ner \
    --config configs/wojood_ner.yaml \
    --hardware_config configs/hpc_a100_mig.yaml \
    --seed "${SEED}" \
    --epochs 10 \
    --output_dir "${TMP_LIN}"
cp -f "${TMP_LIN}"/*.json "${RES_LIN}/" 2>/dev/null || true
rm -rf "${TMP_LIN}"/*.pt

# 2. Stage 2 Controls & Proposed Multi-ALIF (identical seed, splits, epochs, param-matched)
for HEAD in dual_gru multi_lif multi_alif; do
    echo "--- Training Stage 2 head=${HEAD} | seed=${SEED} ---"
    TMP_OUT="/tmp/mmbert_out_${USER}/hpc_wojood_${HEAD}_seed${SEED}"
    RES_OUT="results/hpc_wojood_${HEAD}_seed${SEED}"
    mkdir -p "${TMP_OUT}" "${RES_OUT}"
    python3 src/train_stage2.py \
        --task wojood_ner \
        --head_type "${HEAD}" \
        --config configs/wojood_ner.yaml \
        --alif_config configs/stage2_alif.yaml \
        --hardware_config configs/hpc_a100_mig.yaml \
        --seed "${SEED}" \
        --epochs 10 \
        --output_dir "${TMP_OUT}"
    cp -f "${TMP_OUT}"/*.json "${RES_OUT}/" 2>/dev/null || true
    rm -rf "${TMP_OUT}"/*.pt
done

echo "=== Completed Wojood 1.1 Clean Comparison (Seed=${SEED}) ==="
