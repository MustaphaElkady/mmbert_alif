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

# Load HF_TOKEN safely from ~/.hf_env if present (chmod 600 ~/.hf_env)
if [ -f "${HOME}/.hf_env" ]; then
    # shellcheck disable=SC1090
    source "${HOME}/.hf_env"
fi
HF_BACKUP_REPO="${HF_BACKUP_REPO:-mustaphaelkady/mmbert-alif-checkpoints-public}"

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

# 1. Stage 1 Dense Linear Baseline (JSON metrics directly to results/, skips heavy .pt)
RES_LIN="results/hpc_wojood_linear_seed${SEED}"
mkdir -p "${RES_LIN}"
python3 src/train_baseline.py \
    --task wojood_ner \
    --config configs/wojood_ner.yaml \
    --hardware_config configs/hpc_a100_mig.yaml \
    --seed "${SEED}" \
    --epochs 10 \
    --save_checkpoints False \
    --hf_backup_repo "${HF_BACKUP_REPO}" \
    --output_dir "${RES_LIN}"

# 2. Stage 2 Controls & Proposed Multi-ALIF (identical seed, splits, epochs, param-matched)
for HEAD in dual_gru multi_lif multi_alif; do
    echo "--- Training Stage 2 head=${HEAD} | seed=${SEED} ---"
    RES_OUT="results/hpc_wojood_${HEAD}_seed${SEED}"
    mkdir -p "${RES_OUT}"
    python3 src/train_stage2.py \
        --task wojood_ner \
        --head_type "${HEAD}" \
        --config configs/wojood_ner.yaml \
        --snn_config configs/stage2_alif.yaml \
        --hardware_config configs/hpc_a100_mig.yaml \
        --seed "${SEED}" \
        --epochs 10 \
        --save_checkpoints False \
        --hf_backup_repo "${HF_BACKUP_REPO}" \
        --output_dir "${RES_OUT}"
done

echo "=== Completed Wojood 1.1 Clean Comparison (Seed=${SEED}) ==="
