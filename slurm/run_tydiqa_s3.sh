#!/bin/bash
#SBATCH --job-name=mmbert_tydiqa_s3
#SBATCH --partition=main
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=18:00:00
#SBATCH --output=logs/tydiqa_s3_%j.out
#SBATCH --error=logs/tydiqa_s3_%j.err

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
rm -rf "${HF_DATASETS_CACHE}" "/tmp/mmbert_out_${USER}"
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}"
PYDEPS="/tmp/pydeps_449v4_${USER}"
if [ ! -f "${PYDEPS}/.ready" ]; then
    python3 -m pip install --no-cache-dir --target "${PYDEPS}" "datasets==3.3.2" "huggingface-hub==0.29.3" "tokenizers==0.21.1"
    python3 -m pip install --no-cache-dir --target "${PYDEPS}" --no-deps "transformers==4.49.0"
    touch "${PYDEPS}/.ready"
fi
export PYTHONPATH="${PYDEPS}:${PYTHONPATH:-}"

ROUTER=${1:-bi_alif}   # Usage: sbatch slurm/run_tydiqa_s3.sh {none|topk_mlp|bi_gru|bi_lif|bi_alif}
SEED=${2:-42}

echo "=== Running Clean Stage 3 (Span-Only TyDi QA Arabic, Overlapping Parallel Chunks C=64 W=16) | router=${ROUTER} | seed=${SEED} ==="
python3 -c "import transformers, torch; print('torch:', torch.__version__, '| transformers:', transformers.__version__, '| cuda:', torch.cuda.is_available())"

# 1. True Dense vs Routed Efficiency Profile on A100 MIG (Median & P95 ms/doc)
python3 src/metrics/efficiency_profiler.py \
    --router_type "${ROUTER}" \
    --seq_lengths 512 1024 2048 4096 \
    --taus 0.4 0.6 0.8 1.0 \
    --output_json "results/hpc_efficiency_${ROUTER}.json"

# 2. Clean 3-Epoch Training (writes tiny JSON metrics directly to results/, skips 6GB .pt writes)
RES_OUT="results/hpc_tydiqa_${ROUTER}_tau0p6_seed${SEED}"
mkdir -p "${RES_OUT}"

python3 src/train_stage3.py \
    --task tydiqa_ar \
    --router_type "${ROUTER}" \
    --head_type linear \
    --target_tau 0.6 \
    --split_layer 11 \
    --config configs/tydiqa_ar.yaml \
    --hardware_config configs/hpc_a100_mig.yaml \
    --max_length 2048 \
    --epochs 3 \
    --seed "${SEED}" \
    --save_steps 0 \
    --save_checkpoints False \
    --hf_backup_repo "${HF_BACKUP_REPO}" \
    --output_dir "${RES_OUT}"

echo "=== Completed Stage 3 Clean Run (router=${ROUTER}, seed=${SEED}) -> ${RES_OUT} ==="
