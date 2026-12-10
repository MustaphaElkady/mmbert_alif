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
rm -rf "${HF_DATASETS_CACHE}"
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

echo "=== Running Clean Stage 3 (Span-Only TyDi QA Arabic, Detached Carry-Over) | router=${ROUTER} | seed=${SEED} ==="
python3 -c "import transformers, torch; print('torch:', torch.__version__, '| transformers:', transformers.__version__, '| cuda:', torch.cuda.is_available())"

# 1. True Dense vs Routed Efficiency Profile on A100 MIG (Median & P95 ms/doc)
python3 src/metrics/efficiency_profiler.py \
    --router_type "${ROUTER}" \
    --seq_lengths 512 1024 2048 4096 \
    --taus 0.4 0.6 0.8 1.0 \
    --output_json "results/hpc_efficiency_${ROUTER}.json"

# 2. Clean 3-Epoch Training (checkpoints on /tmp, small JSONs synced to results/)
TMP_OUT="/tmp/mmbert_out_${USER}/hpc_tydiqa_${ROUTER}_tau0p6_seed${SEED}"
RES_OUT="results/hpc_tydiqa_${ROUTER}_tau0p6_seed${SEED}"
mkdir -p "${TMP_OUT}" "${RES_OUT}"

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
    --output_dir "${TMP_OUT}"

cp -f "${TMP_OUT}"/*.json "${RES_OUT}/" 2>/dev/null || true
rm -rf "${TMP_OUT}"/*.pt
echo "=== Completed Stage 3 Clean Run (router=${ROUTER}, seed=${SEED}) -> ${RES_OUT} ==="
