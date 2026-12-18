#!/bin/bash
#SBATCH --job-name=wojood_pilot_v1
#SBATCH --partition=main
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/wojood_pilot_v1_%j.out
#SBATCH --error=logs/wojood_pilot_v1_%j.err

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

# Disable torch.compile/Triton & silence tokenizer fork warnings
export TORCH_COMPILE_DISABLE=1
export TOKENIZERS_PARALLELISM=false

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

TRAIN_SIZE=${1:-2048}   # Default 2048 sentences (Page 11 exploratory pilot); pass 0 for full Wojood train split
OUT_DIR=${2:-results/pilot_wojood_falsification_v1}

echo "=== Decisive Frozen-Encoder Wojood 1.1 SNN Falsification Pilot ==="
echo "train_size=${TRAIN_SIZE} | output_dir=${OUT_DIR}"
python3 -c "import transformers, torch; print('torch:', torch.__version__, '| transformers:', transformers.__version__, '| cuda:', torch.cuda.is_available())"

python3 src/eval/wojood_falsification_pilot.py \
    --config configs/wojood_ner.yaml \
    --model_name_or_path jhu-clsp/mmbert-base \
    --attn_implementation sdpa \
    --fp16 True \
    --max_length 512 \
    --encode_batch_size 32 \
    --train_size "${TRAIN_SIZE}" \
    --train_subset_seed 42 \
    --epochs 5 \
    --batch_size 16 \
    --eval_batch_size 32 \
    --lr 1e-3 \
    --weight_decay 0.01 \
    --dropout 0.1 \
    --pos_weight 2.0 \
    --focal_gamma 1.0 \
    --pred_threshold 0.5 \
    --branch_hidden_dim 192 \
    --fused_dim 384 \
    --noise_prob 0.20 \
    --train_seeds 42 102 202 \
    --noise_seeds 301 302 303 \
    --bootstrap_resamples 10000 \
    --practical_margin 0.005 \
    --hf_backup_repo "${HF_BACKUP_REPO}" \
    --output_dir "${OUT_DIR}"

echo "=== Completed Frozen-Encoder Wojood Pilot -> ${OUT_DIR} ==="
