#!/bin/bash
#SBATCH --job-name=wojood_frz_full
#SBATCH --partition=main
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/wojood_frz_full_%j.out
#SBATCH --error=logs/wojood_frz_full_%j.err

set -euo pipefail
mkdir -p logs results
cd ~/mmbert_alif
module load pytorch/2.3-cuda12.1

if [ -f "${HOME}/.hf_env" ]; then
    # shellcheck disable=SC1090
    source "${HOME}/.hf_env"
fi
HF_BACKUP_REPO="${HF_BACKUP_REPO:-mustaphaelkady/mmbert-alif-checkpoints-public}"

export TORCH_COMPILE_DISABLE=1
export TOKENIZERS_PARALLELISM=false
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

# Full-Data Frozen-Encoder Reference (23,125 train sentences, 10 epochs)
# Isolates backbone fine-tuning from training-set size by matching confirmatory_ft arms & epochs!
OUT_DIR=${1:-results/reference_wojood_frozen_full_v1}
INCLUDE_LSTM=${2:-0}

ARMS=("hard_carry" "soft_carry" "dual_gru_matched" "linear_focal")
if [ "${INCLUDE_LSTM}" = "1" ]; then
    ARMS+=("dual_lstm_matched")
fi

echo "=== Full-Data Frozen-Encoder Reference (23,125 train, 10 epochs) | arms=${ARMS[*]} ==="
python3 src/eval/wojood_falsification_pilot.py \
    --config configs/wojood_ner.yaml \
    --model_name_or_path jhu-clsp/mmbert-base \
    --attn_implementation sdpa \
    --fp16 True \
    --max_length 512 \
    --encode_batch_size 32 \
    --train_size 0 \
    --epochs 10 \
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
    --arms "${ARMS[@]}" \
    --bootstrap_resamples 10000 \
    --practical_margin 0.005 \
    --hf_backup_repo "${HF_BACKUP_REPO}" \
    --output_dir "${OUT_DIR}"

echo "=== Completed Full-Data Frozen Reference -> ${OUT_DIR} ==="
