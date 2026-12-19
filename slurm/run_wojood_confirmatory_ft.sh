#!/bin/bash
#SBATCH --job-name=wojood_conf_ft
#SBATCH --partition=main
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/wojood_conf_ft_%j.out
#SBATCH --error=logs/wojood_conf_ft_%j.err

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

# Usage: sbatch slurm/run_wojood_confirmatory_ft.sh [seed] [include_lstm:0|1] [open_test:False|True]
SEED=${1:-42}
INCLUDE_LSTM=${2:-0}
OPEN_TEST=${3:-False}
OUT_ROOT="results/confirmatory_wojood_ft_v1"

ARMS=("hard_carry" "soft_carry" "dual_gru_matched" "linear_focal")
if [ "${INCLUDE_LSTM}" = "1" ]; then
    ARMS+=("dual_lstm_matched")
fi

echo "=== Confirmatory Wojood 1.1 Full Fine-Tuning | seed=${SEED} | arms=${ARMS[*]} | open_test=${OPEN_TEST} ==="
for ARM in "${ARMS[@]}"; do
    echo "--- Running arm=${ARM} | seed=${SEED} ---"
    python3 src/eval/wojood_confirmatory_ft.py \
        --arm "${ARM}" \
        --config configs/wojood_ner.yaml \
        --hardware_config configs/hpc_a100_mig.yaml \
        --model_name_or_path jhu-clsp/mmbert-base \
        --attn_implementation sdpa \
        --freeze_embeddings True \
        --gradient_checkpointing True \
        --fp16 True \
        --max_length 512 \
        --epochs 10 \
        --batch_size 8 \
        --eval_batch_size 16 \
        --grad_accum 2 \
        --lr 2e-5 \
        --head_lr 2e-4 \
        --pos_weight 2.0 \
        --focal_gamma 1.0 \
        --pred_threshold 0.5 \
        --seed "${SEED}" \
        --noise_prob 0.20 \
        --noise_seeds 301 302 303 \
        --dedup_train_against_val True \
        --open_test_set "${OPEN_TEST}" \
        --hf_backup_repo "${HF_BACKUP_REPO}" \
        --output_dir "${OUT_ROOT}"
done

echo "=== Completed Confirmatory Wojood Full FT (seed=${SEED}) -> ${OUT_ROOT} ==="
