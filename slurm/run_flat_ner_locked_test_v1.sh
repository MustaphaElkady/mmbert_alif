#!/bin/bash
#SBATCH --job-name=flat_test_v1
#SBATCH --partition=main
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/flat_test_v1_%j.out
#SBATCH --error=logs/flat_test_v1_%j.err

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

# One-shot locked held-out TEST evaluation (EVAL-ONLY, ZERO RETRAINING)
# Usage: sbatch slurm/run_flat_ner_locked_test_v1.sh {anercorp|wikiann_ar}
DATASET=${1:-anercorp}
OUT_ROOT="results/confirmatory_${DATASET}_v1"
ARMS=("hard_carry" "soft_carry" "dual_gru_matched" "dual_lstm_matched" "linear_focal")
SEEDS=(42 102 202)

for SEED in "${SEEDS[@]}"; do
    for ARM in "${ARMS[@]}"; do
        CKPT="${OUT_ROOT}/${ARM}_seed${SEED}/best_trainable_fp16.pt"
        echo "--- [Locked Test Eval-Only] dataset=${DATASET} arm=${ARM} seed=${SEED} ---"
        python3 src/eval/flat_ner_confirmatory_ft.py \
            --dataset "${DATASET}" \
            --arm "${ARM}" \
            --data_dir "data/${DATASET}" \
            --wikiann_revision f0a3be6dc5564c0cc4150bb660144800a1f539d4 \
            --model_name_or_path jhu-clsp/mmbert-base \
            --attn_implementation sdpa \
            --freeze_embeddings True \
            --gradient_checkpointing False \
            --fp16 True \
            --max_length 512 \
            --eval_batch_size 16 \
            --seed "${SEED}" \
            --noise_prob 0.20 \
            --noise_seeds 301 302 303 \
            --open_test_set True \
            --eval_only_checkpoint "${CKPT}" \
            --output_dir "${OUT_ROOT}"
    done
done
echo "=== Completed Locked Held-Out Test Evaluation (${DATASET}) ==="
