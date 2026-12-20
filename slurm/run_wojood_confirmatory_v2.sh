#!/bin/bash
#SBATCH --job-name=wojood_conf_v2
#SBATCH --partition=main
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=logs/wojood_conf_v2_%j.out
#SBATCH --error=logs/wojood_conf_v2_%j.err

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

# Wojood 1.1 Confirmatory v2 Protocol (FIVE arms, official splits preserved, dual official + de-overlapped eval)
# Usage:
#   Technical dry-run (seed 42):  sbatch slurm/run_wojood_confirmatory_v2.sh 42 False 1
#   Full seed run (val only):     sbatch slurm/run_wojood_confirmatory_v2.sh 42 False 0
#   Final locked run (with test): sbatch slurm/run_wojood_confirmatory_v2.sh 42 True 0
SEED=${1:-42}
OPEN_TEST=${2:-False}
DRY_RUN=${3:-0}
OUT_ROOT="results/confirmatory_wojood_v2"
mkdir -p "${OUT_ROOT}"

# Step 0: Always generate/refresh the official Wojood 1.1 data manifest first (takes ~5s)
if [ ! -f "${OUT_ROOT}/wojood_data_manifest.json" ]; then
    python3 src/eval/wojood_data_manifest.py \
        --data_dir data/wojood \
        --output_json "${OUT_ROOT}/wojood_data_manifest.json"
fi

ARMS=("hard_carry" "soft_carry" "dual_gru_matched" "dual_lstm_matched" "linear_focal")
EXTRA_FLAGS=()
if [ "${DRY_RUN}" = "1" ]; then
    EXTRA_FLAGS+=(--dry_run)
    OUT_ROOT="results/confirmatory_wojood_v2_dryrun"
    mkdir -p "${OUT_ROOT}"
fi

echo "=== Wojood 1.1 Confirmatory v2 (5 Arms) | seed=${SEED} | open_test=${OPEN_TEST} | dry_run=${DRY_RUN} -> ${OUT_ROOT} ==="
for ARM in "${ARMS[@]}"; do
    echo "--- [Confirmatory v2] arm=${ARM} | seed=${SEED} ---"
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
        --weight_decay 0.01 \
        --warmup_ratio 0.1 \
        --pos_weight 2.0 \
        --focal_gamma 1.0 \
        --pred_threshold 0.5 \
        --seed "${SEED}" \
        --noise_prob 0.20 \
        --noise_seeds 301 302 303 \
        --dedup_train_against_val False \
        --open_test_set "${OPEN_TEST}" \
        --hf_backup_repo "${HF_BACKUP_REPO}" \
        --hf_stage_prefix confirmatory_wojood_v2 \
        --save_local_checkpoint False \
        --output_dir "${OUT_ROOT}" \
        "${EXTRA_FLAGS[@]}"
done

echo "=== Completed Wojood 1.1 Confirmatory v2 (seed=${SEED}) -> ${OUT_ROOT} ==="
