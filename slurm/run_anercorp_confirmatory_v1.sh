#!/bin/bash
#SBATCH --job-name=anercorp_v1
#SBATCH --partition=main
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/anercorp_v1_%j.out
#SBATCH --error=logs/anercorp_v1_%j.err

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

# Usage:
#   Technical dry-run (seed 42): sbatch slurm/run_anercorp_confirmatory_v1.sh 42 1 all
#   Full seed run (val only):    sbatch slurm/run_anercorp_confirmatory_v1.sh 42 0 all
#   Single arm resume:           sbatch slurm/run_anercorp_confirmatory_v1.sh 42 0 hard_carry
SEED=${1:-42}
DRY_RUN=${2:-0}
ARM_FILTER=${3:-all}

OUT_ROOT="results/confirmatory_anercorp_v1"
HF_STAGE_PREFIX="confirmatory_anercorp_v1"
HF_REPO_ARG="${HF_BACKUP_REPO}"
EXTRA_FLAGS=(--skip_if_complete True)
if [ "${DRY_RUN}" = "1" ]; then
    OUT_ROOT="results/confirmatory_anercorp_v1_dryrun_v2"
    HF_STAGE_PREFIX="confirmatory_anercorp_v1_dryrun_v2"
    HF_REPO_ARG=""
    EXTRA_FLAGS=(--dry_run --dry_run_successful_updates 20 --dry_run_max_attempts 60 --skip_if_complete False)
fi
mkdir -p "${OUT_ROOT}"

if [ "${ARM_FILTER}" = "all" ]; then
    ARMS=("hard_carry" "soft_carry" "dual_gru_matched" "dual_lstm_matched" "linear_focal")
else
    ARMS=("${ARM_FILTER}")
fi

echo "=== ANERcorp Confirmatory v1 | seed=${SEED} | dry_run=${DRY_RUN} | arms=${ARMS[*]} -> ${OUT_ROOT} ==="
for ARM in "${ARMS[@]}"; do
    echo "--- [ANERcorp v1] arm=${ARM} | seed=${SEED} ---"
    python3 src/eval/flat_ner_confirmatory_ft.py \
        --dataset anercorp \
        --arm "${ARM}" \
        --data_dir data/anercorp \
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
        --warmup_ratio 0.10 \
        --focal_gamma 1.0 \
        --seed "${SEED}" \
        --noise_prob 0.20 \
        --noise_seeds 301 302 303 \
        --open_test_set False \
        --save_local_checkpoint True \
        --hf_backup_repo "${HF_REPO_ARG}" \
        --hf_stage_prefix "${HF_STAGE_PREFIX}" \
        --output_dir "${OUT_ROOT}" \
        "${EXTRA_FLAGS[@]}"
done
echo "=== Completed ANERcorp Confirmatory v1 (seed=${SEED}) ==="
