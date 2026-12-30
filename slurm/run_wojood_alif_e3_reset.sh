#!/bin/bash
#SBATCH --job-name=wojood_e3_rst
#SBATCH --partition=main
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/wojood_e3_rst_%j.out
#SBATCH --error=logs/wojood_e3_rst_%j.err

set -euo pipefail
mkdir -p logs results/alif_v2_e3_reset
cd ~/mmbert_alif
module load pytorch/2.3-cuda12.1

if [ -f "${HOME}/.hf_env" ]; then
    # shellcheck disable=SC1090
    source "${HOME}/.hf_env"
fi
HF_BACKUP_REPO="${HF_BACKUP_REPO:-mustaphaelkady/mmbert-alif-checkpoints-public}"

export TORCH_COMPILE_DISABLE=1
export TOKENIZERS_PARALLELISM=false
export ALLOW_PROD_HF_UPLOAD=1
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
#   sbatch slurm/run_wojood_alif_e3_reset.sh <reset_mode> <reset_eta> <reset_learnable> [seed] [arm_filter]
# Examples (validation-only screening, seed 42, both hard_carry and soft_carry):
#   E0  (orig):        sbatch slurm/run_wojood_alif_e3_reset.sh subtractive_adapted 1.00 False 42 both
#   E3a (eta=0.75):    sbatch slurm/run_wojood_alif_e3_reset.sh damped_adapted      0.75 False 42 both
#   E3a (eta=0.50):    sbatch slurm/run_wojood_alif_e3_reset.sh damped_adapted      0.50 False 42 both
#   E3a (eta=0.25):    sbatch slurm/run_wojood_alif_e3_reset.sh damped_adapted      0.25 False 42 both
#   E3b (eta=1.00):    sbatch slurm/run_wojood_alif_e3_reset.sh damped_base         1.00 False 42 both
#   E3b (eta=0.75):    sbatch slurm/run_wojood_alif_e3_reset.sh damped_base         0.75 False 42 both
#   E3b (eta=0.50):    sbatch slurm/run_wojood_alif_e3_reset.sh damped_base         0.50 False 42 both
#   E3b (eta=0.25):    sbatch slurm/run_wojood_alif_e3_reset.sh damped_base         0.25 False 42 both
#   E3c (learn adapt): sbatch slurm/run_wojood_alif_e3_reset.sh damped_adapted      0.75 True  42 both
#   E3c (learn base):  sbatch slurm/run_wojood_alif_e3_reset.sh damped_base         0.75 True  42 both
RESET_MODE=${1:-subtractive_adapted}
RESET_ETA=${2:-1.00}
RESET_LEARNABLE=${3:-False}
SEED=${4:-42}
ARM_FILTER=${5:-both}

if [ "${ARM_FILTER}" = "both" ]; then
    ARMS=("hard_carry" "soft_carry")
else
    ARMS=("${ARM_FILTER}")
fi

echo "=== Wojood Phase 1 E3 Reset | mode=${RESET_MODE} eta=${RESET_ETA} learnable=${RESET_LEARNABLE} seed=${SEED} arms=${ARMS[*]} ==="
for ARM in "${ARMS[@]}"; do
    echo "--- Running arm=${ARM} ---"
    python3 src/eval/wojood_alif_e3_reset.py \
        --arm "${ARM}" \
        --reset_mode "${RESET_MODE}" \
        --reset_eta "${RESET_ETA}" \
        --reset_learnable "${RESET_LEARNABLE}" \
        --data_dir data/wojood \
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
        --dropout 0.10 \
        --pos_weight 2.0 \
        --focal_gamma 1.0 \
        --pred_threshold 0.50 \
        --branch_hidden_dim 192 \
        --fused_dim 384 \
        --seed "${SEED}" \
        --noise_prob 0.20 \
        --noise_seeds 301 302 303 \
        --output_dir results/alif_v2_e3_reset \
        --hf_backup_repo "${HF_BACKUP_REPO}" \
        --hf_stage_prefix alif_v2_e3_reset
done
echo "=== Completed Wojood Phase 1 E3 Reset (${RESET_MODE}, eta=${RESET_ETA}, learnable=${RESET_LEARNABLE}, seed=${SEED}) ==="
