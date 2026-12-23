#!/bin/bash
#SBATCH --job-name=wojood_rob_v1
#SBATCH --partition=main
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/wojood_rob_v1_%j.out
#SBATCH --error=logs/wojood_rob_v1_%j.err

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

# Post-Hoc Exploratory Multi-Severity Robustness Curves on EXISTING locked Wojood 1.1 checkpoints (NO RETRAINING)
python3 src/eval/robustness_curves.py \
    --dataset wojood \
    --split test \
    --data_dir data/wojood \
    --model_name_or_path jhu-clsp/mmbert-base \
    --checkpoint_template "hf://${HF_BACKUP_REPO}/confirmatory_wojood_v2/{arm}_seed{seed}/best_trainable_fp16.pt" \
    --noise_levels 0.00 0.05 0.10 0.15 0.20 0.25 0.30 \
    --noise_seeds 301 302 303 \
    --output_dir results/robustness_curves_v1

# Mandatory Reproduction Gate: halt if p=0.00 or p=0.20 drifts > 0.05 pts from locked historical Wojood v2!
python3 src/eval/verify_wojood_reproduction.py \
    --historical_stats_json results/confirmatory_wojood_v2/final_test_statistical_analysis.json \
    --recomputed_curve_dir results/robustness_curves_v1/wojood \
    --tolerance_pts 0.05 \
    --output_json results/robustness_curves_v1/wojood/wojood_reproduction_verification.json

python3 src/eval/cross_dataset_stats.py \
    --curve_dir results/robustness_curves_v1/wojood \
    --split test \
    --n_bootstrap 5000 \
    --delta_margin_pts 0.50 \
    --output_json results/robustness_curves_v1/wojood/cross_dataset_stats_test.json
