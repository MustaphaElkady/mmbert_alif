#!/bin/bash
#SBATCH --job-name=flat_rob_v1
#SBATCH --partition=main
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/flat_rob_v1_%j.out
#SBATCH --error=logs/flat_rob_v1_%j.err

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

# Usage: sbatch slurm/run_flat_ner_robustness_v1.sh {anercorp|wikiann_ar} {val|test} [ckpt_template]
DATASET=${1:-anercorp}
SPLIT=${2:-test}
CKPT_TPL=${3:-"hf://${HF_BACKUP_REPO}/confirmatory_${DATASET}_v1/{arm}_seed{seed}/best_trainable_fp16.pt"}

python3 src/eval/robustness_curves.py \
    --dataset "${DATASET}" \
    --split "${SPLIT}" \
    --data_dir "data/${DATASET}" \
    --wikiann_revision f0a3be6dc5564c0cc4150bb660144800a1f539d4 \
    --model_name_or_path jhu-clsp/mmbert-base \
    --checkpoint_template "${CKPT_TPL}" \
    --noise_levels 0.00 0.05 0.10 0.15 0.20 0.25 0.30 \
    --noise_seeds 301 302 303 \
    --output_dir results/robustness_curves_v1

python3 src/eval/cross_dataset_stats.py \
    --curve_dir "results/robustness_curves_v1/${DATASET}" \
    --split "${SPLIT}" \
    --n_bootstrap 5000 \
    --delta_margin_pts 0.50 \
    --output_json "results/robustness_curves_v1/${DATASET}/cross_dataset_stats_${SPLIT}.json"
