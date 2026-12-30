#!/bin/bash
#SBATCH --job-name=wojood_e3_diag
#SBATCH --partition=main
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=logs/wojood_e3_diag_%j.out
#SBATCH --error=logs/wojood_e3_diag_%j.err

set -euo pipefail
mkdir -p logs results/alif_v2_e3_diagnostics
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

export ALLOW_PROD_HF_UPLOAD=0
RECOVERY_REV="8ee056257edcedf7c2f0fd2f47cb752fc2d91e48"

# Pre-training clean vs noisy (p=0.20) validation-only diagnostics on PINNED historical Wojood v2 checkpoints (seed 42)
for ARM in hard_carry soft_carry; do
    echo "=== Pre-training diagnostics: ${ARM} (seed 42, rev=${RECOVERY_REV}, val ONLY) ==="
    python3 src/eval/diagnose_wojood_alif_noise.py \
        --arm "${ARM}" \
        --checkpoint "hf://${HF_BACKUP_REPO}/confirmatory_wojood_v2/${ARM}_seed42/best_trainable_fp16.pt" \
        --checkpoint_revision "${RECOVERY_REV}" \
        --historical_summary_json "results/confirmatory_wojood_v2/${ARM}_seed42/confirmatory_summary.json" \
        --data_dir data/wojood \
        --model_name_or_path jhu-clsp/mmbert-base \
        --max_length 512 \
        --eval_batch_size 16 \
        --fp16 True \
        --noise_prob 0.20 \
        --noise_seeds 301 302 303 \
        --output_json "results/alif_v2_e3_diagnostics/wojood_v2_${ARM}_seed42_val_diag.json"
done
echo "=== Completed Pre-Training Diagnostics ==="
