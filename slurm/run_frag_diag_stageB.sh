#!/bin/bash
#SBATCH --job-name=frag_diag_B
#SBATCH --partition=main
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/frag_diag_B_%j.out
#SBATCH --error=logs/frag_diag_B_%j.err

set -euo pipefail
mkdir -p logs results/wojood_fragmentation_diagnostics_v1
cd ~/mmbert_alif
module load pytorch/2.3-cuda12.1

if [ -f "${HOME}/.hf_env" ]; then
    # shellcheck disable=SC1090
    source "${HOME}/.hf_env"
fi

export TORCH_COMPILE_DISABLE=1
export TOKENIZERS_PARALLELISM=false
export ALLOW_PROD_HF_UPLOAD=0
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

SEEDS="${1:-42}"
echo "=== Stage B: NER Errors, Natural Fragmentation, Backbone Drift & Neuronal Diagnostics (seeds=${SEEDS}) ==="
python3 src/eval/fragmentation_diagnostics/run_stage.py \
    --stage B \
    --seeds ${SEEDS} \
    --noise_probs 0.00 0.10 0.20 0.30 \
    --noise_seeds 301 302 303 \
    --checkpoint_revision 8ee056257edcedf7c2f0fd2f47cb752fc2d91e48 \
    --data_dir data/wojood \
    --output_dir results/wojood_fragmentation_diagnostics_v1
echo "=== Stage B Completed ==="
