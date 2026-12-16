#!/bin/bash
#SBATCH --job-name=mmbert_robust
#SBATCH --partition=main
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/robustness_%j.out
#SBATCH --error=logs/robustness_%j.err

set -euo pipefail
mkdir -p logs results
cd ~/mmbert_alif
module load pytorch/2.3-cuda12.1

# Load HF_TOKEN safely from ~/.hf_env if present
if [ -f "${HOME}/.hf_env" ]; then
    # shellcheck disable=SC1090
    source "${HOME}/.hf_env"
fi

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

echo "=== Running Zero-Disk Arabic Orthographic Noise Robustness (Wojood 1.1 + TyDi QA Arabic) ==="
python3 src/eval/run_hpc_robustness.py \
    --hf_repo "mustaphaelkady/mmbert-alif-checkpoints-public" \
    --tasks wojood tydiqa \
    --noise_levels 0.0 0.05 0.10 0.20 \
    --qa_batch_size 8 \
    --ner_batch_size 32 \
    --seed 42 \
    --output_dir results

echo "=== Completed Arabic Orthographic Noise Robustness Suite ==="
