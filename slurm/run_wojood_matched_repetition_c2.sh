#!/bin/bash
#SBATCH --job-name=wojood_c2_rep
#SBATCH --partition=main
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/wojood_c2_rep_%j.out
#SBATCH --error=logs/wojood_c2_rep_%j.err

set -euo pipefail
mkdir -p logs results/wojood_matched_repetition_c2_v1
cd ~/mmbert_alif
module load pytorch/2.3-cuda12.1

if [ -f "${HOME}/.hf_env" ]; then
    # shellcheck disable=SC1090
    source "${HOME}/.hf_env"
fi

export TORCH_COMPILE_DISABLE=1
export TOKENIZERS_PARALLELISM=false
export ALLOW_PROD_HF_UPLOAD=0
export MPLCONFIGDIR="/tmp/mpl_${USER}"
export TMPDIR="/tmp"
export XDG_CACHE_HOME="/tmp/cache_${USER}"
export HF_HOME="/tmp/hf_cache_${USER}"
export HF_HUB_CACHE="/tmp/hf_cache_${USER}/hub"
export TRANSFORMERS_CACHE="/tmp/hf_cache_${USER}/hub"
export HF_DATASETS_CACHE="/tmp/hf_cache_${USER}/datasets"
export PIP_CACHE_DIR="/tmp/pip_cache_${USER}"
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${MPLCONFIGDIR}"

PYDEPS="/tmp/pydeps_449v4_${USER}"
if [ ! -f "${PYDEPS}/.ready" ]; then
    python3 -m pip install --no-cache-dir --target "${PYDEPS}" "datasets==3.3.2" "huggingface-hub==0.29.3" "tokenizers==0.21.1"
    python3 -m pip install --no-cache-dir --target "${PYDEPS}" --no-deps "transformers==4.49.0"
    touch "${PYDEPS}/.ready"
fi
export PYTHONPATH="${PYDEPS}:${PYTHONPATH:-}"

SEED="${1:-42}"
OUT_DIR="results/wojood_matched_repetition_c2_v1"
if [ "${SEED}" != "42" ]; then
    OUT_DIR="results/wojood_matched_repetition_c2_v1_seed${SEED}"
fi
mkdir -p "${OUT_DIR}"

echo "=== Stage C2 Matched Recurrent Controls (seed=${SEED}, rev=8ee05625, val ONLY) ==="
python3 src/eval/matched_repetition_c2/runner.py \
    --seed "${SEED}" \
    --checkpoint_revision 8ee056257edcedf7c2f0fd2f47cb752fc2d91e48 \
    --data_dir data/wojood \
    --model_name_or_path jhu-clsp/mmbert-base \
    --max_length 512 \
    --eval_batch_size 16 \
    --fp16 True \
    --n_bootstrap 5000 \
    --output_dir "${OUT_DIR}"
echo "=== Stage C2 Completed (seed=${SEED}) ==="
