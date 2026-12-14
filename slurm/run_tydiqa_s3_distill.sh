#!/bin/bash
#SBATCH --job-name=mmbert_s3_kd
#SBATCH --partition=main
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/tydiqa_s3_kd_%j.out
#SBATCH --error=logs/tydiqa_s3_kd_%j.err

set -euo pipefail
mkdir -p logs results
cd ~/mmbert_alif
module load pytorch/2.3-cuda12.1

# Load HF_TOKEN safely from ~/.hf_env if present (chmod 600 ~/.hf_env)
if [ -f "${HOME}/.hf_env" ]; then
    # shellcheck disable=SC1090
    source "${HOME}/.hf_env"
fi
HF_BACKUP_REPO="${HF_BACKUP_REPO:-mustaphaelkady/mmbert-alif-checkpoints-public}"
DENSE_TEACHER_URI="${DENSE_TEACHER_URI:-hf://mustaphaelkady/mmbert-alif-checkpoints-public/stage3/hpc_tydiqa_none_tau0p6_seed42/best_trainable_fp16.pt}"

# Disable torch.compile/Triton (prevents ModernBert triton_key mismatch on HPC pytorch module)
export TORCH_COMPILE_DISABLE=1

# Keep ALL heavy caches & transformers==4.49.0 on node-local /tmp (avoids NFS home quota!)
export TMPDIR="/tmp"
export XDG_CACHE_HOME="/tmp/cache_${USER}"
export HF_HOME="/tmp/hf_cache_${USER}"
export HF_HUB_CACHE="/tmp/hf_cache_${USER}/hub"
export TRANSFORMERS_CACHE="/tmp/hf_cache_${USER}/hub"
export HF_DATASETS_CACHE="/tmp/hf_cache_${USER}/datasets"
export PIP_CACHE_DIR="/tmp/pip_cache_${USER}"
rm -rf "${HF_DATASETS_CACHE}" "/tmp/mmbert_out_${USER}"
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}"
PYDEPS="/tmp/pydeps_449v4_${USER}"
if [ ! -f "${PYDEPS}/.ready" ]; then
    python3 -m pip install --no-cache-dir --target "${PYDEPS}" "datasets==3.3.2" "huggingface-hub==0.29.3" "tokenizers==0.21.1"
    python3 -m pip install --no-cache-dir --target "${PYDEPS}" --no-deps "transformers==4.49.0"
    touch "${PYDEPS}/.ready"
fi
export PYTHONPATH="${PYDEPS}:${PYTHONPATH:-}"

ROUTER=${1:-bi_lif}   # Usage: sbatch slurm/run_tydiqa_s3_distill.sh {bi_lif|bi_alif|bi_gru|topk_mlp} [seed] [tau]
SEED=${2:-42}
TAU=${3:-0.6}
TAU_TAG=${TAU/./p}

echo "=== Running Stage 3 Plug-and-Play Frozen-Backbone Router KD | router=${ROUTER} | tau=${TAU} | seed=${SEED} ==="
echo "Teacher: ${DENSE_TEACHER_URI}"
python3 -c "import transformers, torch; print('torch:', torch.__version__, '| transformers:', transformers.__version__, '| cuda:', torch.cuda.is_available())"

RES_OUT="results/hpc_tydiqa_pnp_${ROUTER}_tau${TAU_TAG}_seed${SEED}"
mkdir -p "${RES_OUT}"

python3 src/train_stage3.py \
    --task tydiqa_ar \
    --router_type "${ROUTER}" \
    --head_type linear \
    --target_tau "${TAU}" \
    --split_layer 11 \
    --config configs/tydiqa_ar.yaml \
    --hardware_config configs/hpc_a100_mig.yaml \
    --max_length 2048 \
    --epochs 2 \
    --lr 3.0e-4 \
    --head_lr 3.0e-4 \
    --init_from_dense "${DENSE_TEACHER_URI}" \
    --freeze_backbone_for_router True \
    --eval_before_train True \
    --distill_alpha 0.7 \
    --distill_temp 2.0 \
    --distill_hidden_beta 0.5 \
    --tau_anneal_epochs 0.25 \
    --seed "${SEED}" \
    --save_steps 0 \
    --save_checkpoints False \
    --hf_backup_repo "${HF_BACKUP_REPO}" \
    --output_dir "${RES_OUT}"

echo "=== Completed Stage 3 Plug-and-Play KD (router=${ROUTER}, tau=${TAU}, seed=${SEED}) -> ${RES_OUT} ==="
