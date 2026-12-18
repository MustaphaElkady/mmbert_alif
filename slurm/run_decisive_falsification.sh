#!/bin/bash
#SBATCH --job-name=mmbert_falsify
#SBATCH --partition=main
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=logs/falsify_%j.out
#SBATCH --error=logs/falsify_%j.err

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

# Disable torch.compile/Triton & silence tokenizer fork warnings
export TORCH_COMPILE_DISABLE=1
export TOKENIZERS_PARALLELISM=false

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

SUITE=${1:-wojood}   # Usage: sbatch slurm/run_decisive_falsification.sh {wojood|tydiqa} [seed]
SEED=${2:-42}

echo "=== Decisive SNN Falsification Suite | suite=${SUITE} | seed=${SEED} ==="
python3 -c "import transformers, torch; print('torch:', torch.__version__, '| transformers:', transformers.__version__, '| cuda:', torch.cuda.is_available())"

if [ "${SUITE}" = "wojood" ]; then
    # 3 exact parameter-matched falsification controls for Multi-ALIF on Wojood 1.1 Nested NER
    # Each runs 10 epochs + immediate best-epoch Arabic Orthographic Noise evaluation (p in {0, 0.05, 0.10, 0.20})
    # Baseline reference: results/hpc_wojood_multi_alif_seed42 (Full-ALIF: hard + both -> 70.49% nested / 63.24% inner @ p=0.20)
    for SPEC in "continuous_soft:both" "hard:spikes_only" "state_reset:both"; do
        SMODE="${SPEC%%:*}"
        RMODE="${SPEC##*:}"
        TAG="${SMODE}"
        if [ "${RMODE}" = "spikes_only" ]; then
            TAG="spikes_only"
        fi
        RES_OUT="results/hpc_falsify_wojood_${TAG}_seed${SEED}"
        mkdir -p "${RES_OUT}"
        echo "--- [Wojood Falsification] spike_mode=${SMODE} | readout_mode=${RMODE} -> ${RES_OUT} ---"
        python3 src/train_stage2.py \
            --task wojood_ner \
            --head_type multi_alif \
            --alif_spike_mode "${SMODE}" \
            --alif_readout_mode "${RMODE}" \
            --eval_arabic_noise True \
            --config configs/wojood_ner.yaml \
            --snn_config configs/stage2_alif.yaml \
            --hardware_config configs/hpc_a100_mig.yaml \
            --seed "${SEED}" \
            --epochs 10 \
            --save_checkpoints False \
            --hf_backup_repo "${HF_BACKUP_REPO}" \
            --output_dir "${RES_OUT}"
    done
elif [ "${SUITE}" = "tydiqa" ]; then
    # 3 exact parameter-matched falsification controls for Plug-and-Play Bi-ALIF @ tau=0.40 (60% pruned)
    # 1 epoch each (Full Bi-ALIF @ tau=0.40 peaked at Ep 1: 77.75% F1, Ep0=51.08%)
    for SPEC in "continuous_soft:both" "hard:spikes_only" "state_reset:both"; do
        SMODE="${SPEC%%:*}"
        RMODE="${SPEC##*:}"
        TAG="${SMODE}"
        if [ "${RMODE}" = "spikes_only" ]; then
            TAG="spikes_only"
        fi
        RES_OUT="results/hpc_falsify_tydiqa_pnp_${TAG}_tau0p4_seed${SEED}"
        mkdir -p "${RES_OUT}"
        echo "--- [TyDi QA tau=0.40 Falsification] spike_mode=${SMODE} | readout_mode=${RMODE} -> ${RES_OUT} ---"
        python3 src/train_stage3.py \
            --task tydiqa_ar \
            --router_type bi_alif \
            --alif_spike_mode "${SMODE}" \
            --alif_readout_mode "${RMODE}" \
            --head_type linear \
            --target_tau 0.4 \
            --split_layer 11 \
            --config configs/tydiqa_ar.yaml \
            --hardware_config configs/hpc_a100_mig.yaml \
            --max_length 2048 \
            --epochs 1 \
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
    done
else
    echo "Unknown suite '${SUITE}'. Use 'wojood' or 'tydiqa'." >&2
    exit 1
fi

echo "=== Completed Decisive SNN Falsification Suite (${SUITE}, seed=${SEED}) ==="
