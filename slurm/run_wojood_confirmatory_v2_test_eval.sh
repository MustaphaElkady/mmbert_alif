#!/bin/bash
#SBATCH --job-name=wojood_v2_test
#SBATCH --partition=main
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/wojood_v2_test_%j.out
#SBATCH --error=logs/wojood_v2_test_%j.err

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

# One-shot locked TEST evaluation across all 15 confirmatory_wojood_v2 checkpoints (EVAL-ONLY, ZERO RETRAINING)
OUT_ROOT="results/confirmatory_wojood_v2"
ARMS=("hard_carry" "soft_carry" "dual_gru_matched" "dual_lstm_matched" "linear_focal")
SEEDS=(42 102 202)

echo "=== Wojood 1.1 Confirmatory v2 — LOCKED ONE-SHOT TEST EVALUATION (15 Checkpoints, Eval-Only) ==="
for SEED in "${SEEDS[@]}"; do
    for ARM in "${ARMS[@]}"; do
        CKPT_URI="hf://${HF_BACKUP_REPO}/confirmatory_wojood_v2/${ARM}_seed${SEED}/best_trainable_fp16.pt"
        echo "--- [Eval-Only Test] arm=${ARM} | seed=${SEED} | ckpt=${CKPT_URI} ---"
        python3 src/eval/wojood_confirmatory_ft.py \
            --arm "${ARM}" \
            --config configs/wojood_ner.yaml \
            --hardware_config configs/hpc_a100_mig.yaml \
            --model_name_or_path jhu-clsp/mmbert-base \
            --attn_implementation sdpa \
            --freeze_embeddings True \
            --gradient_checkpointing False \
            --fp16 True \
            --max_length 512 \
            --eval_batch_size 16 \
            --pred_threshold 0.5 \
            --seed "${SEED}" \
            --noise_prob 0.20 \
            --noise_seeds 301 302 303 \
            --dedup_train_against_val False \
            --open_test_set True \
            --eval_only_checkpoint "${CKPT_URI}" \
            --hf_backup_repo "${HF_BACKUP_REPO}" \
            --hf_stage_prefix confirmatory_wojood_v2 \
            --output_dir "${OUT_ROOT}"
    done
done

echo "=== Running Final Test Paired Micro-F1 Bootstrap + Hierarchical Multi-Bootstrap ==="
python3 src/eval/analyze_confirmatory_v2.py \
    --results_dir "${OUT_ROOT}" \
    --split test \
    --counts_filename paired_sentence_counts_eval_only.json.gz \
    --output_json "${OUT_ROOT}/final_test_statistical_analysis.json" \
    --n_bootstrap 2000 \
    --delta_margin_pts 0.50

echo "=== Completed Locked One-Shot Test Evaluation (15/15 Checkpoints) ==="
