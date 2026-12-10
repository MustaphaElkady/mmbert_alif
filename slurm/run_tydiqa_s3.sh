#!/bin/bash
#SBATCH --job-name=mmbert_tydiqa_s3
#SBATCH --partition=main
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=18:00:00
#SBATCH --output=logs/tydiqa_s3_%j.out
#SBATCH --error=logs/tydiqa_s3_%j.err

set -euo pipefail
mkdir -p logs results
cd ~/mmbert_alif
module load pytorch/2.3-cuda12.1
export PYTHONPATH="$HOME/mmbert_alif/.pydeps:${PYTHONPATH:-}"

ROUTER=${1:-bi_alif}   # Usage: sbatch slurm/run_tydiqa_s3.sh {none|topk_mlp|bi_gru|bi_lif|bi_alif}
SEED=${2:-42}

echo "=== Running Clean Stage 3 (Span-Only TyDi QA Arabic, Detached Carry-Over) | router=${ROUTER} | seed=${SEED} ==="

# 1. True Dense vs Routed Efficiency Profile on A100 MIG (Median & P95 ms/doc)
python3 src/metrics/efficiency_profiler.py \
    --router_type "${ROUTER}" \
    --seq_lengths 512 1024 2048 4096 \
    --taus 0.4 0.6 0.8 1.0 \
    --output_json "results/hpc_efficiency_${ROUTER}.json"

# 2. Clean 3-Epoch Training with Exact Context Budget & YES/NO Exclusion
python3 src/train_stage3.py \
    --task tydiqa_ar \
    --router_type "${ROUTER}" \
    --head_type linear \
    --target_tau 0.6 \
    --split_layer 11 \
    --config configs/tydiqa_ar.yaml \
    --hardware_config configs/hpc_a100_mig.yaml \
    --max_length 2048 \
    --epochs 3 \
    --seed "${SEED}" \
    --save_steps 250 \
    --resume_from auto \
    --output_dir "results/hpc_tydiqa_${ROUTER}_tau0p6_seed${SEED}"

echo "=== Completed Stage 3 Clean Run (router=${ROUTER}, seed=${SEED}) ==="
