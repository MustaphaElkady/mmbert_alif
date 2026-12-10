#!/bin/bash
#SBATCH --job-name=mmbert_wojood_s12
#SBATCH --partition=main
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/wojood_s12_%j.out
#SBATCH --error=logs/wojood_s12_%j.err

set -euo pipefail
mkdir -p logs results
cd ~/mmbert_alif
module load pytorch/2.3-cuda12.1
export PYTHONPATH="$HOME/mmbert_alif/.pydeps:${PYTHONPATH:-}"

SEED=${1:-42}
echo "=== Running Clean Stages 1 & 2 (Wojood 1.1 Nested NER) | Seed=${SEED} ==="

# 1. Stage 1 Dense Linear Baseline
python3 src/train_baseline.py \
    --task wojood_ner \
    --config configs/wojood_ner.yaml \
    --hardware_config configs/hpc_a100_mig.yaml \
    --seed "${SEED}" \
    --epochs 10 \
    --output_dir "results/hpc_wojood_linear_seed${SEED}"

# 2. Stage 2 Controls & Proposed Multi-ALIF (identical seed, splits, epochs, param-matched)
for HEAD in dual_gru multi_lif multi_alif; do
    echo "--- Training Stage 2 head=${HEAD} | seed=${SEED} ---"
    python3 src/train_stage2.py \
        --task wojood_ner \
        --head_type "${HEAD}" \
        --config configs/wojood_ner.yaml \
        --alif_config configs/stage2_alif.yaml \
        --hardware_config configs/hpc_a100_mig.yaml \
        --seed "${SEED}" \
        --epochs 10 \
        --output_dir "results/hpc_wojood_${HEAD}_seed${SEED}"
done

echo "=== Completed Wojood 1.1 Clean Comparison (Seed=${SEED}) ==="
