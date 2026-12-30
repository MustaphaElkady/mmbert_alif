#!/bin/bash
#SBATCH --job-name=frag_diag_D
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/frag_diag_D_%j.out
#SBATCH --error=logs/frag_diag_D_%j.err

set -euo pipefail
mkdir -p logs results/wojood_fragmentation_diagnostics_v1
cd ~/mmbert_alif
module load pytorch/2.3-cuda12.1

export ALLOW_PROD_HF_UPLOAD=0
export MPLCONFIGDIR="/tmp/mpl_${USER}"
mkdir -p "${MPLCONFIGDIR}"

echo "=== Stage D: Paired/Hierarchical Statistical Aggregation, summary.csv & 10 Figures ==="
python3 src/eval/fragmentation_diagnostics/run_stage.py \
    --stage D \
    --n_bootstrap 2000 \
    --output_dir results/wojood_fragmentation_diagnostics_v1
echo "=== Stage D Completed ==="
