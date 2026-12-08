# Stage 4: Full Integration, Multi-Seed Evaluation, Arabic Robustness & Thesis Artifacts

Stage 4 unifies **Stage 1 (Dense `mmBERT-base`)**, **Stage 2 (`Multi-Timescale ALIF` Boundary Head)**, and **Stage 3 (`Bi-ALIF` / `Bi-LIF` Mid-Network Token Router)** into a single reproducible evaluation and publication pipeline.

## Key Modules
- [configs/stage4_full.yaml](configs/stage4_full.yaml): Unified configuration for all 5 ablation variants (+ `hybrid_bilif_alif`), 5 seeds, 10,000-iteration bootstrap, ECE bins, and Arabic noise levels.
- [src/models/mmbert_alif_full.py](src/models/mmbert_alif_full.py): Factory `build_stage4_model(...)` supporting:
  1. `dense_linear` (`mmBERT-base` baseline)
  2. `topk_mlp_router` (parameter-matched continuous router control)
  3. `dense_dual_gru` (parameter-matched continuous boundary head control)
  4. `lif_static_full` (`gamma=0` frozen static-threshold ablation)
  5. `alif_full` (proposed `Bi-ALIF Router` + `Multi-Timescale ALIF Head`)
  6. `hybrid_bilif_alif` (data-driven hybrid: `Bi-LIF` span-preserving router + `Multi-ALIF` boundary head)
- [src/eval/stat_tests.py](src/eval/stat_tests.py): Multi-seed `mean ± std`, vectorized 10,000-iteration **Paired Bootstrap Resampling** (95% CI + p-values), and **Wilcoxon Signed-Rank tests**.
- [src/eval/run_multiseed.py](src/eval/run_multiseed.py): Kaggle-resume-safe multi-seed orchestrator with per-example `.jsonl` prediction export and HF Hub auto-backup (`mustaphaelkady/mmbert-alif-checkpoints-public`).
- [src/eval/arabic_robustness.py](src/eval/arabic_robustness.py): Expected Calibration Error (ECE), reliability diagram bins, and controlled Arabic orthographic noise benchmark (`p ∈ {0.0, 0.05, 0.10, 0.20}`).
- [src/viz/thesis_plots.py](src/viz/thesis_plots.py): Publication-ready Matplotlib/RTL-HTML plots (`pareto_frontier.png`, `arabic_spike_heatmap.png/.html`, `calibration_and_robustness.png`) and `booktabs` LaTeX tables (`outputs/thesis_artifacts/tables/*.tex`).
- [notebooks/stage4_full_evaluation.ipynb](notebooks/stage4_full_evaluation.ipynb): End-to-end Kaggle Master Notebook that runs evaluations, builds all figures/tables, and packages `thesis_results_bundle.zip`.

## Quick Commands
```bash
# Run all Stage 1-4 unit tests
pytest -v

# Generate thesis plots & LaTeX tables from pulled results/ JSONs
python src/viz/thesis_plots.py --results_dir results --output_dir outputs/thesis_artifacts

# Fast dry-run of multi-seed Stage 4 orchestrator
python src/eval/run_multiseed.py --task wojood_ner --variants dense_linear alif_full --seeds 42 --dry_run --tiny_dummy_model
```
