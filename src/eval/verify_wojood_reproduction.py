"""Wojood 1.1 Historical Reproduction Verification Gate (Checkpoint-Only).

Compares recomputed p=0.00 and p=0.20 Extended Test scores (from `robustness_curves.py`)
against the locked full-precision historical values in
`results/confirmatory_wojood_v2/final_test_statistical_analysis.json`.

Pre-specified tolerance: `max_abs_diff_pts <= 0.05` (allows minor FP16 GPU nondeterminism
while catching any pipeline/tokenization/noise/mask drift). Exits with code 2 if exceeded.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np

DEFAULT_TOLERANCE_PTS = 0.05
DEFAULT_ARMS = ("soft_carry", "hard_carry", "dual_gru_matched", "dual_lstm_matched", "linear_focal")
DEFAULT_SEEDS = (42, 102, 202)
DEFAULT_NOISE_SEEDS = ("301", "302", "303")


def _micro_f1_pct(tp: float, fp: float, fn: float) -> float:
    d = 2.0 * tp + fp + fn
    return (200.0 * tp / d) if d > 0.0 else 0.0


def verify_wojood_reproduction(
    historical_stats_json: Path,
    recomputed_curve_dir: Path,
    tolerance_pts: float = DEFAULT_TOLERANCE_PTS,
    arms: Sequence[str] = DEFAULT_ARMS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    output_json: Path | None = None,
) -> Dict[str, Any]:
    hist = json.loads(historical_stats_json.read_text(encoding="utf-8"))
    hist_ext = hist["arm_summaries"]["nested_f1"]["extended"]

    comparisons = []
    max_diff = 0.0
    passed = True

    for arm in arms:
        h_clean_seeds = hist_ext[arm]["clean_per_seed"]
        h_p20_seeds = hist_ext[arm]["noisy_p20_per_seed"]

        for s_idx, seed in enumerate(seeds):
            gz_path = recomputed_curve_dir / f"{arm}_seed{seed}_test_curve_counts.json.gz"
            with gzip.open(gz_path, "rt", encoding="utf-8") as gz:
                rec = json.load(gz)
            mask = np.asarray(rec["keep_mask_extended"], dtype=bool)

            c0 = rec["counts_by_p"]["0.00"]["0"]
            rec_clean = _micro_f1_pct(
                float(np.asarray(c0["tp"])[mask].sum()),
                float(np.asarray(c0["fp"])[mask].sum()),
                float(np.asarray(c0["fn"])[mask].sum()),
            )
            rec_p20_vals = []
            for ns in DEFAULT_NOISE_SEEDS:
                cn = rec["counts_by_p"]["0.20"][ns]
                rec_p20_vals.append(
                    _micro_f1_pct(
                        float(np.asarray(cn["tp"])[mask].sum()),
                        float(np.asarray(cn["fp"])[mask].sum()),
                        float(np.asarray(cn["fn"])[mask].sum()),
                    )
                )
            rec_p20 = float(np.mean(rec_p20_vals))

            diff_clean = abs(rec_clean - float(h_clean_seeds[s_idx]))
            diff_p20 = abs(rec_p20 - float(h_p20_seeds[s_idx]))
            max_diff = max(max_diff, diff_clean, diff_p20)
            ok = (diff_clean <= tolerance_pts) and (diff_p20 <= tolerance_pts)
            if not ok:
                passed = False
            comparisons.append(
                {
                    "arm": arm,
                    "seed": int(seed),
                    "hist_clean_ext": round(float(h_clean_seeds[s_idx]), 4),
                    "recomp_clean_ext": round(rec_clean, 4),
                    "abs_diff_clean_pts": round(diff_clean, 6),
                    "hist_p20_ext": round(float(h_p20_seeds[s_idx]), 4),
                    "recomp_p20_ext": round(rec_p20, 4),
                    "abs_diff_p20_pts": round(diff_p20, 6),
                    "within_tolerance": ok,
                }
            )

    report = {
        "analysis_type": "post_hoc_exploratory_reproduction_gate",
        "tolerance_pts": float(tolerance_pts),
        "max_observed_abs_diff_pts": round(max_diff, 6),
        "all_within_tolerance": passed,
        "per_checkpoint_comparisons": comparisons,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Historical Wojood 1.1 Reproduction Gate")
    parser.add_argument(
        "--historical_stats_json",
        type=str,
        default="results/confirmatory_wojood_v2/final_test_statistical_analysis.json",
    )
    parser.add_argument("--recomputed_curve_dir", type=str, default="results/robustness_curves_v1/wojood")
    parser.add_argument("--tolerance_pts", type=float, default=DEFAULT_TOLERANCE_PTS)
    parser.add_argument(
        "--output_json",
        type=str,
        default="results/robustness_curves_v1/wojood/wojood_reproduction_verification.json",
    )
    args = parser.parse_args()

    rep = verify_wojood_reproduction(
        historical_stats_json=Path(args.historical_stats_json),
        recomputed_curve_dir=Path(args.recomputed_curve_dir),
        tolerance_pts=args.tolerance_pts,
        output_json=Path(args.output_json),
    )
    print(
        f"Wojood Reproduction Gate | passed={rep['all_within_tolerance']} "
        f"| max_abs_diff={rep['max_observed_abs_diff_pts']:.6f} pts (tol={rep['tolerance_pts']} pts)"
    )
    if not rep["all_within_tolerance"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
