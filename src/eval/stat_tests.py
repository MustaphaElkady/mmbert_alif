"""Statistical significance testing for Stage 4 thesis evaluation.

Implements:
- Multi-seed mean ± std aggregation
- Vectorized Paired Bootstrap Resampling (10,000 iterations, 95% CI, p-value)
- Wilcoxon Signed-Rank Test (SciPy with pure-NumPy normal-approximation fallback)
- Per-example `.jsonl` prediction alignment & batch comparison reports
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def summarize_seeds(values: Sequence[float]) -> Dict[str, float]:
    """Compute mean, sample std (ddof=1 when n>1), min, max, and count across seeds."""
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": std,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def paired_bootstrap_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_resamples: int = 10000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap test of H0: mean(A - B) = 0 (positive delta means A > B).

    Uses vectorized batched sampling so 10,000 iterations finish in < 0.3s.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError(f"Expected non-empty 1D arrays of matching shape, got {a.shape} vs {b.shape}.")

    diffs = a - b
    n = diffs.size
    observed_delta = float(np.mean(diffs))

    rng = np.random.default_rng(seed)
    boot_deltas = np.empty(n_resamples, dtype=np.float64)
    # Chunked vectorization keeps peak RAM tiny even for n=10000, n_resamples=10000
    chunk = 500
    for start in range(0, n_resamples, chunk):
        end = min(n_resamples, start + chunk)
        idx = rng.integers(0, n, size=(end - start, n))
        boot_deltas[start:end] = diffs[idx].mean(axis=1)

    alpha = 1.0 - confidence_level
    ci_low = float(np.quantile(boot_deltas, alpha / 2.0))
    ci_high = float(np.quantile(boot_deltas, 1.0 - alpha / 2.0))

    # Centered bootstrap distribution for two-sided p-value (Efron & Tibshirani)
    centered = boot_deltas - observed_delta
    p_two_sided = float((np.sum(np.abs(centered) >= abs(observed_delta)) + 1.0) / (n_resamples + 1.0))
    # One-sided p-value for H1: A > B
    p_one_sided_a_gt_b = float((np.sum(boot_deltas <= 0.0) + 1.0) / (n_resamples + 1.0))

    return {
        "n_examples": int(n),
        "n_resamples": int(n_resamples),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "observed_delta": observed_delta,
        "ci_level": float(confidence_level),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value_two_sided": p_two_sided,
        "p_value_one_sided": p_one_sided_a_gt_b,
        "significant_0p05": bool(p_two_sided < 0.05),
        "significant_0p01": bool(p_two_sided < 0.01),
    }


def _micro_f1_from_sums(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    denom = 2.0 * tp + fp + fn
    return np.where(denom > 0.0, (2.0 * tp) / np.maximum(denom, 1e-12), 1.0)


def classify_equivalence_verdict(
    ci_low: float,
    ci_high: float,
    practical_margin: float = 0.005,
) -> str:
    """Pre-registered decision rule on [0, 1] F1 scale (delta = 0.005 == 0.50 F1 points).

    - `A_ADVANTAGE`:           ci_low > +delta   (clear practical advantage for arm A)
    - `PRACTICAL_EQUIVALENCE`: -delta <= ci_low and ci_high <= +delta
    - `B_ADVANTAGE`:           ci_high < -delta  (clear practical advantage for arm B)
    - `NO_A_ADVANTAGE_BOUND`:  ci_high < +delta  (rules out >= +delta advantage for A, though CI crosses -delta)
    - `INCONCLUSIVE`:          CI spans >= +delta or too wide to classify
    """
    d = abs(float(practical_margin))
    if ci_low > d:
        return "A_ADVANTAGE"
    if ci_high < -d:
        return "B_ADVANTAGE"
    if ci_low >= -d and ci_high <= d:
        return "PRACTICAL_EQUIVALENCE"
    if ci_high < d:
        return "NO_A_ADVANTAGE_BOUND"
    return "INCONCLUSIVE"


def paired_micro_f1_bootstrap(
    tp_a: Sequence[float],
    fp_a: Sequence[float],
    fn_a: Sequence[float],
    tp_b: Sequence[float],
    fp_b: Sequence[float],
    fn_b: Sequence[float],
    n_resamples: int = 10000,
    confidence_level: float = 0.95,
    practical_margin: float = 0.005,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired Micro-F1 Bootstrap over per-sentence/per-document (TP, FP, FN) count arrays.

    Resamples paired units with replacement, sums (TP, FP, FN) inside each resample,
    and computes exact Micro-F1 difference `F1(A) - F1(B)` (NOT sentence-level mean F1!).
    """
    tpa = np.asarray(tp_a, dtype=np.float64)
    fpa = np.asarray(fp_a, dtype=np.float64)
    fna = np.asarray(fn_a, dtype=np.float64)
    tpb = np.asarray(tp_b, dtype=np.float64)
    fpb = np.asarray(fp_b, dtype=np.float64)
    fnb = np.asarray(fn_b, dtype=np.float64)

    n = tpa.size
    if n == 0 or not all(arr.shape == (n,) for arr in (fpa, fna, tpb, fpb, fnb)):
        raise ValueError("All (tp, fp, fn) arrays must be non-empty 1D arrays of identical length.")

    obs_f1_a = float(_micro_f1_from_sums(np.array(tpa.sum()), np.array(fpa.sum()), np.array(fna.sum())))
    obs_f1_b = float(_micro_f1_from_sums(np.array(tpb.sum()), np.array(fpb.sum()), np.array(fnb.sum())))
    obs_delta = obs_f1_a - obs_f1_b

    rng = np.random.default_rng(seed)
    boot_deltas = np.empty(n_resamples, dtype=np.float64)
    chunk = 500
    for start in range(0, n_resamples, chunk):
        end = min(n_resamples, start + chunk)
        idx = rng.integers(0, n, size=(end - start, n))
        f1_a = _micro_f1_from_sums(tpa[idx].sum(axis=1), fpa[idx].sum(axis=1), fna[idx].sum(axis=1))
        f1_b = _micro_f1_from_sums(tpb[idx].sum(axis=1), fpb[idx].sum(axis=1), fnb[idx].sum(axis=1))
        boot_deltas[start:end] = f1_a - f1_b

    alpha = 1.0 - confidence_level
    ci_low = float(np.quantile(boot_deltas, alpha / 2.0))
    ci_high = float(np.quantile(boot_deltas, 1.0 - alpha / 2.0))
    centered = boot_deltas - obs_delta
    p_two_sided = float((np.sum(np.abs(centered) >= abs(obs_delta)) + 1.0) / (n_resamples + 1.0))

    return {
        "metric": "micro_f1",
        "n_units": int(n),
        "n_resamples": int(n_resamples),
        "micro_f1_a": obs_f1_a,
        "micro_f1_b": obs_f1_b,
        "observed_delta": obs_delta,
        "observed_delta_pts": obs_delta * 100.0,
        "ci_level": float(confidence_level),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_low_pts": ci_low * 100.0,
        "ci_high_pts": ci_high * 100.0,
        "practical_margin": float(practical_margin),
        "practical_margin_pts": float(practical_margin) * 100.0,
        "p_value_two_sided": p_two_sided,
        "verdict": classify_equivalence_verdict(ci_low, ci_high, practical_margin=practical_margin),
    }


def paired_micro_f1_interaction_bootstrap(
    counts_a_noisy: Tuple[Sequence[float], Sequence[float], Sequence[float]],
    counts_b_noisy: Tuple[Sequence[float], Sequence[float], Sequence[float]],
    counts_a_clean: Tuple[Sequence[float], Sequence[float], Sequence[float]],
    counts_b_clean: Tuple[Sequence[float], Sequence[float], Sequence[float]],
    n_resamples: int = 10000,
    confidence_level: float = 0.95,
    practical_margin: float = 0.005,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap for the noise-robustness interaction D = Delta_noisy - Delta_clean.

    Resamples the EXACT SAME sentence indices simultaneously across clean and noisy sets
    so clean and noisy pairs stay strictly coupled (Page 12-13 of review).
    """
    an = tuple(np.asarray(x, dtype=np.float64) for x in counts_a_noisy)
    bn = tuple(np.asarray(x, dtype=np.float64) for x in counts_b_noisy)
    ac = tuple(np.asarray(x, dtype=np.float64) for x in counts_a_clean)
    bc = tuple(np.asarray(x, dtype=np.float64) for x in counts_b_clean)
    n = an[0].size
    if n == 0 or not all(arr.shape == (n,) for grp in (an, bn, ac, bc) for arr in grp):
        raise ValueError("All clean/noisy (tp, fp, fn) arrays must share identical non-empty shape.")

    obs_dn = float(_micro_f1_from_sums(an[0].sum(), an[1].sum(), an[2].sum()) - _micro_f1_from_sums(bn[0].sum(), bn[1].sum(), bn[2].sum()))
    obs_dc = float(_micro_f1_from_sums(ac[0].sum(), ac[1].sum(), ac[2].sum()) - _micro_f1_from_sums(bc[0].sum(), bc[1].sum(), bc[2].sum()))
    obs_D = obs_dn - obs_dc

    rng = np.random.default_rng(seed)
    boot_D = np.empty(n_resamples, dtype=np.float64)
    chunk = 500
    for start in range(0, n_resamples, chunk):
        end = min(n_resamples, start + chunk)
        idx = rng.integers(0, n, size=(end - start, n))
        dn = (
            _micro_f1_from_sums(an[0][idx].sum(axis=1), an[1][idx].sum(axis=1), an[2][idx].sum(axis=1))
            - _micro_f1_from_sums(bn[0][idx].sum(axis=1), bn[1][idx].sum(axis=1), bn[2][idx].sum(axis=1))
        )
        dc = (
            _micro_f1_from_sums(ac[0][idx].sum(axis=1), ac[1][idx].sum(axis=1), ac[2][idx].sum(axis=1))
            - _micro_f1_from_sums(bc[0][idx].sum(axis=1), bc[1][idx].sum(axis=1), bc[2][idx].sum(axis=1))
        )
        boot_D[start:end] = dn - dc

    alpha = 1.0 - confidence_level
    ci_low = float(np.quantile(boot_D, alpha / 2.0))
    ci_high = float(np.quantile(boot_D, 1.0 - alpha / 2.0))
    centered = boot_D - obs_D
    p_two_sided = float((np.sum(np.abs(centered) >= abs(obs_D)) + 1.0) / (n_resamples + 1.0))
    return {
        "metric": "micro_f1_interaction_D",
        "n_units": int(n),
        "n_resamples": int(n_resamples),
        "delta_noisy": obs_dn,
        "delta_clean": obs_dc,
        "observed_D": obs_D,
        "observed_D_pts": obs_D * 100.0,
        "ci_level": float(confidence_level),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_low_pts": ci_low * 100.0,
        "ci_high_pts": ci_high * 100.0,
        "practical_margin": float(practical_margin),
        "p_value_two_sided": p_two_sided,
        "verdict": classify_equivalence_verdict(ci_low, ci_high, practical_margin=practical_margin),
    }


def wilcoxon_signed_rank_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
) -> Dict[str, Any]:
    """Two-sided Wilcoxon Signed-Rank test on paired per-example scores (A - B)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError(f"Expected non-empty 1D arrays of matching shape, got {a.shape} vs {b.shape}.")

    diffs = a - b
    nonzero = diffs[np.abs(diffs) > 1e-12]
    if nonzero.size == 0:
        return {
            "n_examples": int(a.size),
            "n_nonzero": 0,
            "statistic": 0.0,
            "p_value": 1.0,
            "significant_0p05": False,
            "significant_0p01": False,
            "method": "identical",
        }

    try:
        from scipy.stats import wilcoxon

        res = wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox")
        stat = float(res.statistic)
        pval = float(res.pvalue)
        method = "scipy.stats.wilcoxon"
    except Exception:
        # Pure-NumPy normal approximation with tie-averaged ranks
        abs_d = np.abs(nonzero)
        order = np.argsort(abs_d)
        sorted_abs = abs_d[order]
        ranks = np.empty_like(sorted_abs)
        i = 0
        m = sorted_abs.size
        while i < m:
            j = i + 1
            while j < m and abs(sorted_abs[j] - sorted_abs[i]) <= 1e-12:
                j += 1
            avg_rank = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg_rank
            i = j

        w_plus = float(np.sum(ranks[nonzero > 0]))
        w_minus = float(np.sum(ranks[nonzero < 0]))
        stat = min(w_plus, w_minus)
        mean_w = m * (m + 1) / 4.0
        var_w = m * (m + 1) * (2 * m + 1) / 24.0
        z = (abs(stat - mean_w) - 0.5) / math.sqrt(max(var_w, 1e-12))
        pval = float(math.erfc(max(z, 0.0) / math.sqrt(2.0)))
        method = "numpy_normal_approx"

    return {
        "n_examples": int(a.size),
        "n_nonzero": int(nonzero.size),
        "statistic": stat,
        "p_value": pval,
        "significant_0p05": bool(pval < 0.05),
        "significant_0p01": bool(pval < 0.01),
        "method": method,
    }


def load_per_example_scores(jsonl_path: Path, score_key: str = "f1") -> Dict[str, float]:
    """Load `{example_id: score}` mapping from a Stage 4 `.jsonl` predictions file."""
    scores: Dict[str, float] = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ex_id = str(row.get("id", idx))
            if score_key in row:
                scores[ex_id] = float(row[score_key])
            elif "score" in row:
                scores[ex_id] = float(row["score"])
            else:
                raise KeyError(f"Neither '{score_key}' nor 'score' found in {jsonl_path} line {idx + 1}.")
    return scores


def align_paired_scores(
    scores_a: Dict[str, float],
    scores_b: Dict[str, float],
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Align two `{example_id: score}` dicts on their sorted intersection of IDs."""
    common_ids = sorted(set(scores_a.keys()) & set(scores_b.keys()))
    if not common_ids:
        raise ValueError("No overlapping example IDs between prediction files.")
    arr_a = np.array([scores_a[k] for k in common_ids], dtype=np.float64)
    arr_b = np.array([scores_b[k] for k in common_ids], dtype=np.float64)
    return common_ids, arr_a, arr_b


def compare_prediction_files(
    target_name: str,
    target_jsonl: Path,
    baseline_files: Dict[str, Path],
    score_key: str = "f1",
    n_resamples: int = 10000,
    seed: int = 42,
    output_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run Paired Bootstrap (10,000 iters) + Wilcoxon comparing `target_name` vs all baselines."""
    target_scores = load_per_example_scores(target_jsonl, score_key=score_key)
    report: Dict[str, Any] = {
        "target": target_name,
        "score_key": score_key,
        "n_resamples": int(n_resamples),
        "comparisons": {},
    }

    for base_name, base_path in baseline_files.items():
        if not base_path.exists():
            continue
        base_scores = load_per_example_scores(base_path, score_key=score_key)
        _, arr_a, arr_b = align_paired_scores(target_scores, base_scores)
        boot = paired_bootstrap_test(arr_a, arr_b, n_resamples=n_resamples, seed=seed)
        wilc = wilcoxon_signed_rank_test(arr_a, arr_b)
        report["comparisons"][f"{target_name}_vs_{base_name}"] = {
            "baseline": base_name,
            "paired_bootstrap": boot,
            "wilcoxon": wilc,
        }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return report
