"""Extended Cross-Dataset Paired Statistical Analysis (5,000 Bootstrap Replicates).

Implements:
1. Paired Sentence Bootstrap (95% CI)
2. Hierarchical Multi-Bootstrap (crossed training seeds x noise seeds x sentences, 95% CI)
3. Equal-training-seed & noise-seed aggregation
4. Leave-One-Training-Seed-Out (LOSO) sensitivity analysis
5. Paired CIs for:
   - Pointwise F1 difference at any p (primary: hard_carry vs soft_carry at p=0.20)
   - Interaction(A, B, p) = [F1_A(p) - F1_B(p)] - [F1_A(0) - F1_B(0)]
   - Paired Degradation difference: D_A(p) - D_B(p) = -Interaction(A, B, p)
   - Robustness Curve Area differences: nAURC_A - nAURC_B and RelativeAURC_A - RelativeAURC_B
6. Strict unit-safe decision rules:
   - delta = 0.50 F1 percentage points applied ONLY to F1-point metrics (F1, Interaction, nAURC)
   - Dimensionless ratios (RelativeAURC) reported with CI vs 0.0 (never auto-thresholded by 0.50 pts).
7. Explicit separation of pre-registered primary comparison vs secondary comparisons (with Holm-Bonferroni).
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PRIMARY_PAIR = ("hard_carry", "soft_carry")
SECONDARY_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("soft_carry", "dual_gru_matched"),
    ("soft_carry", "dual_lstm_matched"),
    ("soft_carry", "linear_focal"),
    ("hard_carry", "dual_gru_matched"),
    ("hard_carry", "dual_lstm_matched"),
    ("hard_carry", "linear_focal"),
)
ALL_PAIRS = (PRIMARY_PAIR,) + SECONDARY_PAIRS


def _micro_f1_pct(tp: float, fp: float, fn: float) -> float:
    d = 2.0 * tp + fp + fn
    return (200.0 * tp / d) if d > 0.0 else 0.0


def classify_f1_delta(lo: float, hi: float, delta: float = 0.50) -> str:
    if lo > delta:
        return "A_SUPERIOR"
    if hi < -delta:
        return "B_SUPERIOR"
    if lo >= -delta and hi <= delta:
        return "PRACTICAL_EQUIVALENCE"
    return "INCONCLUSIVE"


def _two_sided_boot_p(samples: np.ndarray) -> float:
    p_pos = float(np.mean(samples >= 0.0))
    p_neg = float(np.mean(samples <= 0.0))
    return float(min(1.0, 2.0 * min(p_pos, p_neg)))


def holm_bonferroni_adjust(p_values: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values for multiple secondary comparisons."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - idx))
        running_max = max(running_max, adj)
        adjusted[k] = round(running_max, 6)
    return adjusted


def paired_curve_bootstrap(
    counts_a: Dict[int, Dict[str, Dict[str, Dict[str, Any]]]],
    counts_b: Dict[int, Dict[str, Dict[str, Dict[str, Any]]]],
    seeds: Sequence[int],
    noise_levels: Sequence[float],
    noise_seeds: Sequence[int],
    keep_mask: np.ndarray,
    primary_p: float = 0.20,
    n_bootstrap: int = 5000,
    delta_margin_pts: float = 0.50,
    rng_seed: int = 42,
) -> Dict[str, Any]:
    """Full crossed paired bootstrap across training seeds x noise seeds x sentences x noise levels."""
    idx = np.where(keep_mask)[0]
    m_len = len(idx)
    n_s = len(seeds)
    n_k = len(noise_seeds)
    p_sorted = sorted(float(p) for p in noise_levels)
    p_keys = [f"{p:.2f}" for p in p_sorted]
    n_p = len(p_sorted)
    p_arr = np.asarray(p_sorted, dtype=np.float64)
    p_span = float(p_arr[-1] - p_arr[0]) if n_p >= 2 else 1.0
    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))

    # Explicit seed completeness & sentence-ID pairing verification
    ref_sids: Optional[List[str]] = None
    for s in seeds:
        if s not in counts_a or s not in counts_b:
            raise ValueError(f"Missing required training seed {s} in counts_a or counts_b.")
        for pi, pk in enumerate(p_keys):
            if pk not in counts_a[s] or pk not in counts_b[s]:
                raise ValueError(f"Missing noise level '{pk}' for seed {s}.")
            req_nks = ["0"] if p_sorted[pi] == 0.0 else [str(int(ns)) for ns in noise_seeds]
            for nk in req_nks:
                if nk not in counts_a[s][pk] or nk not in counts_b[s][pk]:
                    raise ValueError(f"Missing noise seed '{nk}' at p={pk} for training seed {s}.")
                ca, cb = counts_a[s][pk][nk], counts_b[s][pk][nk]
                if "sentence_ids" in ca or "sentence_ids" in cb:
                    sa, sb = ca.get("sentence_ids"), cb.get("sentence_ids")
                    if sa is None or sb is None or sa != sb:
                        raise ValueError(f"Misaligned sentence_ids between models at seed={s}, p={pk}, ns={nk}.")
                    if ref_sids is None:
                        ref_sids = list(sa)
                    elif sa != ref_sids:
                        raise ValueError(f"Sentence ordering drift detected at seed={s}, p={pk}, ns={nk}.")

    # Build clean tensors [S, M] (evaluated ONCE per seed, never treated as K independent noise draws!)
    # and noisy tensors [S, P, K, M]
    ta = np.zeros((n_s, n_p, n_k, m_len), dtype=np.float64)
    fa = np.zeros_like(ta)
    na = np.zeros_like(ta)
    tb = np.zeros_like(ta)
    fb = np.zeros_like(ta)
    nb = np.zeros_like(ta)

    for si, s in enumerate(seeds):
        for pi, pk in enumerate(p_keys):
            for ki, ns in enumerate(noise_seeds):
                nk = "0" if p_sorted[pi] == 0.0 else str(int(ns))
                ca = counts_a[s][pk][nk]
                cb = counts_b[s][pk][nk]
                ta[si, pi, ki] = np.asarray(ca["tp"], dtype=np.float64)[idx]
                fa[si, pi, ki] = np.asarray(ca["fp"], dtype=np.float64)[idx]
                na[si, pi, ki] = np.asarray(ca["fn"], dtype=np.float64)[idx]
                tb[si, pi, ki] = np.asarray(cb["tp"], dtype=np.float64)[idx]
                fb[si, pi, ki] = np.asarray(cb["fp"], dtype=np.float64)[idx]
                nb[si, pi, ki] = np.asarray(cb["fn"], dtype=np.float64)[idx]

    # Pointwise observed F1s [S, P, K]
    f1a = np.zeros((n_s, n_p, n_k), dtype=np.float64)
    f1b = np.zeros((n_s, n_p, n_k), dtype=np.float64)
    for si in range(n_s):
        for pi in range(n_p):
            for ki in range(n_k):
                f1a[si, pi, ki] = _micro_f1_pct(ta[si, pi, ki].sum(), fa[si, pi, ki].sum(), na[si, pi, ki].sum())
                f1b[si, pi, ki] = _micro_f1_pct(tb[si, pi, ki].sum(), fb[si, pi, ki].sum(), nb[si, pi, ki].sum())

    p_primary_idx = p_keys.index(f"{primary_p:.2f}") if f"{primary_p:.2f}" in p_keys else n_p - 1

    # Equal-seed observed metrics
    per_seed_delta_p = [float(np.mean(f1a[si, p_primary_idx] - f1b[si, p_primary_idx])) for si in range(n_s)]
    per_seed_clean_delta = [float(np.mean(f1a[si, 0] - f1b[si, 0])) for si in range(n_s)]
    per_seed_inter = [per_seed_delta_p[si] - per_seed_clean_delta[si] for si in range(n_s)]

    per_seed_naurc_diff = []
    per_seed_relaurc_diff = []
    for si in range(n_s):
        ca_curve = f1a[si].mean(axis=1)
        cb_curve = f1b[si].mean(axis=1)
        na_val = float(_trapz(ca_curve, p_arr)) / p_span
        nb_val = float(_trapz(cb_curve, p_arr)) / p_span
        per_seed_naurc_diff.append(na_val - nb_val)
        ra = (ca_curve / ca_curve[0]) if ca_curve[0] > 0 else np.zeros_like(ca_curve)
        rb = (cb_curve / cb_curve[0]) if cb_curve[0] > 0 else np.zeros_like(cb_curve)
        per_seed_relaurc_diff.append(float(_trapz(ra, p_arr) - _trapz(rb, p_arr)) / p_span)

    loso = {}
    if n_s > 1:
        for drop_i, s in enumerate(seeds):
            rem = [per_seed_delta_p[j] for j in range(n_s) if j != drop_i]
            loso[f"drop_seed_{s}"] = round(float(np.mean(rem)), 4)

    # Bootstrap replicates
    rng = np.random.default_rng(rng_seed)
    sent_p_boot = np.empty(n_bootstrap, dtype=np.float64)
    hier_p_boot = np.empty(n_bootstrap, dtype=np.float64)
    hier_inter_boot = np.empty(n_bootstrap, dtype=np.float64)
    hier_naurc_boot = np.empty(n_bootstrap, dtype=np.float64)
    hier_relaurc_boot = np.empty(n_bootstrap, dtype=np.float64)

    for bi in range(n_bootstrap):
        s_idx = rng.integers(0, m_len, size=m_len)
        sd_draw = rng.integers(0, n_s, size=n_s)
        ns_draw = rng.integers(0, n_k, size=n_k)

        # Sum over sampled sentences for all [S, P, K] in one vectorized step
        ta_s = ta[:, :, :, s_idx].sum(axis=3)
        fa_s = fa[:, :, :, s_idx].sum(axis=3)
        na_s = na[:, :, :, s_idx].sum(axis=3)
        tb_s = tb[:, :, :, s_idx].sum(axis=3)
        fb_s = fb[:, :, :, s_idx].sum(axis=3)
        nb_s = nb[:, :, :, s_idx].sum(axis=3)

        da_s = 2.0 * ta_s + fa_s + na_s
        db_s = 2.0 * tb_s + fb_s + nb_s
        fa_f1 = np.where(da_s > 0.0, 200.0 * ta_s / np.maximum(da_s, 1e-12), 0.0)
        fb_f1 = np.where(db_s > 0.0, 200.0 * tb_s / np.maximum(db_s, 1e-12), 0.0)

        sent_p_boot[bi] = float(np.mean(fa_f1[:, p_primary_idx, :] - fb_f1[:, p_primary_idx, :]))

        h_fa = fa_f1[sd_draw][:, :, ns_draw]  # [n_s, n_p, n_k]
        h_fb = fb_f1[sd_draw][:, :, ns_draw]
        hier_p_boot[bi] = float(np.mean(h_fa[:, p_primary_idx, :] - h_fb[:, p_primary_idx, :]))
        hier_inter_boot[bi] = hier_p_boot[bi] - float(np.mean(h_fa[:, 0, :] - h_fb[:, 0, :]))

        c_a = h_fa.mean(axis=(0, 2))
        c_b = h_fb.mean(axis=(0, 2))
        hier_naurc_boot[bi] = float(_trapz(c_a - c_b, p_arr)) / p_span
        ra_b = (c_a / c_a[0]) if c_a[0] > 0 else np.zeros_like(c_a)
        rb_b = (c_b / c_b[0]) if c_b[0] > 0 else np.zeros_like(c_b)
        hier_relaurc_boot[bi] = float(_trapz(ra_b - rb_b, p_arr)) / p_span

    slo, shi = np.percentile(sent_p_boot, [2.5, 97.5])
    hlo, hhi = np.percentile(hier_p_boot, [2.5, 97.5])
    ilo, ihi = np.percentile(hier_inter_boot, [2.5, 97.5])
    nlo, nhi = np.percentile(hier_naurc_boot, [2.5, 97.5])
    rlo, rhi = np.percentile(hier_relaurc_boot, [2.5, 97.5])

    return {
        "n_sentences": m_len,
        "primary_p": primary_p,
        "obs_delta_p_pts": round(float(np.mean(per_seed_delta_p)), 4),
        "per_seed_delta_p_pts": [round(x, 4) for x in per_seed_delta_p],
        "loso_sensitivity_pts": loso,
        "sentence_ci_p_pts": [round(float(slo), 4), round(float(shi), 4)],
        "sentence_verdict": classify_f1_delta(float(slo), float(shi), delta_margin_pts),
        "hierarchical_ci_p_pts": [round(float(hlo), 4), round(float(hhi), 4)],
        "hierarchical_verdict": classify_f1_delta(float(hlo), float(hhi), delta_margin_pts),
        "hierarchical_boot_p_value": round(_two_sided_boot_p(hier_p_boot), 6),
        "obs_interaction_pts": round(float(np.mean(per_seed_inter)), 4),
        "hierarchical_ci_interaction_pts": [round(float(ilo), 4), round(float(ihi), 4)],
        "obs_degradation_diff_pts": round(-float(np.mean(per_seed_inter)), 4),
        "obs_naurc_diff_pts": round(float(np.mean(per_seed_naurc_diff)), 4),
        "hierarchical_ci_naurc_diff_pts": [round(float(nlo), 4), round(float(nhi), 4)],
        "naurc_verdict": classify_f1_delta(float(nlo), float(nhi), delta_margin_pts),
        "obs_relative_aurc_diff": round(float(np.mean(per_seed_relaurc_diff)), 6),
        "hierarchical_ci_relative_aurc_diff": [round(float(rlo), 6), round(float(rhi), 6)],
        "relative_aurc_unit_note": "Dimensionless ratio; 0.50 F1-pt threshold NOT applied.",
    }


def analyze_curve_directory(
    curve_dir: Path,
    split: str = "test",
    seeds: Sequence[int] = (42, 102, 202),
    noise_levels: Sequence[float] = (0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
    noise_seeds: Sequence[int] = (301, 302, 303),
    n_bootstrap: int = 5000,
    delta_margin_pts: float = 0.50,
    output_json: Optional[Path] = None,
) -> Dict[str, Any]:
    arms = ("hard_carry", "soft_carry", "dual_gru_matched", "dual_lstm_matched", "linear_focal")
    loaded: Dict[str, Dict[int, Dict[str, Any]]] = {}
    ref_payload = None
    for arm in arms:
        loaded[arm] = {}
        for s in seeds:
            p = curve_dir / f"{arm}_seed{s}_{split}_curve_counts.json.gz"
            with gzip.open(p, "rt", encoding="utf-8") as gz:
                obj = json.load(gz)
            loaded[arm][s] = obj["counts_by_p"]
            if ref_payload is None:
                ref_payload = obj

    assert ref_payload is not None
    n_total = len(ref_payload["keep_mask_extended"])
    masks = {
        "official": np.ones(n_total, dtype=bool),
        "conservative": np.asarray(ref_payload["keep_mask_conservative"], dtype=bool),
        "extended": np.asarray(ref_payload["keep_mask_extended"], dtype=bool),
    }

    report: Dict[str, Any] = {
        "dataset": ref_payload["dataset"],
        "analysis_type": ref_payload["analysis_type"],
        "split": split,
        "n_bootstrap": int(n_bootstrap),
        "delta_margin_pts": float(delta_margin_pts),
        "three_seed_inference_caveat": (
            "With only 3 training seeds, hierarchical multi-bootstrap CIs are necessarily wide; "
            "INCONCLUSIVE results do NOT prove practical equivalence or absence of effect."
        ),
        "multiplicity_and_pvalue_documentation": {
            "primary_hypothesis": "hard_carry vs soft_carry at p=0.20 (unadjusted 95% CI vs delta=0.50 pts)",
            "secondary_comparison_family": "6 pairwise comparisons per dataset (soft/hard vs GRU, LSTM, Linear-Focal)",
            "superiority_null_for_pvalues": "H0: delta = 0.0 (two-sided); practical superiority uses CI > +0.50 pts",
            "pvalue_method": "Approximate bootstrap-percentile inversion indicator (exploratory; not an exact parametric p-value)",
            "confidence_intervals": "Unadjusted 95% percentile CIs; Holm-Bonferroni applied ONLY to secondary exploratory p-values within each dataset",
            "cross_dataset_multiplicity": "Reported independently per dataset without cross-dataset p-value pooling",
        },
        "comparisons_by_policy": {},
    }

    for pol, mask in masks.items():
        pol_res: Dict[str, Any] = {}
        sec_pvals: Dict[str, float] = {}
        for a, b in ALL_PAIRS:
            pk = f"{a}_vs_{b}"
            r = paired_curve_bootstrap(
                loaded[a], loaded[b], seeds, noise_levels, noise_seeds, mask,
                primary_p=0.20, n_bootstrap=n_bootstrap, delta_margin_pts=delta_margin_pts,
            )
            r["comparison_tier"] = "primary_confirmatory" if (a, b) == PRIMARY_PAIR else "secondary_exploratory"
            pol_res[pk] = r
            if (a, b) != PRIMARY_PAIR:
                sec_pvals[pk] = r["hierarchical_boot_p_value"]
        adj = holm_bonferroni_adjust(sec_pvals)
        for pk, ap in adj.items():
            pol_res[pk]["holm_bonferroni_adjusted_p"] = ap
        report["comparisons_by_policy"][pol] = pol_res

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-Dataset Paired & Hierarchical Curve Statistical Analyzer")
    parser.add_argument("--curve_dir", type=str, required=True)
    parser.add_argument("--split", type=str, choices=["val", "test"], default="test")
    parser.add_argument("--n_bootstrap", type=int, default=5000)
    parser.add_argument("--delta_margin_pts", type=float, default=0.50)
    parser.add_argument("--output_json", type=str, required=True)
    args = parser.parse_args()

    rep = analyze_curve_directory(
        curve_dir=Path(args.curve_dir),
        split=args.split,
        n_bootstrap=args.n_bootstrap,
        delta_margin_pts=args.delta_margin_pts,
        output_json=Path(args.output_json),
    )
    print(f"=== CROSS-DATASET STATS [{rep['dataset']}] ({args.split}, B={args.n_bootstrap}) ===")
    for pk, r in rep["comparisons_by_policy"]["extended"].items():
        print(
            f"  {pk:32s} | p20={r['obs_delta_p_pts']:+6.2f} | hier={r['hierarchical_ci_p_pts']} ({r['hierarchical_verdict']}) "
            f"| nAURC={r['obs_naurc_diff_pts']:+6.2f} | inter={r['obs_interaction_pts']:+6.2f}"
        )


if __name__ == "__main__":
    main()
