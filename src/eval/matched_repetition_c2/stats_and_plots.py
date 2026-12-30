"""Stage C2 — Paired Resistance Statistics (5,000 Bootstrap, Identical Indices), Summary CSV,
Scientific Audit Markdown, and 6 Publication-Quality Figures (PNG + PDF).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from src.eval.matched_repetition_c2 import (
    ALL_FIVE_ARMS,
    ALL_READOUTS,
    PRIMARY_CONDITION,
    PRIMARY_PAIR,
    PRIMARY_READOUT,
    SECONDARY_PAIRS,
)


def _micro_f1_pts(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> float:
    s_tp = float(tp.sum())
    denom = 2.0 * s_tp + float(fp.sum()) + float(fn.sum())
    return (200.0 * s_tp / denom) if denom > 0.0 else 0.0


def _holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    """Exact Holm-Bonferroni step-down adjusted p-values for multiple comparisons."""
    if not pvals:
        return {}
    m = len(pvals)
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    adj: Dict[str, float] = {}
    running_max = 0.0
    for i, (k, pv) in enumerate(ordered):
        cur = min(1.0, pv * float(m - i))
        running_max = max(running_max, cur)
        adj[k] = round(running_max, 6)
    return adj


def compute_resistance_statistics(
    paired_counts_all: Dict[str, Dict[str, Dict[str, Dict[str, Sequence[int]]]]],
    *,
    conditions: Sequence[str] = ("D1_k2", "D1_k3", "D1_k4", "D1_hetero"),
    n_bootstrap: int = 5000,
    rng_seed: int = 2026,
) -> Dict[str, Any]:
    """Compute paired resistance comparisons using IDENTICAL bootstrap resampling indices across all models.

    Structure of `paired_counts_all`:
        paired_counts_all[arm][condition][readout] -> {"sentence_ids": [...], "tp": [...], "fp": [...], "fn": [...]}

    Computes:
      Delta_resistance(model, cond) = F1(model, cond) - F1(model, D0)
      Resistance_diff(A, B, cond)   = Delta_resistance(A, cond) - Delta_resistance(B, cond)
    """
    available_arms = [a for a in ALL_FIVE_ARMS if a in paired_counts_all]
    if not available_arms:
        raise ValueError("No arms found in paired_counts_all.")

    # Verify identical sentence_ids across every arm & condition
    ref_arm = available_arms[0]
    ref_sids = list(paired_counts_all[ref_arm]["D0"][PRIMARY_READOUT]["sentence_ids"])
    n = len(ref_sids)
    for arm in available_arms:
        for cond in ("D0", *conditions):
            if cond not in paired_counts_all[arm]:
                continue
            sids = list(paired_counts_all[arm][cond][PRIMARY_READOUT]["sentence_ids"])
            if sids != ref_sids:
                raise ValueError(f"Misaligned sentence_ids in {arm}/{cond}.")

    # Generate ONE shared resampling index matrix for exact cross-model pairing
    rng = np.random.default_rng(rng_seed)
    boot_indices = rng.integers(0, n, size=(n_bootstrap, n))

    # Pre-convert counts to numpy arrays for fast vectorized/looped bootstrap
    def _arr(arm: str, cond: str, readout: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = paired_counts_all[arm][cond][readout]
        return (
            np.asarray(c["tp"], dtype=np.float64),
            np.asarray(c["fp"], dtype=np.float64),
            np.asarray(c["fn"], dtype=np.float64),
        )

    def _boot_f1_vec(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
        # Chunked to bound RAM cleanly at (n_bootstrap, n)
        out = np.empty(n_bootstrap, dtype=np.float64)
        chunk = 500
        for s in range(0, n_bootstrap, chunk):
            e = min(n_bootstrap, s + chunk)
            idx = boot_indices[s:e]
            stp = tp[idx].sum(axis=1)
            sfp = fp[idx].sum(axis=1)
            sfn = fn[idx].sum(axis=1)
            denom = 2.0 * stp + sfp + sfn
            out[s:e] = np.where(denom > 0.0, 200.0 * stp / np.maximum(denom, 1e-12), 0.0)
        return out

    obs_f1: Dict[str, Dict[str, Dict[str, float]]] = {}
    boot_f1: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    per_model_resistance: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for arm in available_arms:
        obs_f1[arm] = {}
        boot_f1[arm] = {}
        per_model_resistance[arm] = {}
        for cond in ("D0", *conditions):
            if cond not in paired_counts_all[arm]:
                continue
            obs_f1[arm][cond] = {}
            boot_f1[arm][cond] = {}
            for r in ALL_READOUTS:
                tp, fp, fn = _arr(arm, cond, r)
                obs_f1[arm][cond][r] = _micro_f1_pts(tp, fp, fn)
                if r == PRIMARY_READOUT:
                    boot_f1[arm][cond][r] = _boot_f1_vec(tp, fp, fn)
        for cond in conditions:
            if cond not in obs_f1[arm]:
                continue
            d_obs = obs_f1[arm][cond][PRIMARY_READOUT] - obs_f1[arm]["D0"][PRIMARY_READOUT]
            d_boot = boot_f1[arm][cond][PRIMARY_READOUT] - boot_f1[arm]["D0"][PRIMARY_READOUT]
            per_model_resistance[arm][cond] = {
                "baseline_d0_f1_pts": round(obs_f1[arm]["D0"][PRIMARY_READOUT], 4),
                "cond_f1_pts": round(obs_f1[arm][cond][PRIMARY_READOUT], 4),
                "delta_resistance_pts": round(d_obs, 4),
                "delta_resistance_ci95_pts": [
                    round(float(np.percentile(d_boot, 2.5)), 4),
                    round(float(np.percentile(d_boot, 97.5)), 4),
                ],
            }

    def _pair_cmp(arm_a: str, arm_b: str, cond: str, tier: str) -> Dict[str, Any]:
        res_a_obs = obs_f1[arm_a][cond][PRIMARY_READOUT] - obs_f1[arm_a]["D0"][PRIMARY_READOUT]
        res_b_obs = obs_f1[arm_b][cond][PRIMARY_READOUT] - obs_f1[arm_b]["D0"][PRIMARY_READOUT]
        diff_obs = res_a_obs - res_b_obs

        res_a_boot = boot_f1[arm_a][cond][PRIMARY_READOUT] - boot_f1[arm_a]["D0"][PRIMARY_READOUT]
        res_b_boot = boot_f1[arm_b][cond][PRIMARY_READOUT] - boot_f1[arm_b]["D0"][PRIMARY_READOUT]
        diff_boot = res_a_boot - res_b_boot

        ci_lo = float(np.percentile(diff_boot, 2.5))
        ci_hi = float(np.percentile(diff_boot, 97.5))
        # Two-sided bootstrap p-value
        p_pos = float(np.mean(diff_boot >= 0.0))
        p_neg = float(np.mean(diff_boot <= 0.0))
        p_two = min(1.0, 2.0 * min(p_pos, p_neg))

        return {
            "tier": tier,
            "condition": cond,
            "readout": PRIMARY_READOUT,
            "arm_a": arm_a,
            "arm_b": arm_b,
            "baseline_diff_d0_pts": round(obs_f1[arm_a]["D0"][PRIMARY_READOUT] - obs_f1[arm_b]["D0"][PRIMARY_READOUT], 4),
            "absolute_cond_diff_pts": round(obs_f1[arm_a][cond][PRIMARY_READOUT] - obs_f1[arm_b][cond][PRIMARY_READOUT], 4),
            "resistance_a_pts": round(res_a_obs, 4),
            "resistance_b_pts": round(res_b_obs, 4),
            "resistance_diff_pts": round(diff_obs, 4),
            "resistance_diff_ci95_pts": [round(ci_lo, 4), round(ci_hi, 4)],
            "two_sided_bootstrap_p": round(p_two, 6),
            "ci95_excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
        }

    primary_comparison: Dict[str, Any] = {}
    if PRIMARY_PAIR[0] in available_arms and PRIMARY_PAIR[1] in available_arms and PRIMARY_CONDITION in obs_f1[PRIMARY_PAIR[0]]:
        primary_comparison = _pair_cmp(PRIMARY_PAIR[0], PRIMARY_PAIR[1], PRIMARY_CONDITION, "predeclared_primary")

    secondary_comparisons: Dict[str, Any] = {}
    raw_pvals: Dict[str, float] = {}
    for cond in conditions:
        for a, b in (PRIMARY_PAIR, *SECONDARY_PAIRS):
            if a not in available_arms or b not in available_arms:
                continue
            if cond not in obs_f1[a] or cond not in obs_f1[b]:
                continue
            if (a, b) == PRIMARY_PAIR and cond == PRIMARY_CONDITION:
                continue
            key = f"{cond}__{a}_vs_{b}"
            cmp_res = _pair_cmp(a, b, cond, "secondary_exploratory")
            secondary_comparisons[key] = cmp_res
            raw_pvals[key] = cmp_res["two_sided_bootstrap_p"]

    adj_p = _holm_bonferroni(raw_pvals)
    for k, ap in adj_p.items():
        secondary_comparisons[k]["holm_adjusted_p"] = ap

    return {
        "schema_version": "stage_c2_matched_repetition_stats_v1",
        "evidence_classification": "exploratory_validation_diagnostics (single seed unless replicated; NOT held-out test)",
        "n_sentences": int(n),
        "n_bootstrap": int(n_bootstrap),
        "rng_seed": int(rng_seed),
        "shared_resampling_indices_across_all_models": True,
        "predeclared_primary": {
            "pair": list(PRIMARY_PAIR),
            "condition": PRIMARY_CONDITION,
            "readout": PRIMARY_READOUT,
            "result": primary_comparison,
        },
        "per_model_resistance_endpoint": per_model_resistance,
        "secondary_exploratory_comparisons": secondary_comparisons,
        "multiple_comparison_method": "Holm-Bonferroni step-down across all secondary/exploratory comparisons",
        "limitation_note": (
            "The five models have independently fine-tuned mmBERT backbones; therefore, "
            "architecture-level resistance differences cannot by themselves establish pure "
            "causal superiority of discrete binary spikes over continuous recurrence."
        ),
    }


def write_summary_csv_figures_and_audit(
    out_dir: Path,
    results_json: Dict[str, Any],
    stats_json: Dict[str, Any],
) -> List[str]:
    """Generate `summary.csv`, 6 publication-quality PNG+PDF figures, and `scientific_audit.md`."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = results_json["runs"]
    rows: List[Dict[str, Any]] = []
    for arm, adata in sorted(runs.items()):
        d0_f1 = adata["conditions"]["D0"]["readouts"][PRIMARY_READOUT]["metrics"]["nested_micro_f1"] * 100.0
        for cond, cdata in adata["conditions"].items():
            ep = cdata["readouts"][PRIMARY_READOUT]
            m = ep["metrics"]
            f1_pts = m["nested_micro_f1"] * 100.0
            rows.append(
                {
                    "arm": arm,
                    "seed": adata["seed"],
                    "condition": cond,
                    "readout": PRIMARY_READOUT,
                    "nested_micro_f1": round(f1_pts, 4),
                    "delta_vs_d0_pts": round(f1_pts - d0_f1, 4),
                    "precision": round(m["nested_precision"] * 100.0, 4),
                    "recall": round(m["nested_recall"] * 100.0, 4),
                    "boundary_f1": round(m["boundary_f1"] * 100.0, 4),
                    "inner_entity_f1": round(m["inner_entity_f1"] * 100.0, 4),
                    "outer_entity_f1": round(m["outer_entity_f1"] * 100.0, 4),
                    "gold_inner_span_recall": round(m["gold_inner_span_recall"] * 100.0, 4),
                    "nested_structure_recall": round(m["nested_structure_recall"] * 100.0, 4),
                    "flip_rate_vs_d0": ep["prediction_flip_rate_vs_D0"],
                    "logit_l2_drift_vs_d0": ep["logit_l2_drift_vs_D0"],
                }
            )

    csv_path = out_dir / "summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []

    def _save(fig, stem: str) -> None:
        for ext in ("png", "pdf"):
            p = fig_dir / f"{stem}.{ext}"
            fig.savefig(p, dpi=200, bbox_inches="tight")
            generated.append(str(p))
        plt.close(fig)

    k_conds = ["D0", "D1_k2", "D1_k3", "D1_k4"]
    ks = [1, 2, 3, 4]

    # Fig 1: Repetition factor vs F1
    fig1, ax1 = plt.subplots(figsize=(7.2, 4.6))
    # Fig 2: Repetition factor vs F1 degradation (Delta_resistance)
    fig2, ax2 = plt.subplots(figsize=(7.2, 4.6))
    # Fig 3: Prediction stability (flip rate vs D0)
    fig3, ax3 = plt.subplots(figsize=(7.2, 4.6))
    # Fig 5: Inner entity recall under repetition
    fig5, ax5 = plt.subplots(figsize=(7.2, 4.6))

    for arm in [a for a in ALL_FIVE_ARMS if a in runs]:
        conds = runs[arm]["conditions"]
        present = [c for c in k_conds if c in conds]
        x_vals = [ks[k_conds.index(c)] for c in present]
        f1s = [conds[c]["readouts"][PRIMARY_READOUT]["metrics"]["nested_micro_f1"] * 100.0 for c in present]
        d0 = f1s[0]
        degs = [v - d0 for v in f1s]
        flips = [conds[c]["readouts"][PRIMARY_READOUT]["prediction_flip_rate_vs_D0"] * 100.0 for c in present]
        in_rec = [conds[c]["readouts"][PRIMARY_READOUT]["metrics"]["gold_inner_span_recall"] * 100.0 for c in present]

        ax1.plot(x_vals, f1s, marker="o", label=arm)
        ax2.plot(x_vals, degs, marker="s", label=arm)
        ax3.plot(x_vals, flips, marker="^", label=arm)
        ax5.plot(x_vals, in_rec, marker="d", label=arm)

    ax1.set_title("Repetition Factor k vs Nested Micro-F1 (Endpoint, Val)")
    ax1.set_xlabel("Repetition Factor k"); ax1.set_ylabel("Nested Micro-F1 (%)"); ax1.legend(fontsize=8); ax1.grid(alpha=0.3)
    _save(fig1, "fig01_repetition_factor_vs_f1")

    ax2.axhline(0.0, color="gray", linestyle="--")
    ax2.set_title("Repetition Factor k vs F1 Degradation (D1_k - D0, Endpoint)")
    ax2.set_xlabel("Repetition Factor k"); ax2.set_ylabel("Delta F1 (pts)"); ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
    _save(fig2, "fig02_repetition_factor_vs_degradation")

    ax3.set_title("Prediction Flip Rate vs D0 Across Architectures")
    ax3.set_xlabel("Repetition Factor k"); ax3.set_ylabel("Flip Rate (%)"); ax3.legend(fontsize=8); ax3.grid(alpha=0.3)
    _save(fig3, "fig03_prediction_stability_across_architectures")

    ax5.set_title("Gold Inner Span Recall Under Artificial Repetition")
    ax5.set_xlabel("Repetition Factor k"); ax5.set_ylabel("Gold Inner Span Recall (%)"); ax5.legend(fontsize=8); ax5.grid(alpha=0.3)
    _save(fig5, "fig05_inner_entity_recall_under_repetition")

    # Fig 4: Hard ALIF vs controls at k=4 with 95% CIs
    fig4, ax4 = plt.subplots(figsize=(7.5, 4.6))
    labels4, vals4, lo4, hi4 = [], [], [], []
    prim = stats_json["predeclared_primary"].get("result")
    if prim:
        labels4.append("Hard vs GRU\n(k=4, PRIMARY)")
        vals4.append(prim["resistance_diff_pts"])
        lo4.append(prim["resistance_diff_pts"] - prim["resistance_diff_ci95_pts"][0])
        hi4.append(prim["resistance_diff_ci95_pts"][1] - prim["resistance_diff_pts"])
    for key, v in sorted(stats_json["secondary_exploratory_comparisons"].items()):
        if key.startswith("D1_k4__hard_carry_vs_"):
            other = key.split("_vs_")[1]
            labels4.append(f"Hard vs {other}\n(k=4)")
            vals4.append(v["resistance_diff_pts"])
            lo4.append(v["resistance_diff_pts"] - v["resistance_diff_ci95_pts"][0])
            hi4.append(v["resistance_diff_ci95_pts"][1] - v["resistance_diff_pts"])
    if labels4:
        xi = np.arange(len(labels4))
        ax4.errorbar(xi, vals4, yerr=[lo4, hi4], fmt="o", capsize=5)
        ax4.axhline(0.0, color="gray", linestyle="--")
        ax4.set_xticks(xi); ax4.set_xticklabels(labels4, fontsize=8)
    ax4.set_title("Hard ALIF vs Controls — Resistance Difference (95% CI, n_boot=5000)")
    ax4.set_ylabel("Resistance Diff (pts)"); ax4.grid(alpha=0.3)
    _save(fig4, "fig04_hard_alif_vs_controls_ci")

    # Fig 6: Readout sensitivity at k=4 across architectures
    fig6, ax6 = plt.subplots(figsize=(8.0, 4.6))
    arms_p = [a for a in ALL_FIVE_ARMS if a in runs and "D1_k4" in runs[a]["conditions"]]
    if arms_p:
        xi = np.arange(len(arms_p))
        w_bar = 0.2
        for idx_r, r in enumerate(ALL_READOUTS):
            ys = [runs[a]["conditions"]["D1_k4"]["readouts"][r]["metrics"]["nested_micro_f1"] * 100.0 for a in arms_p]
            ax6.bar(xi + (idx_r - 1.5) * w_bar, ys, width=w_bar, label=r)
        ax6.set_xticks(xi); ax6.set_xticklabels(arms_p, rotation=12, fontsize=8)
        ax6.set_ylim(max(0.0, min(85.0, ax6.get_ylim()[0])), 94.0)
    ax6.set_title("Readout Sensitivity at D1_k4 Across All 5 Architectures")
    ax6.set_ylabel("Nested Micro-F1 (%)"); ax6.legend(fontsize=7); ax6.grid(axis="y", alpha=0.3)
    _save(fig6, "fig06_readout_sensitivity_across_architectures")

    # Scientific Audit Markdown
    audit_lines = [
        "# Stage C2 — Matched Recurrent Controls Scientific Audit",
        "",
        f"- **Evidence Classification:** `{stats_json['evidence_classification']}`",
        f"- **Bootstrap:** `{stats_json['n_bootstrap']}` paired sentence resamples (identical indices across all 5 models).",
        f"- **Predeclared Primary Comparison:** `{PRIMARY_PAIR[0]}` vs `{PRIMARY_PAIR[1]}` at `{PRIMARY_CONDITION}` using `{PRIMARY_READOUT}`.",
        "- **Key Fairness Guarantees:**",
        "  1. Identical sentence IDs, expansion plans (`D0`, `D1_k2`, `D1_k3`, `D1_k4`, `D1_hetero`), masks, and SHA-256 verified plans across all 5 arms.",
        "  2. Each model's own fine-tuned mmBERT backbone runs once per batch; representations are frozen during post-backbone repetition.",
        "  3. Direction-aware endpoint gathering occurs BEFORE fusion for ALIF, Dual-GRU, and Dual-LSTM using each model's native projections.",
        "  4. `linear_focal` serves as a token-independent invariance control (expected `flip_rate = 0.0`, `logit_l2_drift ~ 0.0`).",
        "  5. Artificial copies are strictly excluded from all evaluation denominators.",
        "- **Methodological Limitation:** Models have independently fine-tuned mmBERT backbones; resistance differences are architecture-level and do not alone prove causal superiority of discrete binary spikes.",
        "",
    ]
    if prim:
        audit_lines.append(
            f"- **Primary Result (`{PRIMARY_PAIR[0]}` vs `{PRIMARY_PAIR[1]}` @ `{PRIMARY_CONDITION}`):** "
            f"diff=`{prim['resistance_diff_pts']:+.4f}` pts, 95% CI=`{prim['resistance_diff_ci95_pts']}`, "
            f"two-sided p=`{prim['two_sided_bootstrap_p']}`."
        )
    (out_dir / "scientific_audit.md").write_text("\n".join(audit_lines), encoding="utf-8")

    return generated
