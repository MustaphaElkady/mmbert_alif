"""Stage E — Joint-Seed Paired Sentence Bootstrap (5,000 Reps), Holm-Bonferroni,
Decision Criteria, summary.csv, scientific_audit.md, and 8 Publication-Quality Figures.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from src.eval.ta_alif_stage_e import (
    ALIF_ARMS,
    ASPIRATIONAL_P20_F1_PTS,
    ASPIRATIONAL_P30_F1_PTS,
    CONDITIONS,
    DECISION_CLEAN_MAX_DROP_PTS,
    DECISION_PRIMARY_MIN_GAIN_PTS,
    PRIMARY_ARM,
    PRIMARY_CONTRAST,
    PRIMARY_NOISE_PROB,
)


def _holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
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


def _boot_seed_mean_f1(
    seed_tables: Dict[str, Dict[str, Sequence[int]]],
    boot_indices: np.ndarray,
    *,
    chunk: int = 500,
) -> Tuple[float, np.ndarray]:
    """Compute observed and bootstrapped noise-seed-averaged Micro-F1 (pts) preserving seed pairing.

    For each bootstrap replicate b, uses the EXACT same sentence index vector `boot_indices[b]`
    across every noise seed, computes Micro-F1 separately per noise seed, then averages across
    noise seeds (matching Stage B aggregation protocol).
    """
    seed_keys = sorted(seed_tables.keys())
    n_boot = boot_indices.shape[0]
    obs_list: List[float] = []
    boot_sum = np.zeros(n_boot, dtype=np.float64)

    for sk in seed_keys:
        tp = np.asarray(seed_tables[sk]["tp"], dtype=np.float64)
        fp = np.asarray(seed_tables[sk]["fp"], dtype=np.float64)
        fn = np.asarray(seed_tables[sk]["fn"], dtype=np.float64)
        stp_o = float(tp.sum())
        den_o = 2.0 * stp_o + float(fp.sum()) + float(fn.sum())
        obs_list.append((200.0 * stp_o / den_o) if den_o > 0.0 else 0.0)

        for s in range(0, n_boot, chunk):
            e = min(n_boot, s + chunk)
            idx = boot_indices[s:e]
            stp = tp[idx].sum(axis=1)
            sfp = fp[idx].sum(axis=1)
            sfn = fn[idx].sum(axis=1)
            den = 2.0 * stp + sfp + sfn
            boot_sum[s:e] += np.where(den > 0.0, 200.0 * stp / np.maximum(den, 1e-12), 0.0)

    n_s = float(len(seed_keys))
    return float(np.mean(obs_list)), boot_sum / n_s


def _diff_summary(obs: float, boot: np.ndarray) -> Dict[str, Any]:
    lo = float(np.percentile(boot, 2.5))
    hi = float(np.percentile(boot, 97.5))
    p_pos = float(np.mean(boot >= 0.0))
    p_neg = float(np.mean(boot <= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "obs_diff_pts": round(obs, 4),
        "ci95_pts": [round(lo, 4), round(hi, 4)],
        "two_sided_bootstrap_p": round(p_two, 6),
        "ci95_excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def compute_stage_e_statistics(
    paired_counts_all: Dict[str, Dict[str, Dict[str, Dict[str, Dict[str, Sequence[int]]]]]],
    *,
    train_seed: int,
    n_bootstrap: int = 5000,
    rng_seed: int = 2026,
) -> Dict[str, Any]:
    """Paired sentence bootstrap jointly over conditions AND noise seeds.

    Structure: `paired_counts_all[arm][cond][p_str][noise_seed] -> {sentence_ids, tp, fp, fn, ...}`.
    """
    arms = [a for a in ALIF_ARMS if a in paired_counts_all]
    if not arms:
        raise ValueError("No ALIF arms in paired_counts_all.")
    p_keys = sorted(paired_counts_all[arms[0]][CONDITIONS[0]].keys(), key=lambda x: float(x))

    # Strict sentence_ids alignment verification across all arms, conditions, noise probs, noise seeds
    ref_p = p_keys[0]
    ref_ns = sorted(paired_counts_all[arms[0]][CONDITIONS[0]][ref_p].keys())[0]
    ref_sids = list(paired_counts_all[arms[0]][CONDITIONS[0]][ref_p][ref_ns]["sentence_ids"])
    n_sent = len(ref_sids)
    for arm in arms:
        for cond in CONDITIONS:
            for pk in p_keys:
                for nsk, tbl in paired_counts_all[arm][cond][pk].items():
                    if list(tbl["sentence_ids"]) != ref_sids:
                        raise ValueError(f"Misaligned sentence_ids in {arm}/{cond}/p={pk}/ns={nsk}.")

    rng = np.random.default_rng(rng_seed)
    boot_indices = rng.integers(0, n_sent, size=(n_bootstrap, n_sent))

    obs_f1: Dict[str, Dict[str, Dict[str, float]]] = {}
    boot_f1: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}

    for arm in arms:
        obs_f1[arm] = {}
        boot_f1[arm] = {}
        for cond in CONDITIONS:
            obs_f1[arm][cond] = {}
            boot_f1[arm][cond] = {}
            for pk in p_keys:
                obs_v, b_v = _boot_seed_mean_f1(paired_counts_all[arm][cond][pk], boot_indices)
                obs_f1[arm][cond][pk] = obs_v
                boot_f1[arm][cond][pk] = b_v

    primary_result: Dict[str, Any] = {}
    secondary: Dict[str, Any] = {}
    raw_pvals: Dict[str, float] = {}
    factorial_interactions: Dict[str, Any] = {}
    spike_interactions: Dict[str, Any] = {}

    for pk in p_keys:
        for arm in arms:
            c_pairs = [
                ("E3_vs_E0", "E3_TA_ALIF", "E0_ORIGINAL"),
                ("E1_vs_E0_readout", "E1_READOUT", "E0_ORIGINAL"),
                ("E2_vs_E0_temporal", "E2_TEMPORAL", "E0_ORIGINAL"),
                ("E3_vs_E1_temporal_given_ep", "E3_TA_ALIF", "E1_READOUT"),
                ("E3_vs_E2_readout_given_norm", "E3_TA_ALIF", "E2_TEMPORAL"),
            ]
            for label, ca, cb in c_pairs:
                o_d = obs_f1[arm][ca][pk] - obs_f1[arm][cb][pk]
                b_d = boot_f1[arm][ca][pk] - boot_f1[arm][cb][pk]
                s_res = _diff_summary(o_d, b_d)
                s_res.update({"arm": arm, "noise_prob": pk, "cond_a": ca, "cond_b": cb, "f1_a_pts": round(obs_f1[arm][ca][pk], 4), "f1_b_pts": round(obs_f1[arm][cb][pk], 4)})

                is_primary = (arm == PRIMARY_ARM and pk == PRIMARY_NOISE_PROB and (ca, cb) == PRIMARY_CONTRAST)
                if is_primary:
                    s_res["tier"] = "predeclared_primary"
                    primary_result = s_res
                else:
                    key = f"p{pk}__{arm}__{label}"
                    s_res["tier"] = "secondary_exploratory"
                    secondary[key] = s_res
                    raw_pvals[key] = s_res["two_sided_bootstrap_p"]

            # Factorial interaction: (E3 - E1) - (E2 - E0)
            fi_obs = (obs_f1[arm]["E3_TA_ALIF"][pk] - obs_f1[arm]["E1_READOUT"][pk]) - (
                obs_f1[arm]["E2_TEMPORAL"][pk] - obs_f1[arm]["E0_ORIGINAL"][pk]
            )
            fi_boot = (boot_f1[arm]["E3_TA_ALIF"][pk] - boot_f1[arm]["E1_READOUT"][pk]) - (
                boot_f1[arm]["E2_TEMPORAL"][pk] - boot_f1[arm]["E0_ORIGINAL"][pk]
            )
            factorial_interactions[f"p{pk}__{arm}"] = _diff_summary(fi_obs, fi_boot)

        # Spike interaction: (Hard_E3 - Hard_E0) - (Soft_E3 - Soft_E0)
        if "hard_carry" in arms and "soft_carry" in arms:
            si_obs = (obs_f1["hard_carry"]["E3_TA_ALIF"][pk] - obs_f1["hard_carry"]["E0_ORIGINAL"][pk]) - (
                obs_f1["soft_carry"]["E3_TA_ALIF"][pk] - obs_f1["soft_carry"]["E0_ORIGINAL"][pk]
            )
            si_boot = (boot_f1["hard_carry"]["E3_TA_ALIF"][pk] - boot_f1["hard_carry"]["E0_ORIGINAL"][pk]) - (
                boot_f1["soft_carry"]["E3_TA_ALIF"][pk] - boot_f1["soft_carry"]["E0_ORIGINAL"][pk]
            )
            spike_interactions[f"p{pk}__hard_vs_soft_E3_minus_E0"] = _diff_summary(si_obs, si_boot)

    adj_p = _holm_bonferroni(raw_pvals)
    for k, ap in adj_p.items():
        secondary[k]["holm_adjusted_p"] = ap

    # Evaluate predeclared decision criteria (reported honestly, NEVER tuned)
    decision: Dict[str, Any] = {}
    if PRIMARY_ARM in obs_f1 and PRIMARY_NOISE_PROB in obs_f1[PRIMARY_ARM]["E0_ORIGINAL"]:
        gain_p20 = obs_f1[PRIMARY_ARM]["E3_TA_ALIF"][PRIMARY_NOISE_PROB] - obs_f1[PRIMARY_ARM]["E0_ORIGINAL"][PRIMARY_NOISE_PROB]
        temporal_given_ep = obs_f1[PRIMARY_ARM]["E3_TA_ALIF"][PRIMARY_NOISE_PROB] - obs_f1[PRIMARY_ARM]["E1_READOUT"][PRIMARY_NOISE_PROB]
        readout_only = obs_f1[PRIMARY_ARM]["E1_READOUT"][PRIMARY_NOISE_PROB] - obs_f1[PRIMARY_ARM]["E0_ORIGINAL"][PRIMARY_NOISE_PROB]
        has_clean = "0.00" in obs_f1[PRIMARY_ARM]["E3_TA_ALIF"] and "0.00" in obs_f1[PRIMARY_ARM]["E0_ORIGINAL"]
        clean_delta = (
            obs_f1[PRIMARY_ARM]["E3_TA_ALIF"]["0.00"] - obs_f1[PRIMARY_ARM]["E0_ORIGINAL"]["0.00"]
            if has_clean
            else None
        )
        p20_f1 = obs_f1[PRIMARY_ARM]["E3_TA_ALIF"][PRIMARY_NOISE_PROB]
        p30_f1 = obs_f1[PRIMARY_ARM]["E3_TA_ALIF"].get("0.30")
        decision = {
            "primary_gain_p20_pts": round(gain_p20, 4),
            "meets_primary_min_gain_1p0_pts": bool(gain_p20 >= DECISION_PRIMARY_MIN_GAIN_PTS),
            "clean_delta_pts": round(clean_delta, 4) if clean_delta is not None else None,
            "preserves_clean_within_0p5_pts": bool(clean_delta >= -DECISION_CLEAN_MAX_DROP_PTS) if clean_delta is not None else None,
            "temporal_benefit_given_endpoint_p20_pts": round(temporal_given_ep, 4),
            "readout_only_contribution_p20_pts": round(readout_only, 4),
            "hard_E3_p20_f1_pts": round(p20_f1, 4),
            "meets_aspirational_p20_73_pct": bool(p20_f1 >= ASPIRATIONAL_P20_F1_PTS),
            "hard_E3_p30_f1_pts": round(p30_f1, 4) if p30_f1 is not None else None,
            "meets_aspirational_p30_62_pct": bool(p30_f1 >= ASPIRATIONAL_P30_F1_PTS) if p30_f1 is not None else None,
            "interpretation_guard": (
                "Do NOT credit temporal normalization if gain is explained entirely by endpoint readout (E1 - E0)."
            ),
        }

    return {
        "schema_version": "stage_e_ta_alif_stats_v1",
        "evidence_classification": f"exploratory_validation_evidence_single_seed (train_seed={train_seed}; NOT held-out test)",
        "n_sentences": int(n_sent),
        "n_bootstrap": int(n_bootstrap),
        "rng_seed": int(rng_seed),
        "noise_seed_pairing_preserved": True,
        "aggregation_protocol": "Compute Micro-F1 per noise seed inside each sentence resample, then average across noise seeds.",
        "predeclared_primary_comparison": primary_result,
        "secondary_exploratory_comparisons": secondary,
        "factorial_interactions_E3mE1_minus_E2mE0": factorial_interactions,
        "spike_interactions_Hard_minus_Soft_E3mE0": spike_interactions,
        "multiple_comparison_method": "Holm-Bonferroni step-down across all secondary/exploratory comparisons",
        "decision_criteria_evaluation": decision,
    }


def write_stage_e_outputs_and_figures(
    out_dir: Path,
    results_json: Dict[str, Any],
    neuro_json: Dict[str, Any],
    error_json: Dict[str, Any],
    stats_json: Dict[str, Any],
) -> List[str]:
    """Write `summary.csv`, `scientific_audit.md`, and all 8 publication-quality PNG+PDF figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = results_json["runs"]
    rows: List[Dict[str, Any]] = []
    for arm in [a for a in ALIF_ARMS if a in runs]:
        for cond in CONDITIONS:
            by_p = runs[arm]["by_condition"][cond]["by_noise_prob"]
            for pk in sorted(by_p.keys(), key=lambda x: float(x)):
                m = by_p[pk]["mean_metrics"]
                rows.append(
                    {
                        "arm": arm,
                        "condition": cond,
                        "noise_prob": pk,
                        "nested_micro_f1_pts": round(m["nested_micro_f1"] * 100.0, 4),
                        "precision_pts": round(m["nested_precision"] * 100.0, 4),
                        "recall_pts": round(m["nested_recall"] * 100.0, 4),
                        "boundary_f1_pts": round(m["boundary_f1"] * 100.0, 4),
                        "inner_entity_f1_pts": round(m["inner_entity_f1"] * 100.0, 4),
                        "outer_entity_f1_pts": round(m["outer_entity_f1"] * 100.0, 4),
                        "gold_inner_span_recall_pts": round(m["gold_inner_span_recall"] * 100.0, 4),
                        "nested_structure_recall_pts": round(m["nested_structure_recall"] * 100.0, 4),
                        "fp_mean": round(by_p[pk]["mean_fp"], 2),
                        "fn_mean": round(by_p[pk]["mean_fn"], 2),
                        "flip_rate_vs_e0": by_p[pk]["mean_prediction_flip_rate_vs_e0"],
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

    p_keys = sorted(runs[next(iter(runs))]["by_condition"]["E0_ORIGINAL"]["by_noise_prob"].keys(), key=lambda x: float(x))
    p_vals = [float(x) for x in p_keys]

    # Fig 1: Noise severity vs F1 (all 4 conditions, Hard & Soft)
    fig1, ax1 = plt.subplots(figsize=(7.6, 4.7))
    for arm in [a for a in ALIF_ARMS if a in runs]:
        ls = "-" if arm == "hard_carry" else "--"
        for cond in CONDITIONS:
            f1s = [runs[arm]["by_condition"][cond]["by_noise_prob"][pk]["mean_metrics"]["nested_micro_f1"] * 100.0 for pk in p_keys]
            ax1.plot(p_vals, f1s, marker="o", linestyle=ls, label=f"{arm} | {cond}")
    ax1.set_title("Stage E: Noise Severity vs Nested Micro-F1 (2x2 Factorial)")
    ax1.set_xlabel("Corruption Probability p"); ax1.set_ylabel("Nested Micro-F1 (%)")
    ax1.legend(fontsize=7); ax1.grid(alpha=0.3)
    _save(fig1, "fig01_noise_severity_vs_f1")

    # Fig 2: Original (E0) vs TA-ALIF (E3)
    fig2, ax2 = plt.subplots(figsize=(7.2, 4.6))
    for arm in [a for a in ALIF_ARMS if a in runs]:
        e0 = [runs[arm]["by_condition"]["E0_ORIGINAL"]["by_noise_prob"][pk]["mean_metrics"]["nested_micro_f1"] * 100.0 for pk in p_keys]
        e3 = [runs[arm]["by_condition"]["E3_TA_ALIF"]["by_noise_prob"][pk]["mean_metrics"]["nested_micro_f1"] * 100.0 for pk in p_keys]
        ax2.plot(p_vals, e0, marker="o", linestyle="--", label=f"{arm} E0_ORIGINAL")
        ax2.plot(p_vals, e3, marker="s", label=f"{arm} E3_TA_ALIF")
    ax2.set_title("Original ALIF (E0) vs Tokenization-Aware ALIF (E3)")
    ax2.set_xlabel("Corruption Probability p"); ax2.set_ylabel("Nested Micro-F1 (%)")
    ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
    _save(fig2, "fig02_original_vs_ta_alif")

    # Fig 3: Precision and Recall changes (E3 - E0)
    fig3, ax3 = plt.subplots(figsize=(7.4, 4.6))
    for arm in [a for a in ALIF_ARMS if a in runs]:
        dp = [(runs[arm]["by_condition"]["E3_TA_ALIF"]["by_noise_prob"][pk]["mean_metrics"]["nested_precision"]
               - runs[arm]["by_condition"]["E0_ORIGINAL"]["by_noise_prob"][pk]["mean_metrics"]["nested_precision"]) * 100.0 for pk in p_keys]
        dr = [(runs[arm]["by_condition"]["E3_TA_ALIF"]["by_noise_prob"][pk]["mean_metrics"]["nested_recall"]
               - runs[arm]["by_condition"]["E0_ORIGINAL"]["by_noise_prob"][pk]["mean_metrics"]["nested_recall"]) * 100.0 for pk in p_keys]
        ax3.plot(p_vals, dp, marker="o", label=f"{arm} ΔPrecision")
        ax3.plot(p_vals, dr, marker="s", linestyle="--", label=f"{arm} ΔRecall")
    ax3.axhline(0.0, color="gray", linestyle=":")
    ax3.set_title("Precision and Recall Changes (E3_TA_ALIF - E0_ORIGINAL)")
    ax3.set_xlabel("p"); ax3.set_ylabel("Delta (pts)"); ax3.legend(fontsize=8); ax3.grid(alpha=0.3)
    _save(fig3, "fig03_precision_and_recall_changes")

    # Fig 4: Performance vs natural fragmentation (at p=0.20 if available else last p)
    ref_p = "0.20" if "0.20" in p_keys else p_keys[-1]
    fig4, ax4 = plt.subplots(figsize=(7.4, 4.6))
    b_order = ["1", "2", "3", "4+"]
    for arm in [a for a in ALIF_ARMS if a in runs]:
        for cond in ("E0_ORIGINAL", "E3_TA_ALIF"):
            strat = runs[arm]["by_condition"][cond]["by_noise_prob"][ref_p].get("by_natural_fragmentation", {})
            xs = [b for b in b_order if b in strat and strat[b]["recall"] is not None]
            ys = [strat[b]["recall"] * 100.0 for b in xs]
            if xs:
                ax4.plot(xs, ys, marker="o", label=f"{arm} {cond}")
    ax4.set_title(f"Entity Recall vs Natural Subword Count (p={ref_p})")
    ax4.set_xlabel("Subwords per Word (k)"); ax4.set_ylabel("Entity Recall (%)"); ax4.legend(fontsize=8); ax4.grid(alpha=0.3)
    _save(fig4, "fig04_performance_vs_fragmentation")

    # Fig 5: Fast and slow neuronal dynamics (orig vs norm)
    fig5, ax5 = plt.subplots(figsize=(7.6, 4.6))
    for arm in [a for a in ALIF_ARMS if a in neuro_json.get("runs", {})]:
        nd = neuro_json["runs"][arm]
        for dyn_lbl, cond in (("orig", "E0_ORIGINAL"), ("norm", "E2_TEMPORAL")):
            u_s = [nd[cond][pk]["slow"]["membrane_mean"] for pk in p_keys if nd[cond][pk]["slow"]["membrane_mean"] is not None]
            fr_s = [nd[cond][pk]["fast"]["firing_rate"] for pk in p_keys if nd[cond][pk]["fast"]["firing_rate"] is not None]
            if len(u_s) == len(p_vals):
                ax5.plot(p_vals, u_s, marker="o", label=f"{arm} {dyn_lbl} slow_U")
            if len(fr_s) == len(p_vals):
                ax5.plot(p_vals, fr_s, marker="^", linestyle="--", label=f"{arm} {dyn_lbl} fast_FR")
    ax5.set_title("Fast Firing & Slow Membrane Potential (Original vs Normalized)")
    ax5.set_xlabel("p"); ax5.set_ylabel("Value"); ax5.legend(fontsize=7); ax5.grid(alpha=0.3)
    _save(fig5, "fig05_fast_and_slow_neuronal_dynamics")

    # Fig 6: Factorial contribution analysis at p=0.20 (E1-E0, E2-E0, E3-E1, E3-E2, E3-E0)
    fig6, ax6 = plt.subplots(figsize=(8.0, 4.7))
    sec = stats_json["secondary_exploratory_comparisons"]
    prim = stats_json["predeclared_primary_comparison"]
    c_labels = ["E1-E0\n(readout)", "E2-E0\n(temporal)", "E3-E1\n(temp|ep)", "E3-E2\n(ep|norm)", "E3-E0\n(total)"]
    c_keys = ["E1_vs_E0_readout", "E2_vs_E0_temporal", "E3_vs_E1_temporal_given_ep", "E3_vs_E2_readout_given_norm", "E3_vs_E0"]
    xi = np.arange(len(c_labels))
    for i_a, arm in enumerate([a for a in ALIF_ARMS if a in runs]):
        vals, lo, hi = [], [], []
        for ck in c_keys:
            if arm == PRIMARY_ARM and ref_p == PRIMARY_NOISE_PROB and ck == "E3_vs_E0" and prim:
                rec = prim
            else:
                rec = sec.get(f"p{ref_p}__{arm}__{ck}")
            if rec:
                vals.append(rec["obs_diff_pts"])
                lo.append(rec["obs_diff_pts"] - rec["ci95_pts"][0])
                hi.append(rec["ci95_pts"][1] - rec["obs_diff_pts"])
            else:
                vals.append(0.0); lo.append(0.0); hi.append(0.0)
        offset = -0.14 if i_a == 0 else 0.14
        ax6.errorbar(xi + offset, vals, yerr=[lo, hi], fmt="o", capsize=4, label=arm)
    ax6.axhline(0.0, color="gray", linestyle="--")
    ax6.set_xticks(xi); ax6.set_xticklabels(c_labels, fontsize=8)
    ax6.set_title(f"2x2 Factorial Contributions at p={ref_p} (95% CI, n_boot={stats_json['n_bootstrap']})")
    ax6.set_ylabel("F1 Difference (pts)"); ax6.legend(fontsize=8); ax6.grid(alpha=0.3)
    _save(fig6, "fig06_factorial_contribution_analysis")

    # Fig 7: Hard vs Soft spike interaction across p
    fig7, ax7 = plt.subplots(figsize=(7.2, 4.6))
    si_map = stats_json["spike_interactions_Hard_minus_Soft_E3mE0"]
    if si_map:
        s_labels = sorted(si_map.keys())
        s_vals = [si_map[k]["obs_diff_pts"] for k in s_labels]
        s_lo = [si_map[k]["obs_diff_pts"] - si_map[k]["ci95_pts"][0] for k in s_labels]
        s_hi = [si_map[k]["ci95_pts"][1] - si_map[k]["obs_diff_pts"] for k in s_labels]
        ax7.errorbar(np.arange(len(s_labels)), s_vals, yerr=[s_lo, s_hi], fmt="o", capsize=5)
        ax7.axhline(0.0, color="gray", linestyle="--")
        ax7.set_xticks(np.arange(len(s_labels))); ax7.set_xticklabels([k.split("__")[0] for k in s_labels], fontsize=8)
    ax7.set_title("Hard vs Soft Interaction: (Hard E3-E0) - (Soft E3-E0)")
    ax7.set_ylabel("Delta Spike (F1 pts)"); ax7.grid(alpha=0.3)
    _save(fig7, "fig07_hard_vs_soft_interaction")

    # Fig 8: False positives & false negatives at p=0.20 (E0 vs E3)
    fig8, ax8 = plt.subplots(figsize=(7.4, 4.6))
    lbl8, fps, fns = [], [], []
    for arm in [a for a in ALIF_ARMS if a in runs]:
        for cond in CONDITIONS:
            rec = runs[arm]["by_condition"][cond]["by_noise_prob"][ref_p]
            lbl8.append(f"{arm.replace('_carry','')}\n{cond.split('_')[0]}")
            fps.append(rec["mean_fp"])
            fns.append(rec["mean_fn"])
    xi8 = np.arange(len(lbl8))
    ax8.bar(xi8 - 0.18, fps, width=0.36, label="False Positives")
    ax8.bar(xi8 + 0.18, fns, width=0.36, label="False Negatives")
    ax8.set_xticks(xi8); ax8.set_xticklabels(lbl8, fontsize=8)
    ax8.set_title(f"Mean False Positives & False Negatives at p={ref_p}")
    ax8.set_ylabel("Entity Count"); ax8.legend(fontsize=8); ax8.grid(axis="y", alpha=0.3)
    _save(fig8, "fig08_false_positives_and_false_negatives")

    # Scientific Audit Markdown
    dec = stats_json.get("decision_criteria_evaluation", {})
    audit_lines = [
        "# Stage E — Tokenization-Aware ALIF (TA-ALIF) Scientific Audit",
        "",
        f"- **Evidence Classification:** `{stats_json['evidence_classification']}`",
        f"- **Bootstrap:** `{stats_json['n_bootstrap']}` paired sentence resamples preserving noise-seed pairing.",
        f"- **Predeclared Primary Comparison:** `{PRIMARY_ARM}` `E3_TA_ALIF` vs `E0_ORIGINAL` at `p={PRIMARY_NOISE_PROB}`.",
    ]
    if prim:
        audit_lines.append(
            f"- **Primary Result:** `obs={prim['obs_diff_pts']:+.4f}` pts, "
            f"`95% CI={prim['ci95_pts']}`, `p={prim['two_sided_bootstrap_p']}`."
        )
    if dec:
        clean_str = f"{dec['clean_delta_pts']:+.4f} pts" if dec["clean_delta_pts"] is not None else "N/A"
        audit_lines.extend([
            "",
            "## Decision Criteria Evaluation",
            f"- Primary gain >= +1.0 pt @ p=0.20: `{dec['meets_primary_min_gain_1p0_pts']}` (`{dec['primary_gain_p20_pts']:+.4f}` pts)",
            f"- Clean preserved within -0.5 pt: `{dec['preserves_clean_within_0p5_pts']}` (`{clean_str}`)",
            f"- Readout-only contribution (E1-E0 @ p=0.20): `{dec['readout_only_contribution_p20_pts']:+.4f}` pts",
            f"- Temporal benefit given endpoint (E3-E1 @ p=0.20): `{dec['temporal_benefit_given_endpoint_p20_pts']:+.4f}` pts",
            f"- Aspirational p=0.20 >= 73%: `{dec['meets_aspirational_p20_73_pct']}` (`{dec['hard_E3_p20_f1_pts']:.4f}%`)",
            f"- Aspirational p=0.30 >= 62%: `{dec['meets_aspirational_p30_62_pct']}`",
        ])
    audit_lines.extend([
        "",
        "## Mathematical Scope Note",
        "Exact invariance of `beta_step = beta^(1/k)`, `current_scale = (1 - beta_step)/(1 - beta)` applies "
        "ONLY to passive linear integration under constant input without spikes, resets, or threshold adaptation. "
        "It does NOT guarantee exact invariance of full nonlinear ALIF dynamics.",
    ])
    (out_dir / "scientific_audit.md").write_text("\n".join(audit_lines), encoding="utf-8")

    return generated
