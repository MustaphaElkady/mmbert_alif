"""Section 9 & 10 — Paired/Hierarchical Statistical Analysis, summary.csv, and 10 Publication Figures.

- Paired sentence-level bootstrap (and hierarchical seed + sentence bootstrap when multiple training seeds exist).
- Computes absolute F1 diffs, recall diffs, relative degradation, 95% CIs, effect sizes, sample support,
  and Delta_spike = (Hard_normalized - Hard_original) - (Soft_normalized - Soft_original).
- Generates `summary.csv` and all 10 publication-quality figures (PDF + PNG) strictly from real JSON outputs.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.eval.diagnose_wojood_alif_noise import compute_delta_spike_interaction


def _micro_f1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> float:
    s_tp = float(tp.sum())
    denom = 2.0 * s_tp + float(fp.sum()) + float(fn.sum())
    return (2.0 * s_tp / denom) if denom > 0.0 else 0.0


def _micro_recall(tp: np.ndarray, fn: np.ndarray) -> float:
    s_tp = float(tp.sum())
    denom = s_tp + float(fn.sum())
    return (s_tp / denom) if denom > 0.0 else 0.0


def paired_sentence_bootstrap_comparison(
    counts_a: Dict[str, Sequence[int]],
    counts_b: Dict[str, Sequence[int]],
    *,
    n_bootstrap: int = 2000,
    rng_seed: int = 2026,
    tp_key: str = "tp",
    fp_key: str = "fp",
    fn_key: str = "fn",
) -> Dict[str, Any]:
    """Paired sentence-level bootstrap returning F1 diff, recall diff, relative diff, 95% CIs & effect size."""
    tp_a = np.asarray(counts_a[tp_key], dtype=np.float64)
    fp_a = np.asarray(counts_a[fp_key], dtype=np.float64)
    fn_a = np.asarray(counts_a[fn_key], dtype=np.float64)
    tp_b = np.asarray(counts_b[tp_key], dtype=np.float64)
    fp_b = np.asarray(counts_b[fp_key], dtype=np.float64)
    fn_b = np.asarray(counts_b[fn_key], dtype=np.float64)

    n = tp_a.size
    if not (tp_b.size == n and n > 0):
        raise ValueError("Counts must be non-empty and identically paired.")

    f1_a = _micro_f1(tp_a, fp_a, fn_a) * 100.0
    f1_b = _micro_f1(tp_b, fp_b, fn_b) * 100.0
    rec_a = _micro_recall(tp_a, fn_a) * 100.0
    rec_b = _micro_recall(tp_b, fn_b) * 100.0

    obs_f1_diff = f1_a - f1_b
    obs_rec_diff = rec_a - rec_b
    rel_deg_pct = ((f1_a - f1_b) / max(1e-6, f1_b)) * 100.0

    rng = np.random.default_rng(rng_seed)
    b_f1 = np.empty(n_bootstrap, dtype=np.float64)
    b_rec = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        b_f1[i] = (_micro_f1(tp_a[idx], fp_a[idx], fn_a[idx]) - _micro_f1(tp_b[idx], fp_b[idx], fn_b[idx])) * 100.0
        b_rec[i] = (_micro_recall(tp_a[idx], fn_a[idx]) - _micro_recall(tp_b[idx], fn_b[idx])) * 100.0

    std_f1 = float(np.std(b_f1, ddof=1)) if n_bootstrap > 1 else 0.0
    effect_z = obs_f1_diff / max(1e-9, std_f1) if std_f1 > 0.0 else 0.0

    return {
        "n_sentences": int(n),
        "support_gold_entities_a": int((tp_a + fn_a).sum()),
        "support_gold_entities_b": int((tp_b + fn_b).sum()),
        "f1_a_pts": round(f1_a, 4),
        "f1_b_pts": round(f1_b, 4),
        "abs_f1_diff_pts": round(obs_f1_diff, 4),
        "abs_f1_diff_ci95_pts": [round(float(np.percentile(b_f1, 2.5)), 4), round(float(np.percentile(b_f1, 97.5)), 4)],
        "recall_a_pts": round(rec_a, 4),
        "recall_b_pts": round(rec_b, 4),
        "abs_recall_diff_pts": round(obs_rec_diff, 4),
        "abs_recall_diff_ci95_pts": [round(float(np.percentile(b_rec, 2.5)), 4), round(float(np.percentile(b_rec, 97.5)), 4)],
        "relative_diff_pct": round(rel_deg_pct, 4),
        "bootstrap_se_pts": round(std_f1, 4),
        "effect_size_z": round(effect_z, 4),
    }


def hierarchical_seed_sentence_bootstrap(
    counts_a_by_seed: Dict[str, Dict[str, Sequence[int]]],
    counts_b_by_seed: Dict[str, Dict[str, Sequence[int]]],
    *,
    n_bootstrap: int = 2000,
    rng_seed: int = 2026,
) -> Dict[str, Any]:
    """Hierarchical resampling over training seeds AND paired sentences (when >=2 training seeds available)."""
    seeds = sorted(set(counts_a_by_seed.keys()) & set(counts_b_by_seed.keys()))
    if not seeds:
        raise ValueError("No overlapping training seeds found for hierarchical bootstrap.")
    if len(seeds) == 1:
        res = paired_sentence_bootstrap_comparison(
            counts_a_by_seed[seeds[0]], counts_b_by_seed[seeds[0]], n_bootstrap=n_bootstrap, rng_seed=rng_seed
        )
        res["resampling_level"] = "sentence_only_single_seed"
        res["seeds_used"] = seeds
        return res

    n = len(counts_a_by_seed[seeds[0]]["tp"])
    per_seed_diffs = []
    arr_a = {}
    arr_b = {}
    for s in seeds:
        arr_a[s] = tuple(np.asarray(counts_a_by_seed[s][k], dtype=np.float64) for k in ("tp", "fp", "fn"))
        arr_b[s] = tuple(np.asarray(counts_b_by_seed[s][k], dtype=np.float64) for k in ("tp", "fp", "fn"))
        per_seed_diffs.append((_micro_f1(*arr_a[s]) - _micro_f1(*arr_b[s])) * 100.0)

    rng = np.random.default_rng(rng_seed)
    boot = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        s_idx = rng.integers(0, len(seeds), size=len(seeds))
        sent_idx = rng.integers(0, n, size=n)
        ds = []
        for si in s_idx:
            sk = seeds[int(si)]
            ta, fa, na = arr_a[sk]
            tb, fb, nb = arr_b[sk]
            ds.append((_micro_f1(ta[sent_idx], fa[sent_idx], na[sent_idx]) - _micro_f1(tb[sent_idx], fb[sent_idx], nb[sent_idx])) * 100.0)
        boot[b] = float(np.mean(ds))

    obs = float(np.mean(per_seed_diffs))
    return {
        "resampling_level": "hierarchical_seed_and_sentence",
        "seeds_used": seeds,
        "n_sentences": int(n),
        "per_seed_f1_diffs_pts": [round(x, 4) for x in per_seed_diffs],
        "obs_mean_f1_diff_pts": round(obs, 4),
        "hierarchical_ci95_pts": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)],
    }


def generate_summary_csv_and_figures(
    out_dir: Path,
    *,
    n_bootstrap: int = 2000,
) -> Dict[str, Any]:
    """Read Stage A/B/C JSONs from `out_dir`, compute `statistical_analysis.json`, `summary.csv`, and 10 figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ner_path = out_dir / "ner_error_analysis.json"
    frag_path = out_dir / "fragmentation_analysis.json"
    drift_path = out_dir / "representation_drift.json"
    neuro_path = out_dir / "neuronal_diagnostics.json"
    ctrl_path = out_dir / "controlled_fragmentation.json"

    ner_data = json.loads(ner_path.read_text(encoding="utf-8")) if ner_path.is_file() else {}
    frag_data = json.loads(frag_path.read_text(encoding="utf-8")) if frag_path.is_file() else {}
    drift_data = json.loads(drift_path.read_text(encoding="utf-8")) if drift_path.is_file() else {}
    neuro_data = json.loads(neuro_path.read_text(encoding="utf-8")) if neuro_path.is_file() else {}
    ctrl_data = json.loads(ctrl_path.read_text(encoding="utf-8")) if ctrl_path.is_file() else {}

    # 1. Statistical analysis (paired comparisons + Delta_spike for D3 vs D1 across Hard vs Soft)
    stat_out: Dict[str, Any] = {
        "evidence_classification": "exploratory_validation_diagnostics (NOT held-out confirmatory test)",
        "controlled_fragmentation_comparisons": {},
        "delta_spike_interactions": {},
    }
    ctrl_runs = ctrl_data.get("runs", {})
    for seed_str in sorted({r.get("seed", "42") for r in ctrl_runs.values()}):
        h_key = f"hard_carry_seed{seed_str}"
        s_key = f"soft_carry_seed{seed_str}"
        if h_key in ctrl_runs and s_key in ctrl_runs:
            h_exps = ctrl_runs[h_key]["experiments"]
            s_exps = ctrl_runs[s_key]["experiments"]
            for k in (2, 3, 4):
                d1_k = f"D1_repeat_k{k}"
                d3_k = f"D3_decay_current_k{k}"
                if d1_k in h_exps and d3_k in h_exps and d1_k in s_exps and d3_k in s_exps:
                    h_cmp = paired_sentence_bootstrap_comparison(
                        h_exps[d3_k]["paired_counts_first_copy"],
                        h_exps[d1_k]["paired_counts_first_copy"],
                        n_bootstrap=n_bootstrap,
                    )
                    s_cmp = paired_sentence_bootstrap_comparison(
                        s_exps[d3_k]["paired_counts_first_copy"],
                        s_exps[d1_k]["paired_counts_first_copy"],
                        n_bootstrap=n_bootstrap,
                    )
                    ds = compute_delta_spike_interaction(
                        h_exps[d3_k]["paired_counts_first_copy"],
                        h_exps[d1_k]["paired_counts_first_copy"],
                        s_exps[d3_k]["paired_counts_first_copy"],
                        s_exps[d1_k]["paired_counts_first_copy"],
                        n_bootstrap=n_bootstrap,
                    )
                    stat_out["controlled_fragmentation_comparisons"][f"seed{seed_str}_k{k}_hard_D3_vs_D1"] = h_cmp
                    stat_out["controlled_fragmentation_comparisons"][f"seed{seed_str}_k{k}_soft_D3_vs_D1"] = s_cmp
                    stat_out["delta_spike_interactions"][f"seed{seed_str}_k{k}_D3_vs_D1"] = ds

    (out_dir / "statistical_analysis.json").write_text(
        json.dumps(stat_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 2. Write summary.csv strictly from measured NER runs
    csv_rows: List[Dict[str, Any]] = []
    for run_key, r in sorted(ner_data.get("runs", {}).items()):
        for p_str, pm in sorted(r.get("by_noise_prob", {}).items()):
            m = pm["mean_metrics"]
            csv_rows.append(
                {
                    "run": run_key,
                    "arm": r["arm"],
                    "seed": r["seed"],
                    "noise_prob": p_str,
                    "nested_micro_f1": round(m["nested_micro_f1"] * 100.0, 4),
                    "inner_entity_f1": round(m["inner_entity_f1"] * 100.0, 4),
                    "outer_entity_f1": round(m["outer_entity_f1"] * 100.0, 4),
                    "gold_inner_span_recall": round(m["gold_inner_span_recall"] * 100.0, 4),
                    "nested_structure_recall": round(m["nested_structure_recall"] * 100.0, 4),
                    "boundary_f1": round(m["boundary_f1"] * 100.0, 4),
                }
            )
    csv_path = out_dir / "summary.csv"
    fieldnames = [
        "run", "arm", "seed", "noise_prob", "nested_micro_f1", "inner_entity_f1",
        "outer_entity_f1", "gold_inner_span_recall", "nested_structure_recall", "boundary_f1",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(csv_rows)

    # 3. Generate up to 10 publication-quality figures (PDF + PNG) strictly from real data present
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated_figs: List[str] = []

    def _save(fig, stem: str) -> None:
        for ext in ("png", "pdf"):
            p = fig_dir / f"{stem}.{ext}"
            fig.savefig(p, dpi=200, bbox_inches="tight")
            generated_figs.append(str(p))
        plt.close(fig)

    bucket_order = ["decreased", "unchanged", "+1", "+2", "+3", "+4+"]

    # Fig 1 & 2: Fragmentation vs Entity Recall / Entity-Word Recall (from fragmentation_analysis.json)
    f_runs = frag_data.get("runs", {})
    if f_runs:
        fig1, ax1 = plt.subplots(figsize=(7, 4.5))
        fig2, ax2 = plt.subplots(figsize=(7, 4.5))
        for rk, r in sorted(f_runs.items()):
            ent_b = r.get("by_fragmentation_delta_entity", {})
            w_b = r.get("by_fragmentation_delta_word", {})
            xs = [b for b in bucket_order if b in ent_b and ent_b[b]["noisy_recall"] is not None]
            ys = [ent_b[b]["noisy_recall"] * 100.0 for b in xs]
            if xs:
                ax1.plot(xs, ys, marker="o", label=rk)
            xw = [b for b in bucket_order if b in w_b and w_b[b]["noisy_entity_word_recall"] is not None]
            yw = [w_b[b]["noisy_entity_word_recall"] * 100.0 for b in xw]
            if xw:
                ax2.plot(xw, yw, marker="s", label=rk)
        ax1.set_title("Fragmentation Delta vs Entity Recall (p=0.20, Val)")
        ax1.set_xlabel("Subword Fragmentation Change")
        ax1.set_ylabel("Noisy Entity Recall (%)")
        ax1.legend(fontsize=7); ax1.grid(alpha=0.3)
        _save(fig1, "fig01_fragmentation_vs_entity_recall")

        ax2.set_title("Fragmentation Delta vs Entity-Word Recovery (p=0.20, Val)")
        ax2.set_xlabel("Subword Fragmentation Change")
        ax2.set_ylabel("Entity-Word Recovery (%)")
        ax2.legend(fontsize=7); ax2.grid(alpha=0.3)
        _save(fig2, "fig02_fragmentation_vs_entity_f1_recovery")

    # Fig 3 & 4: Noise Severity vs Fragmentation & F1
    n_runs = ner_data.get("runs", {})
    if n_runs:
        fig3, ax3 = plt.subplots(figsize=(7, 4.5))
        fig4, ax4 = plt.subplots(figsize=(7, 4.5))
        for rk, r in sorted(n_runs.items()):
            ps = sorted(r.get("by_noise_prob", {}).keys(), key=lambda x: float(x))
            p_vals = [float(x) for x in ps]
            f1s = [r["by_noise_prob"][x]["mean_metrics"]["nested_micro_f1"] * 100.0 for x in ps]
            sws = [r["by_noise_prob"][x].get("mean_subwords_per_word", 0.0) for x in ps]
            ax4.plot(p_vals, f1s, marker="o", label=rk)
            if any(v > 0 for v in sws):
                ax3.plot(p_vals, sws, marker="s", label=rk)
        ax3.set_title("Noise Severity vs Subword Fragmentation")
        ax3.set_xlabel("Corruption Probability p"); ax3.set_ylabel("Subwords / Word")
        ax3.legend(fontsize=7); ax3.grid(alpha=0.3)
        _save(fig3, "fig03_noise_severity_vs_fragmentation")

        ax4.set_title("Noise Severity vs Nested Micro-F1 (Val)")
        ax4.set_xlabel("Corruption Probability p"); ax4.set_ylabel("Nested Micro-F1 (%)")
        ax4.legend(fontsize=7); ax4.grid(alpha=0.3)
        _save(fig4, "fig04_noise_severity_vs_f1")

    # Fig 5 & 6: Membrane Potential & Firing Activity vs Noise/Fragmentation (from neuronal_diagnostics.json)
    nd_runs = neuro_data.get("runs", {})
    if nd_runs:
        fig5, ax5 = plt.subplots(figsize=(7, 4.5))
        fig6, ax6 = plt.subplots(figsize=(7, 4.5))
        for rk, r in sorted(nd_runs.items()):
            ps = sorted(r.get("by_noise_prob", {}).keys(), key=lambda x: float(x))
            p_vals = [float(x) for x in ps]
            u_slow = [r["by_noise_prob"][x]["slow"]["membrane_mean"] for x in ps if r["by_noise_prob"][x] and "slow" in r["by_noise_prob"][x]]
            fr_slow = [r["by_noise_prob"][x]["slow"]["firing_rate"] for x in ps if r["by_noise_prob"][x] and "slow" in r["by_noise_prob"][x]]
            if len(u_slow) == len(p_vals):
                ax5.plot(p_vals, u_slow, marker="o", label=f"{rk} (slow)")
                ax6.plot(p_vals, fr_slow, marker="s", label=f"{rk} (slow)")
        ax5.set_title("Slow-Branch Membrane Potential vs Corruption Severity")
        ax5.set_xlabel("p"); ax5.set_ylabel("Mean Membrane Potential U")
        ax5.legend(fontsize=7); ax5.grid(alpha=0.3)
        _save(fig5, "fig05_membrane_potential_vs_fragmentation")

        ax6.set_title("Slow-Branch Firing Activity vs Corruption Severity")
        ax6.set_xlabel("p"); ax6.set_ylabel("Firing Rate / Mean Activation")
        ax6.legend(fontsize=7); ax6.grid(alpha=0.3)
        _save(fig6, "fig06_firing_activity_vs_fragmentation")

    # Fig 7: Backbone Representation Drift vs Fragmentation (from representation_drift.json)
    d_runs = drift_data.get("runs", {})
    if d_runs:
        fig7, ax7 = plt.subplots(figsize=(7, 4.5))
        for rk, r in sorted(d_runs.items()):
            wb = r.get("by_fragmentation_delta_word", {})
            xs = [b for b in bucket_order if b in wb and "mean_cosine_sim" in wb[b]]
            ys = [wb[b]["mean_cosine_sim"] for b in xs]
            if xs:
                ax7.plot(xs, ys, marker="o", label=rk)
        ax7.set_title("Backbone Representation Cosine Similarity vs Fragmentation")
        ax7.set_xlabel("Subword Fragmentation Change"); ax7.set_ylabel("Word-Level Cosine Similarity")
        ax7.legend(fontsize=7); ax7.grid(alpha=0.3)
        _save(fig7, "fig07_backbone_drift_vs_fragmentation")

    # Fig 8, 9, 10: Controlled Artificial Fragmentation (D0-D5), Original vs Normalized, Hard vs Soft Delta_spike
    if ctrl_runs:
        fig8, ax8 = plt.subplots(figsize=(7, 4.5))
        fig9, ax9 = plt.subplots(figsize=(7, 4.5))
        for rk, r in sorted(ctrl_runs.items()):
            exps = r["experiments"]
            ks = [1, 2, 3, 4]
            d1_f1 = [exps["D0_original"]["metrics_first_copy"]["nested_micro_f1"] * 100.0] + [
                exps[f"D1_repeat_k{k}"]["metrics_first_copy"]["nested_micro_f1"] * 100.0
                for k in (2, 3, 4) if f"D1_repeat_k{k}" in exps
            ]
            d3_f1 = [exps["D0_original"]["metrics_first_copy"]["nested_micro_f1"] * 100.0] + [
                exps[f"D3_decay_current_k{k}"]["metrics_first_copy"]["nested_micro_f1"] * 100.0
                for k in (2, 3, 4) if f"D3_decay_current_k{k}" in exps
            ]
            if len(d1_f1) > 1:
                ax8.plot(ks[: len(d1_f1)], d1_f1, marker="o", linestyle="--", label=f"{rk} D1 (unnorm)")
            if len(d3_f1) > 1:
                ax8.plot(ks[: len(d3_f1)], d3_f1, marker="s", label=f"{rk} D3 (norm)")
            d1_u = [exps["D0_original"]["neuronal_summary"]["slow_membrane_mean"]] + [
                exps[f"D1_repeat_k{k}"]["neuronal_summary"]["slow_membrane_mean"]
                for k in (2, 3, 4) if f"D1_repeat_k{k}" in exps
            ]
            d3_u = [exps["D0_original"]["neuronal_summary"]["slow_membrane_mean"]] + [
                exps[f"D3_decay_current_k{k}"]["neuronal_summary"]["slow_membrane_mean"]
                for k in (2, 3, 4) if f"D3_decay_current_k{k}" in exps
            ]
            if len(d1_u) > 1:
                ax9.plot(ks[: len(d1_u)], d1_u, marker="o", linestyle="--", label=f"{rk} D1")
            if len(d3_u) > 1:
                ax9.plot(ks[: len(d3_u)], d3_u, marker="s", label=f"{rk} D3")
        ax8.set_title("Artificial Expansion k vs Nested Micro-F1 (D0/D1 vs D3)")
        ax8.set_xlabel("Repetition Factor k"); ax8.set_ylabel("Nested Micro-F1 (%)")
        ax8.legend(fontsize=7); ax8.grid(alpha=0.3)
        _save(fig8, "fig08_artificial_expansion_vs_prediction_stability")

        ax9.set_title("Original (D1) vs Time-Normalized (D3) Slow Membrane Potential")
        ax9.set_xlabel("Repetition Factor k"); ax9.set_ylabel("Slow Mean U")
        ax9.legend(fontsize=7); ax9.grid(alpha=0.3)
        _save(fig9, "fig09_original_vs_normalized_neuronal_dynamics")

        # Fig 10: Delta_spike interaction with 95% CI error bars
        ds_map = stat_out.get("delta_spike_interactions", {})
        if ds_map:
            fig10, ax10 = plt.subplots(figsize=(7, 4.5))
            labels = sorted(ds_map.keys())
            vals = [ds_map[k]["delta_spike_pts"] for k in labels]
            lo = [ds_map[k]["delta_spike_pts"] - ds_map[k]["delta_spike_ci95_pts"][0] for k in labels]
            hi = [ds_map[k]["delta_spike_ci95_pts"][1] - ds_map[k]["delta_spike_pts"] for k in labels]
            ax10.errorbar(labels, vals, yerr=[lo, hi], fmt="o", capsize=5)
            ax10.axhline(0.0, color="gray", linestyle="--")
            ax10.set_title("Hard vs Soft ALIF Spike Interaction Effect (Delta_spike, 95% CI)")
            ax10.set_ylabel("Delta_spike (F1 pts)")
            ax10.grid(alpha=0.3)
            _save(fig10, "fig10_hard_vs_soft_interaction_effects")

    return {
        "statistical_analysis_json": str(out_dir / "statistical_analysis.json"),
        "summary_csv": str(csv_path),
        "generated_figures": generated_figs,
    }
