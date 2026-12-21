"""Paired Micro-F1 Bootstrap & Hierarchical Multi-Bootstrap Analyzer for Wojood 1.1 Confirmatory v2.

Evaluates all 5 arms x 3 training seeds x 3 noise seeds across all 3 evaluation policies
(`official`, `conservative`, `extended`) for both `validation` and locked `test` splits,
reporting Nested Micro-F1, Inner Nested Micro-F1, and Noise-Drop Interaction D.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

DEFAULT_ARMS = (
    "hard_carry",
    "soft_carry",
    "dual_gru_matched",
    "dual_lstm_matched",
    "linear_focal",
)
DEFAULT_SEEDS = (42, 102, 202)
DEFAULT_NOISE_SEEDS = ("301", "302", "303")
DEFAULT_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("hard_carry", "soft_carry"),
    ("hard_carry", "dual_gru_matched"),
    ("hard_carry", "dual_lstm_matched"),
    ("hard_carry", "linear_focal"),
    ("soft_carry", "dual_gru_matched"),
    ("soft_carry", "dual_lstm_matched"),
    ("soft_carry", "linear_focal"),
)


def _micro_f1(tp: float, fp: float, fn: float) -> float:
    denom = 2.0 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0.0 else 0.0


def _verdict(lo: float, hi: float, delta: float = 0.50) -> str:
    if lo > delta:
        return "A_SUPERIOR"
    if hi < -delta:
        return "B_SUPERIOR"
    if lo >= -delta and hi <= delta:
        return "PRACTICAL_EQUIVALENCE"
    return "INCONCLUSIVE"


def _load_counts(
    results_dir: Path,
    arms: Sequence[str],
    seeds: Sequence[int],
    counts_filename: str,
) -> Dict[str, Dict[int, Dict[str, Any]]]:
    data: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for arm in arms:
        data[arm] = {}
        for seed in seeds:
            p = results_dir / f"{arm}_seed{seed}" / counts_filename
            if not p.is_file():
                raise FileNotFoundError(f"Missing paired counts file: {p}")
            with gzip.open(p, "rt", encoding="utf-8") as gz:
                data[arm][seed] = json.load(gz)
    return data


def _extract_arm_summary(
    data: Dict[str, Dict[int, Dict[str, Any]]],
    arm: str,
    seeds: Sequence[int],
    noise_seeds: Sequence[str],
    split_prefix: str,
    mask: np.ndarray,
    key_prefix: str = "",
) -> Dict[str, Any]:
    idx = np.where(mask)[0]
    tpk, fpk, fnk = f"{key_prefix}tp", f"{key_prefix}fp", f"{key_prefix}fn"

    clean_per_seed: List[float] = []
    noisy_per_seed: List[float] = []
    drop_per_seed: List[float] = []

    for s in seeds:
        c = data[arm][s][f"{split_prefix}_clean"]
        c_f1 = 100.0 * _micro_f1(
            float(np.asarray(c[tpk])[idx].sum()),
            float(np.asarray(c[fpk])[idx].sum()),
            float(np.asarray(c[fnk])[idx].sum()),
        )
        n_vals = []
        for ns in noise_seeds:
            n = data[arm][s][f"{split_prefix}_noisy"][str(ns)]
            n_vals.append(
                100.0 * _micro_f1(
                    float(np.asarray(n[tpk])[idx].sum()),
                    float(np.asarray(n[fpk])[idx].sum()),
                    float(np.asarray(n[fnk])[idx].sum()),
                )
            )
        n_f1 = float(np.mean(n_vals))
        clean_per_seed.append(round(c_f1, 4))
        noisy_per_seed.append(round(n_f1, 4))
        drop_per_seed.append(round(n_f1 - c_f1, 4))

    return {
        "n_sentences": int(len(idx)),
        "clean_mean": round(float(np.mean(clean_per_seed)), 4),
        "clean_std": round(float(np.std(clean_per_seed, ddof=1)) if len(seeds) > 1 else 0.0, 4),
        "clean_per_seed": clean_per_seed,
        "noisy_p20_mean": round(float(np.mean(noisy_per_seed)), 4),
        "noisy_p20_std": round(float(np.std(noisy_per_seed, ddof=1)) if len(seeds) > 1 else 0.0, 4),
        "noisy_p20_per_seed": noisy_per_seed,
        "drop_mean": round(float(np.mean(drop_per_seed)), 4),
        "drop_per_seed": drop_per_seed,
    }


def _paired_bootstrap_pair(
    data: Dict[str, Dict[int, Dict[str, Any]]],
    arm_a: str,
    arm_b: str,
    seeds: Sequence[int],
    noise_seeds: Sequence[str],
    split_prefix: str,
    mask: np.ndarray,
    key_prefix: str = "",
    n_bootstrap: int = 2000,
    delta_margin_pts: float = 0.50,
    rng_seed: int = 42,
) -> Dict[str, Any]:
    idx = np.where(mask)[0]
    m_len = len(idx)
    tpk, fpk, fnk = f"{key_prefix}tp", f"{key_prefix}fp", f"{key_prefix}fn"

    # Clean [S, M]
    cta = np.array([np.asarray(data[arm_a][s][f"{split_prefix}_clean"][tpk])[idx] for s in seeds], dtype=np.float64)
    cfa = np.array([np.asarray(data[arm_a][s][f"{split_prefix}_clean"][fpk])[idx] for s in seeds], dtype=np.float64)
    cna = np.array([np.asarray(data[arm_a][s][f"{split_prefix}_clean"][fnk])[idx] for s in seeds], dtype=np.float64)
    ctb = np.array([np.asarray(data[arm_b][s][f"{split_prefix}_clean"][tpk])[idx] for s in seeds], dtype=np.float64)
    cfb = np.array([np.asarray(data[arm_b][s][f"{split_prefix}_clean"][fpk])[idx] for s in seeds], dtype=np.float64)
    cnb = np.array([np.asarray(data[arm_b][s][f"{split_prefix}_clean"][fnk])[idx] for s in seeds], dtype=np.float64)

    # Noisy [S, K, M]
    nta = np.array([[np.asarray(data[arm_a][s][f"{split_prefix}_noisy"][str(ns)][tpk])[idx] for ns in noise_seeds] for s in seeds], dtype=np.float64)
    nfa = np.array([[np.asarray(data[arm_a][s][f"{split_prefix}_noisy"][str(ns)][fpk])[idx] for ns in noise_seeds] for s in seeds], dtype=np.float64)
    nna = np.array([[np.asarray(data[arm_a][s][f"{split_prefix}_noisy"][str(ns)][fnk])[idx] for ns in noise_seeds] for s in seeds], dtype=np.float64)
    ntb = np.array([[np.asarray(data[arm_b][s][f"{split_prefix}_noisy"][str(ns)][tpk])[idx] for ns in noise_seeds] for s in seeds], dtype=np.float64)
    nfb = np.array([[np.asarray(data[arm_b][s][f"{split_prefix}_noisy"][str(ns)][fpk])[idx] for ns in noise_seeds] for s in seeds], dtype=np.float64)
    nnb = np.array([[np.asarray(data[arm_b][s][f"{split_prefix}_noisy"][str(ns)][fnk])[idx] for ns in noise_seeds] for s in seeds], dtype=np.float64)

    n_s, n_k = len(seeds), len(noise_seeds)
    clean_per_seed = [
        100.0 * (_micro_f1(cta[si].sum(), cfa[si].sum(), cna[si].sum()) - _micro_f1(ctb[si].sum(), cfb[si].sum(), cnb[si].sum()))
        for si in range(n_s)
    ]
    noisy_per_seed = [
        float(
            np.mean(
                [
                    100.0 * (
                        _micro_f1(nta[si, ki].sum(), nfa[si, ki].sum(), nna[si, ki].sum())
                        - _micro_f1(ntb[si, ki].sum(), nfb[si, ki].sum(), nnb[si, ki].sum())
                    )
                    for ki in range(n_k)
                ]
            )
        )
        for si in range(n_s)
    ]
    obs_clean = float(np.mean(clean_per_seed))
    obs_noisy = float(np.mean(noisy_per_seed))
    obs_inter = obs_noisy - obs_clean

    rng = np.random.default_rng(rng_seed)
    sent_noisy = np.empty(n_bootstrap, dtype=np.float64)
    hier_noisy = np.empty(n_bootstrap, dtype=np.float64)
    hier_inter = np.empty(n_bootstrap, dtype=np.float64)

    for bi in range(n_bootstrap):
        s_idx = rng.integers(0, m_len, size=m_len)

        # Sentence-only bootstrap on noisy p=0.20 (fixed seeds & noise seeds)
        vals = []
        for si in range(n_s):
            for ki in range(n_k):
                vals.append(
                    100.0 * (
                        _micro_f1(nta[si, ki, s_idx].sum(), nfa[si, ki, s_idx].sum(), nna[si, ki, s_idx].sum())
                        - _micro_f1(ntb[si, ki, s_idx].sum(), nfb[si, ki, s_idx].sum(), nnb[si, ki, s_idx].sum())
                    )
                )
        sent_noisy[bi] = float(np.mean(vals))

        # Hierarchical Multi-Bootstrap (resample seeds, noise seeds, and sentences)
        sd_draw = rng.integers(0, n_s, size=n_s)
        ns_draw = rng.integers(0, n_k, size=n_k)
        h_noisy_vals = []
        h_clean_vals = []
        for si in sd_draw:
            h_clean_vals.append(
                100.0 * (
                    _micro_f1(cta[si, s_idx].sum(), cfa[si, s_idx].sum(), cna[si, s_idx].sum())
                    - _micro_f1(ctb[si, s_idx].sum(), cfb[si, s_idx].sum(), cnb[si, s_idx].sum())
                )
            )
            for ki in ns_draw:
                h_noisy_vals.append(
                    100.0 * (
                        _micro_f1(nta[si, ki, s_idx].sum(), nfa[si, ki, s_idx].sum(), nna[si, ki, s_idx].sum())
                        - _micro_f1(ntb[si, ki, s_idx].sum(), nfb[si, ki, s_idx].sum(), nnb[si, ki, s_idx].sum())
                    )
                )
        hn = float(np.mean(h_noisy_vals))
        hc = float(np.mean(h_clean_vals))
        hier_noisy[bi] = hn
        hier_inter[bi] = hn - hc

    slo, shi = np.percentile(sent_noisy, [2.5, 97.5])
    hlo, hhi = np.percentile(hier_noisy, [2.5, 97.5])
    ilo, ihi = np.percentile(hier_inter, [2.5, 97.5])

    return {
        "n_sentences": m_len,
        "obs_clean_delta_pts": round(obs_clean, 4),
        "obs_noisy_delta_pts": round(obs_noisy, 4),
        "obs_interaction_D_pts": round(obs_inter, 4),
        "noisy_per_seed_pts": [round(x, 4) for x in noisy_per_seed],
        "sentence_ci_noisy_pts": [round(float(slo), 4), round(float(shi), 4)],
        "sentence_verdict": _verdict(float(slo), float(shi), delta_margin_pts),
        "hierarchical_ci_noisy_pts": [round(float(hlo), 4), round(float(hhi), 4)],
        "hierarchical_verdict": _verdict(float(hlo), float(hhi), delta_margin_pts),
        "hierarchical_ci_interaction_D_pts": [round(float(ilo), 4), round(float(ihi), 4)],
    }


def analyze_confirmatory_results(
    results_dir: Path,
    split: str = "test",
    counts_filename: str = "paired_sentence_counts_eval_only.json.gz",
    output_json: Path | None = None,
    n_bootstrap: int = 2000,
    delta_margin_pts: float = 0.50,
) -> Dict[str, Any]:
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got '{split}'.")

    data = _load_counts(results_dir, DEFAULT_ARMS, DEFAULT_SEEDS, counts_filename)
    ref = data[DEFAULT_ARMS[0]][DEFAULT_SEEDS[0]]
    n_total = len(ref[f"{split}_clean"]["tp"])
    masks = {
        "official": np.ones(n_total, dtype=bool),
        "conservative": np.asarray(ref[f"{split}_deoverlap_keep_mask_conservative"], dtype=bool),
        "extended": np.asarray(ref[f"{split}_deoverlap_keep_mask_extended"], dtype=bool),
    }

    report: Dict[str, Any] = {
        "split": split,
        "counts_filename": counts_filename,
        "dataset_composite_sha256": ref.get("dataset_composite_sha256"),
        "delta_margin_pts": delta_margin_pts,
        "n_bootstrap": n_bootstrap,
        "arm_summaries": {},
        "paired_comparisons": {},
    }

    for metric_name, kp in (("nested_f1", ""), ("inner_f1", "inner_")):
        report["arm_summaries"][metric_name] = {}
        report["paired_comparisons"][metric_name] = {}
        for pol in ("official", "conservative", "extended"):
            report["arm_summaries"][metric_name][pol] = {
                arm: _extract_arm_summary(data, arm, DEFAULT_SEEDS, DEFAULT_NOISE_SEEDS, split, masks[pol], kp)
                for arm in DEFAULT_ARMS
            }
            report["paired_comparisons"][metric_name][pol] = {
                f"{a}_vs_{b}": _paired_bootstrap_pair(
                    data, a, b, DEFAULT_SEEDS, DEFAULT_NOISE_SEEDS, split, masks[pol], kp, n_bootstrap, delta_margin_pts
                )
                for a, b in DEFAULT_PAIRS
            }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Wojood 1.1 Confirmatory v2 Paired Counts")
    parser.add_argument("--results_dir", type=str, default="results/confirmatory_wojood_v2")
    parser.add_argument("--split", type=str, choices=["val", "test"], default="test")
    parser.add_argument("--counts_filename", type=str, default="paired_sentence_counts_eval_only.json.gz")
    parser.add_argument("--output_json", type=str, default="results/confirmatory_wojood_v2/final_test_statistical_analysis.json")
    parser.add_argument("--n_bootstrap", type=int, default=2000)
    parser.add_argument("--delta_margin_pts", type=float, default=0.50)
    args = parser.parse_args()

    rep = analyze_confirmatory_results(
        results_dir=Path(args.results_dir),
        split=args.split,
        counts_filename=args.counts_filename,
        output_json=Path(args.output_json),
        n_bootstrap=args.n_bootstrap,
        delta_margin_pts=args.delta_margin_pts,
    )

    print(f"=== WOJOOD 1.1 CONFIRMATORY v2 — [{args.split.upper()}] STATISTICAL ANALYSIS (delta={args.delta_margin_pts:.2f} pts) ===")
    for pol in ("official", "conservative", "extended"):
        print(f"\n--- Policy: [{pol.upper()}] (Nested Micro-F1) ---")
        for arm, s in rep["arm_summaries"]["nested_f1"][pol].items():
            print(
                f"  {arm:18s} | N={s['n_sentences']} | clean={s['clean_mean']:5.2f}±{s['clean_std']:4.2f}% "
                f"| p20={s['noisy_p20_mean']:5.2f}±{s['noisy_p20_std']:4.2f}% | seeds={s['noisy_p20_per_seed']}"
            )
    for metric_name in ("nested_f1", "inner_f1"):
        print(f"\n=== PAIRED COMPARISONS [{metric_name}] (Policy: EXTENDED) ===")
        for pair_key, r in rep["paired_comparisons"][metric_name]["extended"].items():
            print(
                f"  {pair_key:32s} | delta={r['obs_noisy_delta_pts']:+6.2f} | seeds={r['noisy_per_seed_pts']} "
                f"| sent=[{r['sentence_ci_noisy_pts'][0]:+5.2f},{r['sentence_ci_noisy_pts'][1]:+5.2f}] ({r['sentence_verdict']:21s}) "
                f"| hier=[{r['hierarchical_ci_noisy_pts'][0]:+5.2f},{r['hierarchical_ci_noisy_pts'][1]:+5.2f}] ({r['hierarchical_verdict']})"
            )
    print(f"\nSaved -> {args.output_json}")


if __name__ == "__main__":
    main()
