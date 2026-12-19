"""Independent Stage-0 Statistical & Data-Integrity Audit for Wojood 1.1 Pilot v1 (Commit 605e197).

Runs strictly on CPU without re-training or modifying any original Pilot v1 artifacts.
Produces:
1. Exact mathematical decomposition of pooled-count Micro-F1 (+0.25) vs equal-seed-weighted
   mean Micro-F1 (+0.323), verifying denominator-weighting bias in pooled counts.
2. Three uncertainty estimators with explicit separation of data-sampling (sentences),
   training-seed (42, 102, 202), and noise-seed (301, 302, 303) variance:
   - Pooled-count paired sentence bootstrap (reproducing Pilot v1)
   - Equal-seed-weighted paired sentence bootstrap (matching equal seed mean exactly)
   - MultiBERTs-style hierarchical Multi-Bootstrap (resampling sentences + train seeds + noise seeds)
   - Per-seed individual 95% CIs and Leave-One-Seed-Out (LOO) sensitivity
3. Full 95% CIs (both [0, 1] and percentage-point units, margin delta = 0.005 / 0.50 pts) for:
   - Primary estimand (`hard_carry vs soft_carry` @ p=0.20)
   - Exploratory comparisons (12 remaining pairs)
   - Noise interaction D = Delta_0.20 - Delta_0.00
   - Inner nested Micro-F1 @ p=0.20
   - 2x2 Adaptation x Spiking interaction: (hard - lif_hard) - (soft - lif_soft)
4. Optional raw-data audit (`--wojood_data_dir data/wojood`, CPU-only):
   - Exact reconstruction of the 91 overlapping validation indices (strictly verified by ID/order)
   - Paired re-evaluation on N=3,304 vs N=3,213 sentences
   - Full-split overlap audit across all 23,125 train / 3,304 val / 6,606 test sentences (and doc IDs)
   - Raw pre-BIO tag audit checking for duplicate same-type nested tags before span conversion
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.stat_tests import classify_equivalence_verdict, summarize_seeds


def _micro_f1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    denom = 2.0 * tp + fp + fn
    return np.where(denom > 0.0, (2.0 * tp) / np.maximum(denom, 1e-12), 1.0)


def load_pilot_counts(counts_gz_path: Path) -> Dict[str, List[Dict[str, Any]]]:
    with gzip.open(counts_gz_path, "rt", encoding="utf-8") as gz:
        return json.load(gz)


def verify_paired_sentence_ids(
    counts: Dict[str, List[Dict[str, Any]]],
    noise_seeds: Sequence[str],
) -> Dict[str, Any]:
    """Verify every (arm, train_seed, split) shares exact identical sentence_id order."""
    ref_ids: Optional[List[str]] = None
    checked = 0
    for arm, runs in counts.items():
        for run in runs:
            c_ids = run["clean"]["sentence_ids"]
            if ref_ids is None:
                ref_ids = list(c_ids)
            elif c_ids != ref_ids:
                raise AssertionError(f"sentence_ids mismatch in {arm} seed={run['train_seed']} clean!")
            checked += 1
            for ns in noise_seeds:
                n_ids = run["noisy"][str(ns)]["sentence_ids"]
                if n_ids != ref_ids:
                    raise AssertionError(f"sentence_ids mismatch in {arm} seed={run['train_seed']} noise={ns}!")
                checked += 1
    assert ref_ids is not None
    return {
        "verified_identical_pairing": True,
        "n_sentences": len(ref_ids),
        "n_arm_seed_split_tables_checked": checked,
        "first_id": ref_ids[0],
        "last_id": ref_ids[-1],
    }


def _extract_arm_arrays(
    counts: Dict[str, List[Dict[str, Any]]],
    arm: str,
    train_seeds: Sequence[int],
    noise_seeds: Sequence[str],
    keep_mask: Optional[np.ndarray] = None,
    inner: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(clean_arr, noisy_arr)` with shapes:
    - clean_arr: `[S, 3, N]` for `(tp, fp, fn)`
    - noisy_arr: `[S, K, 3, N]` for `(tp, fp, fn)`
    """
    prefix = "inner_" if inner else ""
    keys = (f"{prefix}tp", f"{prefix}fp", f"{prefix}fn")
    by_seed = {int(r["train_seed"]): r for r in counts[arm]}
    clean_list = []
    noisy_list = []
    for s in train_seeds:
        r = by_seed[int(s)]
        c_mat = np.stack([np.asarray(r["clean"][k], dtype=np.float64) for k in keys], axis=0)
        if keep_mask is not None:
            c_mat = c_mat[:, keep_mask]
        clean_list.append(c_mat)

        ns_mats = []
        for ns in noise_seeds:
            n_mat = np.stack([np.asarray(r["noisy"][str(ns)][k], dtype=np.float64) for k in keys], axis=0)
            if keep_mask is not None:
                n_mat = n_mat[:, keep_mask]
            ns_mats.append(n_mat)
        noisy_list.append(np.stack(ns_mats, axis=0))
    return np.stack(clean_list, axis=0), np.stack(noisy_list, axis=0)


def _compute_pair_audit(
    arm_a: str,
    arm_b: str,
    counts: Dict[str, List[Dict[str, Any]]],
    train_seeds: Sequence[int],
    noise_seeds: Sequence[str],
    n_resamples: int = 10000,
    practical_margin: float = 0.005,
    keep_mask: Optional[np.ndarray] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run full mathematical decomposition + 3 uncertainty estimators for (arm_a - arm_b)."""
    ac, an = _extract_arm_arrays(counts, arm_a, train_seeds, noise_seeds, keep_mask=keep_mask, inner=False)
    bc, bn = _extract_arm_arrays(counts, arm_b, train_seeds, noise_seeds, keep_mask=keep_mask, inner=False)
    ac_in, an_in = _extract_arm_arrays(counts, arm_a, train_seeds, noise_seeds, keep_mask=keep_mask, inner=True)
    bc_in, bn_in = _extract_arm_arrays(counts, arm_b, train_seeds, noise_seeds, keep_mask=keep_mask, inner=True)

    S, K, _, N = an.shape

    # 1. Exact per-(seed, noise_seed) Micro-F1 & denominators (2TP + FP + FN)
    f1_ac = _micro_f1(ac[:, 0].sum(axis=-1), ac[:, 1].sum(axis=-1), ac[:, 2].sum(axis=-1))  # [S]
    f1_bc = _micro_f1(bc[:, 0].sum(axis=-1), bc[:, 1].sum(axis=-1), bc[:, 2].sum(axis=-1))  # [S]
    f1_an = _micro_f1(an[:, :, 0].sum(axis=-1), an[:, :, 1].sum(axis=-1), an[:, :, 2].sum(axis=-1))  # [S, K]
    f1_bn = _micro_f1(bn[:, :, 0].sum(axis=-1), bn[:, :, 1].sum(axis=-1), bn[:, :, 2].sum(axis=-1))  # [S, K]

    f1_an_in = _micro_f1(an_in[:, :, 0].sum(axis=-1), an_in[:, :, 1].sum(axis=-1), an_in[:, :, 2].sum(axis=-1))
    f1_bn_in = _micro_f1(bn_in[:, :, 0].sum(axis=-1), bn_in[:, :, 1].sum(axis=-1), bn_in[:, :, 2].sum(axis=-1))

    denom_an = (2.0 * an[:, :, 0] + an[:, :, 1] + an[:, :, 2]).sum(axis=-1)  # [S, K]
    denom_bn = (2.0 * bn[:, :, 0] + bn[:, :, 1] + bn[:, :, 2]).sum(axis=-1)  # [S, K]

    # Equal-weighted seed means
    seed_deltas_clean = f1_ac - f1_bc                     # [S]
    seed_deltas_noisy = (f1_an - f1_bn).mean(axis=1)      # [S]
    seed_deltas_inner = (f1_an_in - f1_bn_in).mean(axis=1)  # [S]
    seed_D = seed_deltas_noisy - seed_deltas_clean        # [S]
    noise_deltas = (f1_an - f1_bn).mean(axis=0)           # [K]

    eq_clean = float(seed_deltas_clean.mean())
    eq_noisy = float(seed_deltas_noisy.mean())
    eq_inner = float(seed_deltas_inner.mean())
    eq_D = float(seed_D.mean())

    # Pooled-count Micro-F1 (what Pilot v1's _aggregate_paired_comparison computed!)
    pool_f1_ac = float(_micro_f1(ac[:, 0].sum(), ac[:, 1].sum(), ac[:, 2].sum()))
    pool_f1_bc = float(_micro_f1(bc[:, 0].sum(), bc[:, 1].sum(), bc[:, 2].sum()))
    pool_f1_an = float(_micro_f1(an[:, :, 0].sum(), an[:, :, 1].sum(), an[:, :, 2].sum()))
    pool_f1_bn = float(_micro_f1(bn[:, :, 0].sum(), bn[:, :, 1].sum(), bn[:, :, 2].sum()))
    pool_f1_an_in = float(_micro_f1(an_in[:, :, 0].sum(), an_in[:, :, 1].sum(), an_in[:, :, 2].sum()))
    pool_f1_bn_in = float(_micro_f1(bn_in[:, :, 0].sum(), bn_in[:, :, 1].sum(), bn_in[:, :, 2].sum()))

    pool_clean = pool_f1_ac - pool_f1_bc
    pool_noisy = pool_f1_an - pool_f1_bn
    pool_inner = pool_f1_an_in - pool_f1_bn_in
    pool_D = pool_noisy - pool_clean

    # Exact Leave-One-Seed-Out (LOO) sensitivity
    loo = {}
    if S > 1:
        for i, s in enumerate(train_seeds):
            rem = [j for j in range(S) if j != i]
            loo[f"drop_{s}"] = {
                "noisy_delta": float(seed_deltas_noisy[rem].mean()),
                "noisy_delta_pts": float(seed_deltas_noisy[rem].mean() * 100.0),
                "clean_delta_pts": float(seed_deltas_clean[rem].mean() * 100.0),
                "interaction_D_pts": float(seed_D[rem].mean() * 100.0),
            }

    # 2. Vectorized Paired Sentence Bootstrap (SAME sentence indices across clean, noisy, inner, all seeds!)
    rng = np.random.default_rng(seed)
    boot_eq_noisy = np.empty(n_resamples, dtype=np.float64)
    boot_eq_clean = np.empty(n_resamples, dtype=np.float64)
    boot_eq_inner = np.empty(n_resamples, dtype=np.float64)
    boot_eq_D = np.empty(n_resamples, dtype=np.float64)
    boot_pool_noisy = np.empty(n_resamples, dtype=np.float64)
    boot_pool_D = np.empty(n_resamples, dtype=np.float64)
    boot_per_seed_noisy = np.empty((S, n_resamples), dtype=np.float64)
    boot_hier_noisy = np.empty(n_resamples, dtype=np.float64)
    boot_hier_D = np.empty(n_resamples, dtype=np.float64)

    # Pre-flatten counts into [N, ...] for fast multinomial/index matrix multiply:
    # Using multinomial weights W [B_chunk, N] gives exact paired bootstrap via single BLAS matmul!
    ac_flat = ac.reshape(S * 3, N).T           # [N, S*3]
    bc_flat = bc.reshape(S * 3, N).T
    an_flat = an.reshape(S * K * 3, N).T       # [N, S*K*3]
    bn_flat = bn.reshape(S * K * 3, N).T
    an_in_flat = an_in.reshape(S * K * 3, N).T
    bn_in_flat = bn_in.reshape(S * K * 3, N).T

    probs_uniform = np.full(N, 1.0 / N, dtype=np.float64)
    chunk = 500
    for start in range(0, n_resamples, chunk):
        end = min(n_resamples, start + chunk)
        m = end - start
        # Exact paired sentence weights W ~ Multinomial(N, 1/N): shape [m, N]
        W = rng.multinomial(N, probs_uniform, size=m).astype(np.float64)

        # Single BLAS matmul gives exact per-seed/per-noise-seed summed (TP, FP, FN) for all m resamples!
        sac = (W @ ac_flat).reshape(m, S, 3)
        sbc = (W @ bc_flat).reshape(m, S, 3)
        san = (W @ an_flat).reshape(m, S, K, 3)
        sbn = (W @ bn_flat).reshape(m, S, K, 3)
        san_in = (W @ an_in_flat).reshape(m, S, K, 3)
        sbn_in = (W @ bn_in_flat).reshape(m, S, K, 3)

        # Equal-seed-weighted per-resample Micro-F1
        bf_ac = _micro_f1(sac[:, :, 0], sac[:, :, 1], sac[:, :, 2])  # [m, S]
        bf_bc = _micro_f1(sbc[:, :, 0], sbc[:, :, 1], sbc[:, :, 2])  # [m, S]
        bf_an = _micro_f1(san[:, :, :, 0], san[:, :, :, 1], san[:, :, :, 2])  # [m, S, K]
        bf_bn = _micro_f1(sbn[:, :, :, 0], sbn[:, :, :, 1], sbn[:, :, :, 2])  # [m, S, K]
        bf_an_in = _micro_f1(san_in[:, :, :, 0], san_in[:, :, :, 1], san_in[:, :, :, 2])
        bf_bn_in = _micro_f1(sbn_in[:, :, :, 0], sbn_in[:, :, :, 1], sbn_in[:, :, :, 2])

        bd_c = bf_ac - bf_bc                      # [m, S]
        bd_n_sk = bf_an - bf_bn                   # [m, S, K]
        bd_n_s = bd_n_sk.mean(axis=2)             # [m, S]
        bd_in_s = (bf_an_in - bf_bn_in).mean(axis=2)  # [m, S]

        boot_per_seed_noisy[:, start:end] = bd_n_s.T
        boot_eq_clean[start:end] = bd_c.mean(axis=1)
        boot_eq_noisy[start:end] = bd_n_s.mean(axis=1)
        boot_eq_inner[start:end] = bd_in_s.mean(axis=1)
        boot_eq_D[start:end] = (bd_n_s - bd_c).mean(axis=1)

        # Pooled-count Micro-F1 (Pilot v1 original estimator)
        p_ac = _micro_f1(sac[:, :, 0].sum(axis=1), sac[:, :, 1].sum(axis=1), sac[:, :, 2].sum(axis=1))
        p_bc = _micro_f1(sbc[:, :, 0].sum(axis=1), sbc[:, :, 1].sum(axis=1), sbc[:, :, 2].sum(axis=1))
        p_an = _micro_f1(san[:, :, :, 0].sum(axis=(1, 2)), san[:, :, :, 1].sum(axis=(1, 2)), san[:, :, :, 2].sum(axis=(1, 2)))
        p_bn = _micro_f1(sbn[:, :, :, 0].sum(axis=(1, 2)), sbn[:, :, :, 1].sum(axis=(1, 2)), sbn[:, :, :, 2].sum(axis=(1, 2)))
        boot_pool_noisy[start:end] = p_an - p_bn
        boot_pool_D[start:end] = (p_an - p_bn) - (p_ac - p_bc)

        # MultiBERTs-style Hierarchical Multi-Bootstrap: resample sentences AND train seeds AND noise seeds!
        s_idx = rng.integers(0, S, size=(m, S))   # [m, S]
        k_idx = rng.integers(0, K, size=(m, K))   # [m, K]
        row_idx = np.arange(m)[:, None, None]
        hier_dn = bd_n_sk[row_idx, s_idx[:, :, None], k_idx[:, None, :]].mean(axis=(1, 2))
        hier_dc = bd_c[np.arange(m)[:, None], s_idx].mean(axis=1)
        boot_hier_noisy[start:end] = hier_dn
        boot_hier_D[start:end] = hier_dn - hier_dc

    def _ci_pack(obs: float, dist: np.ndarray) -> Dict[str, Any]:
        lo = float(np.quantile(dist, 0.025))
        hi = float(np.quantile(dist, 0.975))
        return {
            "observed": round(obs, 6),
            "ci_low": round(lo, 6),
            "ci_high": round(hi, 6),
            "observed_pts": round(obs * 100.0, 3),
            "ci_low_pts": round(lo * 100.0, 3),
            "ci_high_pts": round(hi * 100.0, 3),
            "verdict_delta_0p005": classify_equivalence_verdict(lo, hi, practical_margin=practical_margin),
        }

    per_seed_ci = {}
    for i, s in enumerate(train_seeds):
        per_seed_ci[str(s)] = _ci_pack(float(seed_deltas_noisy[i]), boot_per_seed_noisy[i])

    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n_sentences": int(N),
        "practical_margin": practical_margin,
        "practical_margin_pts": practical_margin * 100.0,
        "denominator_weighting_audit": {
            "per_seed_denom_a_noisy": {str(s): round(float(denom_an[i].mean()), 1) for i, s in enumerate(train_seeds)},
            "per_seed_denom_b_noisy": {str(s): round(float(denom_bn[i].mean()), 1) for i, s in enumerate(train_seeds)},
            "equal_seed_mean_noisy_pts": round(eq_noisy * 100.0, 4),
            "pooled_count_noisy_pts": round(pool_noisy * 100.0, 4),
            "pooling_discrepancy_pts": round((pool_noisy - eq_noisy) * 100.0, 4),
            "equal_seed_mean_clean_pts": round(eq_clean * 100.0, 4),
            "pooled_count_clean_pts": round(pool_clean * 100.0, 4),
            "equal_seed_mean_inner_pts": round(eq_inner * 100.0, 4),
            "pooled_count_inner_pts": round(pool_inner * 100.0, 4),
        },
        "equal_seed_sentence_bootstrap": {
            "clean": _ci_pack(eq_clean, boot_eq_clean),
            "noisy_p20": _ci_pack(eq_noisy, boot_eq_noisy),
            "inner_p20": _ci_pack(eq_inner, boot_eq_inner),
            "interaction_D": _ci_pack(eq_D, boot_eq_D),
        },
        "pooled_count_sentence_bootstrap": {
            "noisy_p20": _ci_pack(pool_noisy, boot_pool_noisy),
            "interaction_D": _ci_pack(pool_D, boot_pool_D),
        },
        "hierarchical_multi_bootstrap_multiberts": {
            "noisy_p20": _ci_pack(eq_noisy, boot_hier_noisy),
            "interaction_D": _ci_pack(eq_D, boot_hier_D),
        },
        "per_train_seed_sentence_ci_p20": per_seed_ci,
        "training_seed_summary_p20": summarize_seeds(seed_deltas_noisy.tolist()),
        "noise_seed_summary_p20": {
            "per_noise_seed_pts": {str(ns): round(float(noise_deltas[k] * 100.0), 4) for k, ns in enumerate(noise_seeds)},
            **summarize_seeds(noise_deltas.tolist()),
        },
        "leave_one_seed_out": loo,
    }


def compute_adaptation_x_spiking_interaction(
    counts: Dict[str, List[Dict[str, Any]]],
    train_seeds: Sequence[int],
    noise_seeds: Sequence[str],
    n_resamples: int = 10000,
    practical_margin: float = 0.005,
    keep_mask: Optional[np.ndarray] = None,
    seed: int = 99,
) -> Dict[str, Any]:
    """Compute 2x2 interaction I = (hard_carry - lif_hard_carry) - (soft_carry - lif_soft_carry)."""
    hc, hn = _extract_arm_arrays(counts, "hard_carry", train_seeds, noise_seeds, keep_mask=keep_mask)
    lhc, lhn = _extract_arm_arrays(counts, "lif_hard_carry", train_seeds, noise_seeds, keep_mask=keep_mask)
    sc, sn = _extract_arm_arrays(counts, "soft_carry", train_seeds, noise_seeds, keep_mask=keep_mask)
    lsc, lsn = _extract_arm_arrays(counts, "lif_soft_carry", train_seeds, noise_seeds, keep_mask=keep_mask)

    S, K, _, N = hn.shape
    f_hn = _micro_f1(hn[:, :, 0].sum(-1), hn[:, :, 1].sum(-1), hn[:, :, 2].sum(-1))
    f_lhn = _micro_f1(lhn[:, :, 0].sum(-1), lhn[:, :, 1].sum(-1), lhn[:, :, 2].sum(-1))
    f_sn = _micro_f1(sn[:, :, 0].sum(-1), sn[:, :, 1].sum(-1), sn[:, :, 2].sum(-1))
    f_lsn = _micro_f1(lsn[:, :, 0].sum(-1), lsn[:, :, 1].sum(-1), lsn[:, :, 2].sum(-1))

    f_hc = _micro_f1(hc[:, 0].sum(-1), hc[:, 1].sum(-1), hc[:, 2].sum(-1))
    f_lhc = _micro_f1(lhc[:, 0].sum(-1), lhc[:, 1].sum(-1), lhc[:, 2].sum(-1))
    f_sc = _micro_f1(sc[:, 0].sum(-1), sc[:, 1].sum(-1), sc[:, 2].sum(-1))
    f_lsc = _micro_f1(lsc[:, 0].sum(-1), lsc[:, 1].sum(-1), lsc[:, 2].sum(-1))

    per_seed_noisy = ((f_hn - f_lhn) - (f_sn - f_lsn)).mean(axis=1)  # [S]
    per_seed_clean = (f_hc - f_lhc) - (f_sc - f_lsc)                 # [S]

    obs_noisy = float(per_seed_noisy.mean())
    obs_clean = float(per_seed_clean.mean())

    rng = np.random.default_rng(seed)
    probs_uniform = np.full(N, 1.0 / N, dtype=np.float64)
    hn_f, lhn_f = hn.reshape(S * K * 3, N).T, lhn.reshape(S * K * 3, N).T
    sn_f, lsn_f = sn.reshape(S * K * 3, N).T, lsn.reshape(S * K * 3, N).T
    hc_f, lhc_f = hc.reshape(S * 3, N).T, lhc.reshape(S * 3, N).T
    sc_f, lsc_f = sc.reshape(S * 3, N).T, lsc.reshape(S * 3, N).T

    boot_eq_n = np.empty(n_resamples, dtype=np.float64)
    boot_eq_c = np.empty(n_resamples, dtype=np.float64)
    boot_hier_n = np.empty(n_resamples, dtype=np.float64)

    chunk = 500
    for start in range(0, n_resamples, chunk):
        end = min(n_resamples, start + chunk)
        m = end - start
        W = rng.multinomial(N, probs_uniform, size=m).astype(np.float64)

        def _bf_n(flat_mat):
            arr = (W @ flat_mat).reshape(m, S, K, 3)
            return _micro_f1(arr[:, :, :, 0], arr[:, :, :, 1], arr[:, :, :, 2])

        def _bf_c(flat_mat):
            arr = (W @ flat_mat).reshape(m, S, 3)
            return _micro_f1(arr[:, :, 0], arr[:, :, 1], arr[:, :, 2])

        inter_sk = (_bf_n(hn_f) - _bf_n(lhn_f)) - (_bf_n(sn_f) - _bf_n(lsn_f))  # [m, S, K]
        inter_c = (_bf_c(hc_f) - _bf_c(lhc_f)) - (_bf_c(sc_f) - _bf_c(lsc_f))   # [m, S]

        boot_eq_n[start:end] = inter_sk.mean(axis=(1, 2))
        boot_eq_c[start:end] = inter_c.mean(axis=1)

        s_idx = rng.integers(0, S, size=(m, S))
        k_idx = rng.integers(0, K, size=(m, K))
        boot_hier_n[start:end] = inter_sk[np.arange(m)[:, None, None], s_idx[:, :, None], k_idx[:, None, :]].mean(axis=(1, 2))

    def _pack(obs: float, dist: np.ndarray) -> Dict[str, Any]:
        lo, hi = float(np.quantile(dist, 0.025)), float(np.quantile(dist, 0.975))
        return {
            "observed": round(obs, 6),
            "ci_low": round(lo, 6),
            "ci_high": round(hi, 6),
            "observed_pts": round(obs * 100.0, 3),
            "ci_low_pts": round(lo * 100.0, 3),
            "ci_high_pts": round(hi * 100.0, 3),
            "verdict_delta_0p005": classify_equivalence_verdict(lo, hi, practical_margin=practical_margin),
        }

    return {
        "formula": "(hard_carry - lif_hard_carry) - (soft_carry - lif_soft_carry)",
        "per_seed_noisy_pts": {str(s): round(float(per_seed_noisy[i] * 100.0), 3) for i, s in enumerate(train_seeds)},
        "per_seed_clean_pts": {str(s): round(float(per_seed_clean[i] * 100.0), 3) for i, s in enumerate(train_seeds)},
        "equal_seed_sentence_bootstrap_noisy": _pack(obs_noisy, boot_eq_n),
        "equal_seed_sentence_bootstrap_clean": _pack(obs_clean, boot_eq_c),
        "hierarchical_multi_bootstrap_noisy": _pack(obs_noisy, boot_hier_n),
    }


def audit_raw_wojood_pre_bio_and_overlaps(
    data_dir: Path,
    train_subset_size: int = 2048,
    train_subset_seed: int = 42,
) -> Dict[str, Any]:
    """Audit raw Wojood CSV/CoNLL files BEFORE BIO conversion & exact overlaps across train/val/test."""
    from src.data.wojood_loader import _parse_single_token_tags, load_wojood_splits

    splits, _ = load_wojood_splits(data_dir=str(data_dir), ner_mode="nested")
    train_all = splits["train"]
    val_all = splits["validation"]
    test_all = splits.get("test", [])

    # 1. Exact reconstruction of Pilot v1's 2,048-sentence training subset
    rng_sub = random.Random(train_subset_seed)
    chosen_idx = sorted(rng_sub.sample(range(len(train_all)), min(train_subset_size, len(train_all))))
    train_sub_texts = {" ".join(train_all[i].tokens) for i in chosen_idx}

    val_texts = [" ".join(ex.tokens) for ex in val_all]
    overlap_val_indices_pilot = [i for i, t in enumerate(val_texts) if t in train_sub_texts]

    # 2. Full-split exact text overlap across ALL 23,125 train / 3,304 val / 6,606 test
    train_full_texts = {" ".join(ex.tokens) for ex in train_all}
    val_text_set = set(val_texts)
    test_texts = [" ".join(ex.tokens) for ex in test_all]

    val_in_train_full = [i for i, t in enumerate(val_texts) if t in train_full_texts]
    test_in_train_full = [i for i, t in enumerate(test_texts) if t in train_full_texts]
    test_in_val_full = [i for i, t in enumerate(test_texts) if t in val_text_set]

    # 3. Raw pre-BIO tag audit on CSV files: check if any token has duplicate entity types BEFORE span extraction
    pre_bio_audit: Dict[str, Any] = {}
    for split_name, fname in (("train", "train.csv"), ("validation", "val.csv"), ("test", "test.csv")):
        fpath = data_dir / fname
        if not fpath.exists():
            continue
        tokens_checked = 0
        tokens_with_same_type_dup = 0
        same_type_examples: List[Dict[str, Any]] = []
        with open(fpath, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row_i, row in enumerate(reader):
                tag_val = (
                    row.get("tags") or row.get("nested_tags") or row.get("ner_tags") or row.get("flat_tags") or "O"
                )
                parsed = _parse_single_token_tags(tag_val)
                tokens_checked += 1
                etypes = [t.split("-", 1)[1] for t in parsed if "-" in t]
                if len(etypes) != len(set(etypes)):
                    tokens_with_same_type_dup += 1
                    if len(same_type_examples) < 5:
                        same_type_examples.append({"row": row_i, "token": row.get("token"), "raw_tags": tag_val})
        pre_bio_audit[split_name] = {
            "tokens_checked": tokens_checked,
            "tokens_with_same_type_duplicate_tags": tokens_with_same_type_dup,
            "sample_cases": same_type_examples,
        }

    return {
        "split_sizes": {"train": len(train_all), "validation": len(val_all), "test": len(test_all)},
        "pilot_2048_vs_val_exact_overlap": {
            "count": len(overlap_val_indices_pilot),
            "pct_of_val": round(100.0 * len(overlap_val_indices_pilot) / max(1, len(val_all)), 3),
            "val_indices": overlap_val_indices_pilot,
            "val_sentence_ids": [f"val_{i:05d}" for i in overlap_val_indices_pilot],
        },
        "full_split_exact_overlaps": {
            "val_in_full_train_count": len(val_in_train_full),
            "val_in_full_train_pct": round(100.0 * len(val_in_train_full) / max(1, len(val_all)), 3),
            "test_in_full_train_count": len(test_in_train_full),
            "test_in_full_train_pct": round(100.0 * len(test_in_train_full) / max(1, len(test_all)), 3),
            "test_in_val_count": len(test_in_val_full),
            "test_in_val_pct": round(100.0 * len(test_in_val_full) / max(1, len(test_all)), 3),
        },
        "pre_bio_raw_csv_same_type_audit": pre_bio_audit,
    }


def run_audit(
    counts_gz_path: Path,
    output_dir: Path,
    wojood_data_dir: Optional[Path] = None,
    n_resamples: int = 10000,
    practical_margin: float = 0.005,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = load_pilot_counts(counts_gz_path)
    train_seeds = sorted(int(r["train_seed"]) for r in counts["hard_carry"])
    noise_seeds = sorted(counts["hard_carry"][0]["noisy"].keys())

    pairing = verify_paired_sentence_ids(counts, noise_seeds)

    key_pairs = [
        ("hard_carry", "soft_carry", "PRIMARY"),
        ("hard_carry", "hard_reset", "EXPLORATORY"),
        ("soft_carry", "soft_reset", "EXPLORATORY"),
        ("hard_reset", "soft_reset", "EXPLORATORY"),
        ("hard_carry", "spikes_only", "EXPLORATORY"),
        ("hard_carry", "lif_hard_carry", "EXPLORATORY"),
        ("soft_carry", "lif_soft_carry", "EXPLORATORY"),
        ("hard_carry", "linear_focal", "EXPLORATORY"),
        ("hard_carry", "mlp_matched", "EXPLORATORY"),
        ("hard_carry", "dual_gru_matched", "EXPLORATORY"),
        ("hard_carry", "dual_lstm_matched", "EXPLORATORY"),
        ("hard_carry", "self_attn_matched", "EXPLORATORY"),
        ("soft_carry", "dual_gru_matched", "EXPLORATORY"),
    ]

    full_val_comparisons: Dict[str, Any] = {}
    for a, b, role in key_pairs:
        if a in counts and b in counts:
            res = _compute_pair_audit(
                a, b, counts, train_seeds, noise_seeds,
                n_resamples=n_resamples, practical_margin=practical_margin, keep_mask=None,
            )
            res["comparison_role"] = role
            full_val_comparisons[f"{a}_vs_{b}"] = res

    adapt_x_spike_full = compute_adaptation_x_spiking_interaction(
        counts, train_seeds, noise_seeds, n_resamples=n_resamples, practical_margin=practical_margin, keep_mask=None
    )

    report: Dict[str, Any] = {
        "counts_source": str(counts_gz_path),
        "train_seeds": train_seeds,
        "noise_seeds": noise_seeds,
        "practical_margin": practical_margin,
        "practical_margin_pts": practical_margin * 100.0,
        "pairing_verification": pairing,
        "full_val_3304": {
            "comparisons": full_val_comparisons,
            "adaptation_x_spiking_interaction": adapt_x_spike_full,
        },
    }

    # Optional raw Wojood CSV overlap & pre-BIO audit + N=3,213 de-overlapped re-evaluation
    if wojood_data_dir is not None and wojood_data_dir.exists():
        data_audit = audit_raw_wojood_pre_bio_and_overlaps(wojood_data_dir)
        report["raw_wojood_data_audit"] = data_audit

        ref_ids = counts["hard_carry"][0]["clean"]["sentence_ids"]
        overlap_id_set = set(data_audit["pilot_2048_vs_val_exact_overlap"]["val_sentence_ids"])
        # Strict ID verification: NEVER guess row deletion!
        if len(ref_ids) != data_audit["split_sizes"]["validation"]:
            raise AssertionError("Validation length mismatch between counts and Wojood val.csv; refusing deletion.")
        keep_mask = np.array([sid not in overlap_id_set for sid in ref_ids], dtype=bool)
        assert int((~keep_mask).sum()) == len(overlap_id_set)

        dedup_comparisons: Dict[str, Any] = {}
        for a, b, role in key_pairs:
            if a in counts and b in counts:
                res = _compute_pair_audit(
                    a, b, counts, train_seeds, noise_seeds,
                    n_resamples=n_resamples, practical_margin=practical_margin, keep_mask=keep_mask,
                )
                res["comparison_role"] = role
                dedup_comparisons[f"{a}_vs_{b}"] = res

        adapt_x_spike_dedup = compute_adaptation_x_spiking_interaction(
            counts, train_seeds, noise_seeds, n_resamples=n_resamples, practical_margin=practical_margin, keep_mask=keep_mask
        )
        report["dedup_val_3213"] = {
            "n_excluded": int((~keep_mask).sum()),
            "n_kept": int(keep_mask.sum()),
            "comparisons": dedup_comparisons,
            "adaptation_x_spiking_interaction": adapt_x_spike_dedup,
        }

    out_path = output_dir / "stage0_statistical_audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Stage-0 Statistical & Data Audit for Wojood Pilot v1")
    parser.add_argument(
        "--counts_gz",
        type=str,
        default="results/pilot_wojood_falsification_v1/paired_sentence_counts.json.gz",
    )
    parser.add_argument("--wojood_data_dir", type=str, default=None)
    parser.add_argument("--n_resamples", type=int, default=10000)
    parser.add_argument("--practical_margin", type=float, default=0.005)
    parser.add_argument("--output_dir", type=str, default="results/audit_pilot_v1")
    args = parser.parse_args()

    rep = run_audit(
        counts_gz_path=Path(args.counts_gz),
        output_dir=Path(args.output_dir),
        wojood_data_dir=Path(args.wojood_data_dir) if args.wojood_data_dir else None,
        n_resamples=args.n_resamples,
        practical_margin=args.practical_margin,
    )

    p = rep["full_val_3304"]["comparisons"]["hard_carry_vs_soft_carry"]
    print("=== STAGE-0 INDEPENDENT STATISTICAL AUDIT (Pilot v1, N=3304) ===")
    print("Pairing verified:", rep["pairing_verification"])
    print("\n1) PRIMARY: hard_carry vs soft_carry — Denominator Weighting Audit:")
    print(json.dumps(p["denominator_weighting_audit"], indent=2))
    print("\n2) PRIMARY Uncertainty Comparison (p=0.20, delta=0.50 pts):")
    print("   Pooled-count sentence CI:       ", p["pooled_count_sentence_bootstrap"]["noisy_p20"])
    print("   Equal-seed sentence CI:         ", p["equal_seed_sentence_bootstrap"]["noisy_p20"])
    print("   Hierarchical Multi-Bootstrap CI:", p["hierarchical_multi_bootstrap_multiberts"]["noisy_p20"])
    print("   Per-seed sentence CIs:          ", p["per_train_seed_sentence_ci_p20"])
    print("   Noise-seed variance:            ", p["noise_seed_summary_p20"])
    print("   LOO sensitivity:                ", p["leave_one_seed_out"])
    print("\n3) Adaptation x Spiking 2x2 Interaction:")
    print(json.dumps(rep["full_val_3304"]["adaptation_x_spiking_interaction"], indent=2))
    print("\n4) ALL 13 COMPARISONS — Equal-Seed Sentence CI vs Hierarchical Multi-Bootstrap CI vs Interaction D CI vs Inner CI:")
    for k, c in rep["full_val_3304"]["comparisons"].items():
        eq = c["equal_seed_sentence_bootstrap"]["noisy_p20"]
        hi = c["hierarchical_multi_bootstrap_multiberts"]["noisy_p20"]
        di = c["equal_seed_sentence_bootstrap"]["interaction_D"]
        inn = c["equal_seed_sentence_bootstrap"]["inner_p20"]
        print(
            f"  [{c['comparison_role'][:4]}] {k:32s} | eq:{eq['observed_pts']:+5.2f}[{eq['ci_low_pts']:+5.2f},{eq['ci_high_pts']:+5.2f}]({eq['verdict_delta_0p005'][:5]}) "
            f"| hier:[{hi['ci_low_pts']:+5.2f},{hi['ci_high_pts']:+5.2f}]({hi['verdict_delta_0p005'][:5]}) "
            f"| D:{di['observed_pts']:+5.2f}[{di['ci_low_pts']:+5.2f},{di['ci_high_pts']:+5.2f}] "
            f"| in:{inn['observed_pts']:+5.2f}[{inn['ci_low_pts']:+5.2f},{inn['ci_high_pts']:+5.2f}]"
        )
    if "dedup_val_3213" in rep:
        d = rep["dedup_val_3213"]
        print(f"\n5) DE-OVERLAPPED RE-EVALUATION (N={d['n_kept']}, excluded={d['n_excluded']}):")
        dp = d["comparisons"]["hard_carry_vs_soft_carry"]
        print("   Primary eq CI (3213):", dp["equal_seed_sentence_bootstrap"]["noisy_p20"])
        print("   Primary hier CI (3213):", dp["hierarchical_multi_bootstrap_multiberts"]["noisy_p20"])
        print("   Full-split overlaps:", rep["raw_wojood_data_audit"]["full_split_exact_overlaps"])
        print("   Pre-BIO raw CSV audit:", rep["raw_wojood_data_audit"]["pre_bio_raw_csv_same_type_audit"])


if __name__ == "__main__":
    main()
