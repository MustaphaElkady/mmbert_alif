"""Stage-0 Statistical Audit & Confirmatory Protocol Acceptance Tests."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from src.eval.audit_wojood_pilot_v1 import (
    _compute_pair_audit,
    audit_raw_wojood_pre_bio_and_overlaps,
    compute_adaptation_x_spiking_interaction,
    run_audit,
    verify_paired_sentence_ids,
)
from src.eval.wojood_confirmatory_ft import run_confirmatory_ft


def _make_synthetic_counts(seed_specs: dict) -> dict:
    """Build paired sentence counts for synthetic multi-seed verification."""
    out = {}
    for arm, per_seed in seed_specs.items():
        runs = []
        for tseed, (c_tp, c_fp, c_fn, n_tp, n_fp, n_fn) in per_seed.items():
            sids = [f"val_{i:05d}" for i in range(len(c_tp))]
            runs.append(
                {
                    "train_seed": tseed,
                    "clean": {
                        "sentence_ids": sids,
                        "tp": list(c_tp), "fp": list(c_fp), "fn": list(c_fn),
                        "inner_tp": list(c_tp), "inner_fp": list(c_fp), "inner_fn": list(c_fn),
                    },
                    "noisy": {
                        "301": {
                            "sentence_ids": sids,
                            "tp": list(n_tp), "fp": list(n_fp), "fn": list(n_fn),
                            "inner_tp": list(n_tp), "inner_fp": list(n_fp), "inner_fn": list(n_fn),
                        },
                        "302": {
                            "sentence_ids": sids,
                            "tp": list(n_tp), "fp": list(n_fp), "fn": list(n_fn),
                            "inner_tp": list(n_tp), "inner_fp": list(n_fp), "inner_fn": list(n_fn),
                        },
                    },
                }
            )
        out[arm] = runs
    return out


def test_stage0_pooled_vs_equal_seed_discrepancy_and_hierarchical_ci():
    """Verify denominator-weighting discrepancy AND that hierarchical CI widens to INCONCLUSIVE on conflicting seeds."""
    # Seed 42 has huge denominator (many FP) where arm_a < arm_b; Seed 202 has smaller denominator where arm_a > arm_b
    counts = _make_synthetic_counts(
        {
            "hard_carry": {
                42: ([5, 5, 5, 5], [10, 10, 10, 10], [5, 5, 5, 5], [4, 4, 4, 4], [12, 12, 12, 12], [6, 6, 6, 6]),
                102: ([5, 5, 5, 5], [2, 2, 2, 2], [5, 5, 5, 5], [5, 5, 5, 5], [2, 2, 2, 2], [5, 5, 5, 5]),
                202: ([6, 6, 6, 6], [1, 1, 1, 1], [4, 4, 4, 4], [6, 6, 6, 6], [1, 1, 1, 1], [4, 4, 4, 4]),
            },
            "soft_carry": {
                42: ([6, 6, 6, 6], [9, 9, 9, 9], [4, 4, 4, 4], [6, 6, 6, 6], [10, 10, 10, 10], [4, 4, 4, 4]),
                102: ([5, 5, 5, 5], [2, 2, 2, 2], [5, 5, 5, 5], [5, 5, 5, 5], [2, 2, 2, 2], [5, 5, 5, 5]),
                202: ([5, 5, 5, 5], [1, 1, 1, 1], [5, 5, 5, 5], [4, 4, 4, 4], [1, 1, 1, 1], [6, 6, 6, 6]),
            },
        }
    )
    pair_chk = verify_paired_sentence_ids(counts, ["301", "302"])
    assert pair_chk["verified_identical_pairing"] is True

    res = _compute_pair_audit(
        "hard_carry", "soft_carry", counts, [42, 102, 202], ["301", "302"], n_resamples=1000, practical_margin=0.005
    )
    dw = res["denominator_weighting_audit"]
    # Because seed 42 has larger denominator where hard < soft, pooled must be strictly less than equal-seed mean
    assert dw["pooled_count_noisy_pts"] < dw["equal_seed_mean_noisy_pts"]
    # Hierarchical CI must be strictly wider than equal-seed sentence-only CI
    eq_w = res["equal_seed_sentence_bootstrap"]["noisy_p20"]["ci_high"] - res["equal_seed_sentence_bootstrap"]["noisy_p20"]["ci_low"]
    hi_w = res["hierarchical_multi_bootstrap_multiberts"]["noisy_p20"]["ci_high"] - res["hierarchical_multi_bootstrap_multiberts"]["noisy_p20"]["ci_low"]
    assert hi_w > eq_w
    assert res["hierarchical_multi_bootstrap_multiberts"]["noisy_p20"]["verdict_delta_0p005"] == "INCONCLUSIVE"


def test_stage0_adaptation_x_spiking_interaction_and_pre_bio_csv_audit(tmp_path: Path):
    """Verify 2x2 interaction CI + raw CSV pre-BIO duplicate same-type detector + strict overlap exclusion."""
    # Build tiny synthetic Wojood CSVs with 1 overlapping sentence + 1 same-type duplicate raw tag
    for fname, rows in (
        (
            "train.csv",
            [
                ("s1", "في", "O"),
                ("s1", "القاهرة", "B-GPE"),
                ("s2", "جامعة", "B-ORG B-ORG"),
                ("s2", "مصر", "I-ORG B-GPE"),
            ],
        ),
        (
            "val.csv",
            [
                ("v1", "في", "O"),
                ("v1", "القاهرة", "B-GPE"),
                ("v2", "تونس", "B-GPE"),
            ],
        ),
        (
            "test.csv",
            [
                ("t1", "الرباط", "B-GPE"),
            ],
        ),
    ):
        with open(tmp_path / fname, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["global_sentence_id", "token", "tags"])
            w.writerows(rows)

    audit = audit_raw_wojood_pre_bio_and_overlaps(tmp_path, train_subset_size=2, train_subset_seed=42)
    assert audit["pilot_2048_vs_val_exact_overlap"]["count"] == 1
    assert audit["pilot_2048_vs_val_exact_overlap"]["val_sentence_ids"] == ["val_00000"]
    assert audit["full_split_exact_overlaps"]["val_in_full_train_count"] == 1
    assert audit["full_split_exact_overlaps"]["test_in_full_train_count"] == 0
    assert audit["pre_bio_raw_csv_same_type_audit"]["train"]["tokens_with_same_type_duplicate_tags"] == 1

    # Verify strict ID verification refuses mismatched length counts
    bad_counts = _make_synthetic_counts(
        {
            "hard_carry": {42: ([1, 1, 1], [0, 0, 0], [0, 0, 0], [1, 1, 1], [0, 0, 0], [0, 0, 0])},
            "soft_carry": {42: ([1, 1, 1], [0, 0, 0], [0, 0, 0], [1, 1, 1], [0, 0, 0], [0, 0, 0])},
            "lif_hard_carry": {42: ([1, 1, 1], [0, 0, 0], [0, 0, 0], [1, 1, 1], [0, 0, 0], [0, 0, 0])},
            "lif_soft_carry": {42: ([1, 1, 1], [0, 0, 0], [0, 0, 0], [1, 1, 1], [0, 0, 0], [0, 0, 0])},
        }
    )
    bad_gz = tmp_path / "bad_counts.json.gz"
    with gzip.open(bad_gz, "wt", encoding="utf-8") as gz:
        json.dump(bad_counts, gz)
    with pytest.raises(AssertionError):
        run_audit(bad_gz, tmp_path / "out_bad", wojood_data_dir=tmp_path, n_resamples=100)

    # Verify 2x2 interaction works cleanly on valid 4-arm counts
    inter = compute_adaptation_x_spiking_interaction(bad_counts, [42], ["301", "302"], n_resamples=200)
    assert abs(inter["equal_seed_sentence_bootstrap_noisy"]["observed"]) < 1e-6


def test_confirmatory_ft_dry_run_all_four_arms(tmp_path: Path):
    """Verify confirmatory Full Fine-Tuning runner across hard_carry, soft_carry, dual_gru_matched, linear_focal."""
    for arm in ("hard_carry", "soft_carry", "dual_gru_matched", "linear_focal"):
        args = argparse.Namespace(
            arm=arm,
            config=None,
            hardware_config="configs/kaggle_t4x2.yaml",
            model_name_or_path="dummy",
            attn_implementation="sdpa",
            freeze_embeddings=True,
            gradient_checkpointing=False,
            fp16=False,
            max_length=48,
            epochs=1,
            batch_size=4,
            eval_batch_size=4,
            grad_accum=1,
            lr=2e-5,
            head_lr=2e-4,
            weight_decay=0.01,
            warmup_ratio=0.1,
            dropout=0.1,
            pos_weight=2.0,
            focal_gamma=1.0,
            pred_threshold=0.5,
            branch_hidden_dim=16,
            fused_dim=32,
            seed=42,
            noise_prob=0.20,
            noise_seeds=[301, 302],
            dedup_train_against_val=False,
            open_test_set=False,
            output_dir=str(tmp_path / "conf_ft"),
            hf_backup_repo=None,
            dry_run=True,
            tiny_dummy_model=True,
        )
        res = run_confirmatory_ft(args)
        assert res["test_opened"] is False
        assert res["param_breakdown"]["backbone_frozen_params"] > 0
        assert res["param_breakdown"]["backbone_trainable_params"] > 0
        assert (tmp_path / "conf_ft" / f"{arm}_seed42" / "paired_sentence_counts.json.gz").exists()
