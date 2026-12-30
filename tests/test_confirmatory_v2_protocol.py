"""Acceptance Tests & Seed-42 Technical Dry-Run for Finalized Wojood 1.1 Confirmatory v2 Protocol (5 Arms)."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

from src.data.wojood_loader import WojoodExample
from src.eval.wojood_confirmatory_ft import run_confirmatory_ft
from src.eval.wojood_data_manifest import (
    audit_same_type_entity_loss_on_examples,
    build_wojood_data_manifest,
    compute_dataset_fingerprints,
    extract_raw_spans_with_same_type_stack,
)
from src.models.heads.control_heads import build_pilot_ner_head

FIVE_CONFIRMATORY_ARMS = (
    "hard_carry",
    "soft_carry",
    "dual_gru_matched",
    "dual_lstm_matched",
    "linear_focal",
)


def test_v2_dual_normalization_policies_and_conflicts(tmp_path: Path):
    """Point 2: Verify conservative vs extended normalization policies & conflict tracking."""
    # Train has "في القاهرة" (with taa marbuta) + "فِي القَاهِرة" (diacritic variant -> matches conservative & extended!)
    train_rows = [
        ("tr1", "في", "O"), ("tr1", "القاهرة", "B-GPE"),
        ("tr2", "فِي", "O"), ("tr2", "القَاهِرة", "O"),           # matches conservative + extended, conflicting label!
        ("tr3", "جامعة", "B-ORG"), ("tr3", "مصر", "I-ORG"),
    ]
    # Val has "في القاهره" (taa marbuta -> haa: matches EXTENDED only, NOT conservative!) + unique clean sentence
    val_rows = [
        ("v1", "في", "O"), ("v1", "القاهره", "B-GPE"),           # matches extended ONLY!
        ("v2", "مدينة", "O"), ("v2", "الرباط", "B-GPE"),         # unique clean
    ]
    # Test has 1 exact in train, 1 diacritic in val-only (matches conservative & extended), 1 unique clean
    test_rows = [
        ("te1", "جامعة", "B-ORG"), ("te1", "مصر", "I-ORG"),      # in train (both policies)
        ("te2", "مَدينة", "O"), ("te2", "الرباط", "B-GPE"),      # in val only (both policies)
        ("te3", "تونس", "B-GPE"), ("te3", "الخضراء", "O"),       # clean in both policies
    ]
    for fname, rows in (("train.csv", train_rows), ("val.csv", val_rows), ("test.csv", test_rows)):
        with open(tmp_path / fname, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["global_sentence_id", "token", "tags"])
            w.writerows(rows)

    manifest = build_wojood_data_manifest(tmp_path, tmp_path / "manifest.json")
    assert manifest["normalization_policies"] == ["conservative", "extended"]
    assert manifest["official_split_sizes"] == {"train": 3, "validation": 2, "test": 3}

    # Conservative: v1 ("القاهره") does NOT match tr1 ("القاهرة") -> 0 excluded in val!
    val_cons = manifest["cross_split_deoverlap_by_policy"]["conservative"]["validation"]
    val_ext = manifest["cross_split_deoverlap_by_policy"]["extended"]["validation"]
    assert val_cons["excluded_in_train_count"] == 0 and val_cons["deoverlapped_count"] == 2
    assert val_ext["excluded_in_train_count"] == 1 and val_ext["deoverlapped_count"] == 1

    # Both policies exclude te1 (in train) and te2 (in val-only) from test
    for pol in ("conservative", "extended"):
        t_ov = manifest["cross_split_deoverlap_by_policy"][pol]["test"]
        assert t_ov["excluded_in_train_count"] == 1
        assert t_ov["excluded_in_val_only_count"] == 1
        assert t_ov["deoverlapped_count"] == 1
        assert manifest["within_split_duplicates_by_policy"][pol]["train"]["conflicting_annotation_groups"] == 1


def test_v2_entity_level_nested_preservation_stats():
    """Point 3: Quantify raw count, recoverable same-type nested, lost, and boundary mismatches."""
    ex = WojoodExample(
        example_id="same_type_01",
        tokens=["رئيس", "جامعة", "بيرزيت"],
        token_tags=[["B-ORG"], ["I-ORG", "B-ORG"], ["I-ORG", "I-ORG", "B-GPE"]],
        gold_spans=[],
    )
    raw_spans = extract_raw_spans_with_same_type_stack(ex.token_tags)
    assert set(raw_spans) == {(0, 3, "ORG"), (1, 3, "ORG"), (2, 3, "GPE")}

    audit = audit_same_type_entity_loss_on_examples([ex])
    assert audit["raw_entity_count"] == 3
    assert audit["recoverable_same_type_nested_entities"] == 1
    assert audit["boundary_mismatches_in_bio"] == 1
    assert audit["entities_completely_lost_in_bio"] == 0
    assert audit["affected_sentences"] == 1


def test_v2_five_arm_parameter_fairness_classification():
    """Point 1: linear_focal is explicitly classified as low_capacity_baseline, NOT parameter-matched."""
    infos = {
        arm: build_pilot_ner_head(arm, 768, 42, branch_hidden_dim=192, fused_dim=384, use_jit=False)[1]
        for arm in FIVE_CONFIRMATORY_ARMS
    }
    assert infos["hard_carry"]["arm_category"] == "proposed_spiking_arm"
    assert infos["soft_carry"]["arm_category"] == "parameter_matched_ablation"
    assert infos["dual_gru_matched"]["arm_category"] == "parameter_matched_conventional_control"
    assert infos["dual_lstm_matched"]["arm_category"] == "parameter_matched_conventional_control"
    assert infos["linear_focal"]["arm_category"] == "low_capacity_baseline"
    assert infos["linear_focal"]["is_parameter_matched"] is False


def test_v2_seed42_technical_dry_run_all_five_arms_dual_policies(tmp_path: Path):
    """Run Seed-42 technical dry-run across all 5 arms verifying official + conservative + extended outputs."""
    out_root = tmp_path / "confirmatory_wojood_v2_dryrun"
    for arm in FIVE_CONFIRMATORY_ARMS:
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
            output_dir=str(out_root),
            hf_backup_repo="mustaphaelkady/mmbert-alif-checkpoints-public",
            hf_stage_prefix="confirmatory_wojood_v2",
            save_local_checkpoint=False,
            eval_only_checkpoint=None,
            practical_equivalence_margin_pts=0.50,
            dry_run=True,
            tiny_dummy_model=True,
        )
        from unittest.mock import patch

        with patch("src.eval.wojood_confirmatory_ft.upload_compact_checkpoint_to_hf") as mock_up:
            res = run_confirmatory_ft(args)
            mock_up.assert_not_called() if not __import__("os").environ.get("HF_TOKEN") else None
        assert res["mode"] == "train_and_eval"
        assert res["test_opened"] is False
        assert res["val_clean_metrics"]["evaluation_policy"] == "official"
        assert res["val_clean_deoverlapped_conservative_metrics"]["normalization_policy"] == "conservative"
        assert res["val_clean_deoverlapped_extended_metrics"]["normalization_policy"] == "extended"

        # Full provenance & checkpoint retention checks
        assert "git_commit" in res and "backbone_revision" in res
        assert "dependency_versions" in res and "torch" in res["dependency_versions"]
        assert res["hyperparameters"]["backbone_lr"] == 2e-5
        assert res["hyperparameters"]["head_lr"] == 2e-4
        assert res["hyperparameters"]["practical_equivalence_margin_pts"] == 0.50
        assert res["normalization_policies"] == ["official", "conservative", "extended"]
        assert "composite_sha256" in res["dataset_fingerprints"]

        ret = res["checkpoint_retention_policy"]
        assert ret["hf_stage_prefix"] == "confirmatory_wojood_v2"
        assert ret["unique_run_subdir"] == f"{arm}_seed42"
        assert ret["unique_hf_checkpoint_uri"].endswith(f"/confirmatory_wojood_v2/{arm}_seed42/best_trainable_fp16.pt")
        assert ret["local_pt_retained"] is False

        fid = res["checkpoint_fp16_fidelity"]
        assert fid is not None and "abs_nested_f1_diff_pts" in fid and fid["abs_nested_f1_diff_pts"] >= 0.0

        counts_path = out_root / f"{arm}_seed42" / "paired_sentence_counts.json.gz"
        with gzip.open(counts_path, "rt", encoding="utf-8") as gz:
            c = json.load(gz)
        assert "val_deoverlap_keep_mask_conservative" in c
        assert "val_deoverlap_keep_mask_extended" in c
        assert "test_clean" not in c


def test_v2_dataset_fingerprints_sha256(tmp_path: Path):
    """Dataset manifest fingerprints must record exact SHA-256, byte size, and sentence count."""
    (tmp_path / "train.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (tmp_path / "val.csv").write_text("a,b\n3,4\n", encoding="utf-8")
    (tmp_path / "test.csv").write_text("a,b\n5,6\n", encoding="utf-8")

    fp = compute_dataset_fingerprints(tmp_path, split_sentence_counts={"train": 100, "validation": 20, "test": 40})
    assert len(fp["composite_sha256"]) == 64
    for fname, expected_n in (("train.csv", 100), ("val.csv", 20), ("test.csv", 40)):
        info = fp["files"][fname]
        assert info["exists"] is True
        assert len(info["sha256"]) == 64
        assert info["size_bytes"] > 0
        assert info["sentence_count"] == expected_n


def test_v2_eval_only_mode_and_fp16_restoration_fidelity(tmp_path: Path):
    """Eval-only mode must restore a saved compact FP16 checkpoint and evaluate official & de-overlapped test without retraining."""
    out_root = tmp_path / "confirmatory_v2_eval_only"
    base_kwargs = dict(
        arm="hard_carry",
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
        output_dir=str(out_root),
        hf_backup_repo=None,
        hf_stage_prefix="confirmatory_wojood_v2",
        practical_equivalence_margin_pts=0.50,
        dry_run=True,
        tiny_dummy_model=True,
    )

    # 1. Train & save compact FP16 checkpoint with test closed
    train_res = run_confirmatory_ft(
        argparse.Namespace(
            **base_kwargs,
            open_test_set=False,
            save_local_checkpoint=True,
            eval_only_checkpoint=None,
        )
    )
    ckpt_path = out_root / "hard_carry_seed42" / "best_trainable_fp16.pt"
    assert ckpt_path.is_file()
    assert train_res["test_opened"] is False

    # 2. Restore compact FP16 checkpoint in eval-only mode with test OPENED (no retraining!)
    eval_res = run_confirmatory_ft(
        argparse.Namespace(
            **base_kwargs,
            open_test_set=True,
            save_local_checkpoint=False,
            eval_only_checkpoint=str(ckpt_path),
        )
    )
    assert eval_res["mode"] == "eval_only"
    assert eval_res["history"] == []
    assert eval_res["test_opened"] is True
    assert eval_res["test_clean_metrics"]["evaluation_policy"] == "official"
    assert eval_res["test_clean_deoverlapped_conservative_metrics"]["normalization_policy"] == "conservative"
    assert eval_res["test_clean_deoverlapped_extended_metrics"]["normalization_policy"] == "extended"

    # Exact bit-for-bit match between compact FP16 round-trip val F1 and restored eval-only val F1
    assert eval_res["val_clean_metrics"]["nested_micro_f1"] == train_res["checkpoint_fp16_fidelity"]["val_clean_nested_f1_compact_fp16_roundtrip"]

    eval_counts_path = out_root / "hard_carry_seed42" / "paired_sentence_counts_eval_only.json.gz"
    assert eval_counts_path.is_file()
    with gzip.open(eval_counts_path, "rt", encoding="utf-8") as gz:
        ec = json.load(gz)
    assert "test_clean" in ec
    assert "test_deoverlap_keep_mask_conservative" in ec
    assert "test_deoverlap_keep_mask_extended" in ec
