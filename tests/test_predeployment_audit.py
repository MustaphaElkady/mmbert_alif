"""Pre-Deployment Audit Regression Tests (IOB2 vs seqeval 1.2.2, Statistical Invariants, Noise, Locks, Telemetry)."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from src.data.flat_ner_loader import (
    audit_iob2_transitions,
    create_synthetic_flat_ner_examples,
    decode_flat_conll_compatible,
    decode_flat_iob2_strict,
)
from src.data.simple_tokenizer import SimpleArabicTokenizer
from src.eval.cross_dataset_stats import paired_curve_bootstrap
from src.eval.flat_ner_confirmatory_ft import run_flat_confirmatory_ft
from src.eval.locked_flat_test_eval import verify_and_freeze_manifest
from src.eval.robustness_curves import (
    audit_noise_tokenization_truncation,
    audit_realized_corruption_rates,
    build_shared_corrupted_suite,
    compute_robustness_curve_metrics,
)
from src.eval.verify_wojood_reproduction import verify_wojood_reproduction
from src.metrics.arabic_metrics import compute_flat_ner_metrics


def test_strict_iob2_and_conll_match_official_seqeval_all_11_edge_cases():
    """Verify exact agreement with official `seqeval` (mode='strict' IOB2 AND default CoNLL) on all 11 edge cases."""
    seqeval_metrics = pytest.importorskip("seqeval.metrics")
    seqeval_scheme = pytest.importorskip("seqeval.scheme")

    gold_seqs = [
        ["B-PER", "I-PER", "O", "B-LOC"],          # normal
        ["O", "B-PER", "I-PER"],                   # O + entity
        ["B-PER", "B-ORG"],                        # adjacent diff types
        ["B-PER", "B-PER"],                        # adjacent same type
        ["B-LOC", "B-PER"],                        # adjacent diff types
        ["O", "O", "O"],                           # all-O gold
        ["B-ORG", "I-ORG"],                        # gold entity vs empty pred
        ["O", "O"],                                # empty gold vs non-empty pred
    ]
    pred_seqs = [
        ["I-PER", "I-PER", "O", "B-LOC"],          # I-X at sentence start
        ["O", "I-PER", "I-PER"],                   # O followed by I-X
        ["B-PER", "I-ORG"],                        # B-PER followed by I-ORG
        ["B-PER", "B-PER"],                        # adjacent same type
        ["I-LOC", "I-PER"],                        # I-LOC followed by I-PER
        ["O", "O", "O"],                           # all-O
        ["O", "O"],                                # empty predictions
        ["B-PER", "O"],                            # empty gold annotations
    ]

    # Strict IOB2 check against seqeval(mode="strict", scheme=IOB2)
    our_strict = compute_flat_ner_metrics(
        [decode_flat_iob2_strict(g) for g in gold_seqs],
        [decode_flat_iob2_strict(p) for p in pred_seqs],
    )
    ref_strict_f1 = seqeval_metrics.f1_score(gold_seqs, pred_seqs, mode="strict", scheme=seqeval_scheme.IOB2)
    assert abs(our_strict["micro_f1"] - ref_strict_f1) < 1e-6

    # CoNLL-compatible check against default seqeval
    our_conll = compute_flat_ner_metrics(
        [decode_flat_conll_compatible(g) for g in gold_seqs],
        [decode_flat_conll_compatible(p) for p in pred_seqs],
    )
    ref_conll_f1 = seqeval_metrics.f1_score(gold_seqs, pred_seqs)
    assert abs(our_conll["micro_f1"] - ref_conll_f1) < 1e-6

    # Strict and CoNLL MUST differ on invalid I-X transitions (proving no silent repair in strict!)
    assert our_strict["micro_f1"] < our_conll["micro_f1"]
    total_inv = sum(audit_iob2_transitions(p)["total_invalid_transitions"] for p in pred_seqs)
    assert total_inv == 5  # I-PER@0, O->I-PER, B-PER->I-ORG, I-LOC@0, I-LOC->I-PER


def _make_counts_table(tp_clean, tp_noisy, fp_noisy, fn_noisy, sids=None, seeds=(42, 102, 202), nseeds=(301, 302, 303)):
    out = {}
    for s in seeds:
        c0 = {"tp": list(tp_clean), "fp": [0] * len(tp_clean), "fn": [0] * len(tp_clean)}
        if sids is not None:
            c0["sentence_ids"] = list(sids)
        out[s] = {"0.00": {"0": c0}, "0.20": {}}
        for ns in nseeds:
            cn = {"tp": list(tp_noisy), "fp": list(fp_noisy), "fn": list(fn_noisy)}
            if sids is not None:
                cn["sentence_ids"] = list(sids)
            out[s]["0.20"][str(ns)] = cn
    return out


def test_statistical_invariants_all_7_synthetic_checks():
    n = 30
    sids = [f"s_{i:03d}" for i in range(n)]
    mask = np.ones(n, dtype=bool)
    ca = _make_counts_table([2]*n, [2]*n, [0]*n, [0]*n, sids=sids)
    cb = _make_counts_table([2]*n, [1]*n, [1]*n, [1]*n, sids=sids)

    # 1 & 3. Identical models -> exact 0.0 diff & zero-width [0.0, 0.0] CI
    eq = paired_curve_bootstrap(ca, ca, (42, 102, 202), (0.0, 0.2), (301, 302, 303), mask, n_bootstrap=200)
    assert eq["obs_delta_p_pts"] == 0.0
    assert eq["sentence_ci_p_pts"] == [0.0, 0.0]
    assert eq["hierarchical_ci_p_pts"] == [0.0, 0.0]
    assert eq["obs_interaction_pts"] == 0.0

    # 2. Swapping A and B reverses delta and CI direction exactly
    ab = paired_curve_bootstrap(ca, cb, (42, 102, 202), (0.0, 0.2), (301, 302, 303), mask, n_bootstrap=200, rng_seed=7)
    ba = paired_curve_bootstrap(cb, ca, (42, 102, 202), (0.0, 0.2), (301, 302, 303), mask, n_bootstrap=200, rng_seed=7)
    assert ab["obs_delta_p_pts"] == -ba["obs_delta_p_pts"]
    assert ab["hierarchical_ci_p_pts"][0] == -ba["hierarchical_ci_p_pts"][1]
    assert ab["hierarchical_ci_p_pts"][1] == -ba["hierarchical_ci_p_pts"][0]

    # 4. Identical clean-to-noisy degradation -> exact 0.0 interaction
    cc = _make_counts_table([1]*n, [1]*n, [1]*n, [1]*n, sids=sids)
    # A: 100% clean -> 100% noisy (drop 0); C: 100% clean? Wait: C has fp=0 clean (100%) -> 50% noisy.
    # Make both have drop = 0: A (100% -> 100%), D (50% -> 50%)
    cd = _make_counts_table([1]*n, [1]*n, [1]*n, [1]*n, sids=sids)
    for s in (42, 102, 202):
        cd[s]["0.00"]["0"]["fp"] = [1]*n
        cd[s]["0.00"]["0"]["fn"] = [1]*n
    inter0 = paired_curve_bootstrap(ca, cd, (42, 102, 202), (0.0, 0.2), (301, 302, 303), mask, n_bootstrap=100)
    assert inter0["obs_interaction_pts"] == 0.0

    # 5. Constant F1(p)=80 across severity -> exact nAURC=80.0 and RelativeAURC=1.0
    const_m = compute_robustness_curve_metrics([0.0, 0.1, 0.2, 0.3], [80.0, 80.0, 80.0, 80.0])
    assert abs(const_m["naurc"] - 80.0) < 1e-6
    assert abs(const_m["relative_aurc"] - 1.0) < 1e-6

    # 6. Misaligned sentence_ids fail explicitly
    cb_bad_sid = _make_counts_table([2]*n, [1]*n, [1]*n, [1]*n, sids=list(reversed(sids)))
    with pytest.raises(ValueError, match="Misaligned sentence_ids"):
        paired_curve_bootstrap(ca, cb_bad_sid, (42, 102, 202), (0.0, 0.2), (301, 302, 303), mask, n_bootstrap=50)

    # 7. Missing training seed or noise seed fails explicitly
    cb_missing_seed = {k: v for k, v in cb.items() if k != 202}
    with pytest.raises(ValueError, match="Missing required training seed"):
        paired_curve_bootstrap(ca, cb_missing_seed, (42, 102, 202), (0.0, 0.2), (301, 302, 303), mask, n_bootstrap=50)
    cb_missing_ns = _make_counts_table([2]*n, [1]*n, [1]*n, [1]*n, sids=sids, nseeds=(301, 302))
    with pytest.raises(ValueError, match="Missing noise seed"):
        paired_curve_bootstrap(ca, cb_missing_ns, (42, 102, 202), (0.0, 0.2), (301, 302, 303), mask, n_bootstrap=50)


def test_noise_audit_fields_and_tokenization_truncation_audit():
    tok = SimpleArabicTokenizer(vocab_size=2048)
    exs, _ = create_synthetic_flat_ner_examples(15, seed=99)
    suite, audit = build_shared_corrupted_suite(exs, noise_levels=(0.0, 0.2), noise_seeds=(301,))
    a0 = audit["0.00"]["0"]
    a20 = audit["0.20"]["301"]
    assert a0["changed_chars"] == 0 and a0["changed_words"] == 0
    assert a20["eligible_chars"] > 0 and a20["changed_chars"] > 0
    assert "sentence_ids_sha256" in a20 and "corrupted_text_sha256" in a20
    t_aud = audit_noise_tokenization_truncation(suite["0.20"]["301"], tok, max_length=64)
    assert t_aud["subwords_per_word"] >= 1.0 and t_aud["retained_entity_rate"] == 1.0


def test_locked_manifest_gate_and_wojood_reproduction_gate(tmp_path: Path):
    # Locked manifest refuses missing checkpoints
    with pytest.raises(FileNotFoundError, match="Refusing to open locked held-out test set"):
        verify_and_freeze_manifest(
            dataset="anercorp", arms=("hard_carry",), seeds=(42,),
            checkpoint_template=str(tmp_path / "{arm}_seed{seed}.pt"),
            dataset_composite_sha256="abc", noise_levels=(0.0, 0.2), noise_seeds=(301,),
            output_dir=tmp_path / "out",
        )

    # Create dummy checkpoint -> manifest freezes cleanly
    (tmp_path / "hard_carry_seed42.pt").write_bytes(b"ckpt_bytes")
    m = verify_and_freeze_manifest(
        dataset="anercorp", arms=("hard_carry",), seeds=(42,),
        checkpoint_template=str(tmp_path / "{arm}_seed{seed}.pt"),
        dataset_composite_sha256="abc", noise_levels=(0.0, 0.2), noise_seeds=(301,),
        output_dir=tmp_path / "out",
    )
    assert (tmp_path / "out" / "locked_eval_manifest.json").is_file()
    assert len(m["checkpoint_fingerprints"]["hard_carry_seed42"]["sha256"]) == 64

    # Wojood reproduction gate: exact pass vs drift fail
    hist_json = tmp_path / "hist.json"
    hist_json.write_text(json.dumps({
        "arm_summaries": {"nested_f1": {"extended": {"soft_carry": {"clean_per_seed": [100.0], "noisy_p20_per_seed": [50.0]}}}}
    }), encoding="utf-8")
    cdir = tmp_path / "curves"
    cdir.mkdir()
    with gzip.open(cdir / "soft_carry_seed42_test_curve_counts.json.gz", "wt", encoding="utf-8") as gz:
        json.dump({
            "keep_mask_extended": [True, True],
            "counts_by_p": {
                "0.00": {"0": {"tp": [2, 2], "fp": [0, 0], "fn": [0, 0]}},
                "0.20": {ns: {"tp": [1, 1], "fp": [1, 1], "fn": [1, 1]} for ns in ("301", "302", "303")},
            },
        }, gz)
    ok_rep = verify_wojood_reproduction(hist_json, cdir, tolerance_pts=0.05, arms=("soft_carry",), seeds=(42,))
    assert ok_rep["all_within_tolerance"] is True and ok_rep["max_observed_abs_diff_pts"] == 0.0

    # Inject 0.50 pt drift -> must fail gate!
    hist_json.write_text(json.dumps({
        "arm_summaries": {"nested_f1": {"extended": {"soft_carry": {"clean_per_seed": [100.0], "noisy_p20_per_seed": [50.5]}}}}
    }), encoding="utf-8")
    fail_rep = verify_wojood_reproduction(hist_json, cdir, tolerance_pts=0.05, arms=("soft_carry",), seeds=(42,))
    assert fail_rep["all_within_tolerance"] is False


def test_gpu_dry_run_telemetry_fields_recorded(tmp_path: Path):
    res = run_flat_confirmatory_ft(
        argparse.Namespace(
            dataset="wikiann_ar", arm="soft_carry", data_dir="dummy", wikiann_revision="rev",
            model_name_or_path="dummy", attn_implementation="sdpa", freeze_embeddings=True,
            gradient_checkpointing=False, fp16=False, max_length=48, epochs=1, batch_size=4,
            eval_batch_size=4, grad_accum=1, lr=2e-5, head_lr=2e-4, weight_decay=0.01,
            warmup_ratio=0.1, dropout=0.1, focal_gamma=1.0, branch_hidden_dim=16, fused_dim=32,
            seed=42, noise_prob=0.20, noise_seeds=[301], open_test_set=False,
            save_local_checkpoint=False, eval_only_checkpoint=None, skip_if_complete=False,
            hf_backup_repo=None, hf_stage_prefix="confirmatory_wikiann_ar_v1",
            practical_equivalence_margin_pts=0.50, output_dir=str(tmp_path / "dry"),
            dry_run=True, dry_run_successful_updates=4, dry_run_max_attempts=12,
            tiny_dummy_model=True,
        )
    )
    tel = res["gpu_profiling_telemetry"]
    amp = res["amp_telemetry"]
    pchk = res["parameter_change_verification"]
    ord_aud = res["data_ordering_audit"]
    for k in (
        "peak_allocated_vram_mb", "peak_reserved_vram_mb", "data_load_ms",
        "forward_ms", "backward_ms", "clip_ms", "optimizer_ms",
        "end_to_end_update_ms", "eval_batch_ms", "tokens_per_sec",
        "batch_seq_len_distribution", "estimated_full_training_breakdown",
    ):
        assert k in tel
    assert amp["successful_optimizer_steps"] == 4
    assert amp["scheduler_steps"] == 4
    assert amp["invariants_verified"] is True
    assert pchk["parameters_changed"] is True
    assert len(ord_aud["full_epoch_sample_order_sha256"]) == 64
    assert "pred_invalid_transition_rate" in res["val_clean_metrics"]
    assert "conll_micro_f1" in res["val_clean_metrics"]
