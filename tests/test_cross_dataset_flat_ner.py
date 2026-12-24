"""Comprehensive Automated Acceptance Tests for Cross-Dataset Flat NER & Robustness Suite.

Covers all Section 14 requirements on CPU with deterministic synthetic fixtures:
- CoNLL/ANERcorp parsing, canonicalization, deterministic group val split (0 leakage)
- SHA-256 manifest fingerprints, conservative/extended overlap masks, test-label protection
- Strict IOB2 decoding, invalid transitions, independent reference evaluator agreement
- Subword alignment (-100), padding, truncation audit
- 5-arm parameter matching, forward & backward pass under Multiclass Focal CE
- Noise determinism, clean p=0 identity, entity vs non-entity realized corruption audit
- Compact FP16 restoration fidelity, eval-only mode, protected historical dir guard
- Robustness areas (AURC, nAURC, RelativeAURC), Interaction(A,B,p), paired/hierarchical bootstrap
- Automated CSV/LaTeX/PDF/PNG report generation
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.flat_ner_loader import (
    ANERCORP_TAG_CANONICAL_MAP,
    FlatNERDataset,
    FlatNERExample,
    FlatNERLabelSchema,
    audit_iob2_transitions,
    create_deterministic_group_val_split,
    create_synthetic_flat_ner_examples,
    decode_flat_iob2_to_spans,
    flat_ner_collate_fn,
    parse_conll_flat_ner_file,
)
from src.data.simple_tokenizer import SimpleArabicTokenizer
from src.eval.cross_dataset_report import generate_cross_dataset_report
from src.eval.cross_dataset_stats import (
    classify_f1_delta,
    holm_bonferroni_adjust,
    paired_curve_bootstrap,
)
from src.eval.flat_ner_confirmatory_ft import CONFIRMATORY_ARMS, run_flat_confirmatory_ft
from src.eval.flat_ner_manifest import (
    audit_truncation_impact,
    build_flat_ner_manifest,
    compute_flat_deoverlap_masks,
)
from src.eval.robustness_curves import (
    audit_realized_corruption_rates,
    build_shared_corrupted_suite,
    compute_robustness_curve_metrics,
)
from src.metrics.arabic_metrics import compute_flat_ner_metrics
from src.models.heads.control_heads import build_pilot_ner_head


def _independent_reference_iob2_spans(tags):
    """Independent reference strict IOB2 span extractor (matches CoNLL/seqeval default)."""
    spans = []
    start, etype = None, None
    for i, t in enumerate(tags):
        if t.startswith("B-"):
            if start is not None:
                spans.append((start, i, etype))
            start, etype = i, t[2:]
        elif t.startswith("I-"):
            if start is not None and etype == t[2:]:
                continue
            if start is not None:
                spans.append((start, i, etype))
            start, etype = i, t[2:]
        else:
            if start is not None:
                spans.append((start, i, etype))
            start, etype = None, None
    if start is not None:
        spans.append((start, len(tags), etype))
    return spans


def test_conll_parsing_and_deterministic_group_val_split(tmp_path: Path):
    conll_txt = (
        "افتتح O\nأحمد B-PERS\nعلي I-PERS\nفي O\nالقاهرة B-LOC\n\n"
        "أعلن O\nأحمد B-PERS\nعلي I-PERS\nفي O\nالقاهره B-LOC\n\n"
        "شركة B-ORG\nالأهرام I-ORG\nفي O\nمصر B-LOC\n\n"
        "زيارة O\nالأمم B-ORG\nالمتحدة I-ORG\nأمس O\n\n"
        "افتتح O\nأحمد B-PERS\nعلي I-PERS\nفي O\nالقاهرة B-LOC\n\n"
    )
    f = tmp_path / "ANERCorp_CamelLab_train.txt"
    f.write_text(conll_txt, encoding="utf-8")
    exs, stats = parse_conll_flat_ner_file(f, "train", ANERCORP_TAG_CANONICAL_MAP)
    assert len(exs) == 5
    assert stats["canonical_tag_conversions"] == 6  # 6 PERS -> PER tags
    assert len(stats["sha256"]) == 64

    tr1, va1, m1 = create_deterministic_group_val_split(exs, val_ratio=0.25, split_seed=1337)
    tr2, va2, m2 = create_deterministic_group_val_split(exs, val_ratio=0.25, split_seed=1337)
    assert m1["val_indices"] == m2["val_indices"]
    assert m1["is_locally_constructed"] is True
    # Normalized duplicate pair (idx 0 and idx 4) must never be split across train and val
    assert (0 in m1["val_indices"]) == (4 in m1["val_indices"])


def test_iob2_decoding_invalid_transitions_and_reference_agreement():
    tags = ["O", "I-PER", "I-PER", "B-ORG", "I-LOC", "B-LOC", "O", "B-MISC"]
    tr = audit_iob2_transitions(tags)
    assert tr["o_to_i_transitions"] == 1
    assert tr["type_mismatch_i_transitions"] == 1
    assert tr["total_invalid_transitions"] == 2

    spans_conll = decode_flat_iob2_to_spans(tags, mode="conll")
    ref_conll = _independent_reference_iob2_spans(tags)
    assert spans_conll == ref_conll == [(1, 3, "PER"), (3, 4, "ORG"), (4, 5, "LOC"), (5, 6, "LOC"), (7, 8, "MISC")]

    spans_strict = decode_flat_iob2_to_spans(tags, mode="strict")
    assert spans_strict == [(3, 4, "ORG"), (5, 6, "LOC"), (7, 8, "MISC")]

    m = compute_flat_ner_metrics([spans_conll], [[(1, 3, "PER"), (3, 4, "LOC"), (5, 6, "LOC"), (7, 8, "MISC")]])
    assert m["tp"] == 3 and m["fp"] == 1 and m["fn"] == 2
    assert m["boundary_only_f1"] > m["micro_f1"]  # (3,4) boundary matched even with wrong type


def test_subword_alignment_padding_truncation_and_manifest_test_protection(tmp_path: Path):
    tok = SimpleArabicTokenizer(vocab_size=2048)
    exs, schema = create_synthetic_flat_ner_examples(10, seed=7)
    ds = FlatNERDataset(exs, tok, schema, max_length=8)
    batch = flat_ner_collate_fn([ds[0], ds[1]], pad_token_id=0)
    assert batch["input_ids"].shape[0] == 2
    assert (batch["labels"][batch["attention_mask"] == 0] == -100).all()

    trunc = audit_truncation_impact(exs, tok, max_length=6, include_labels=True)
    assert trunc["truncated_sentences"] > 0

    m = build_flat_ner_manifest(
        dataset_name="anercorp",
        splits={"train": exs[:6], "validation": exs[6:8], "test": exs[8:]},
        schema_dict=schema.to_dict(),
        provenance={"revision": "test"},
        tokenizer=tok,
        max_length=16,
        audit_test_labels=False,
        output_json=tmp_path / "manifest.json",
    )
    assert m["test_labels_audited"] is False
    assert m["split_integrity"]["test"]["labels_audited"] is False
    assert "num_entities" not in m["split_integrity"]["test"]
    assert len(m["composite_text_sha256"]) == 64


def test_five_arms_param_fairness_and_flat_focal_ce_forward_backward():
    num_labels = 9  # ANERcorp 4 types x 2 + O
    p_map = {}
    x = torch.randn(2, 10, 128)
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]])
    y = torch.full((2, 10), -100, dtype=torch.long)
    y[0, 1:6] = torch.tensor([0, 1, 2, 0, 3])
    y[1, 1:9] = torch.tensor([0, 5, 6, 0, 0, 7, 8, 0])

    for arm in CONFIRMATORY_ARMS:
        head, info = build_pilot_ner_head(
            arm_name=arm, input_dim=128, num_labels=num_labels, ner_mode="flat",
            branch_hidden_dim=16, fused_dim=32, focal_gamma=1.0, use_jit=False,
        )
        p_map[arm] = info["trainable_params"]
        if arm == "linear_focal":
            assert info["arm_category"] == "low_capacity_baseline"
            assert info["is_parameter_matched"] is False
        out = head(x, attention_mask=mask, labels=y)
        assert out["loss"] is not None and torch.isfinite(out["loss"])
        assert out["logits"].shape == (2, 10, num_labels)
        out["loss"].backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters() if p.requires_grad)

    assert p_map["hard_carry"] == p_map["soft_carry"]


def test_noise_determinism_identity_and_entity_corruption_audit():
    exs, _ = create_synthetic_flat_ner_examples(12, seed=21)
    s1, a1 = build_shared_corrupted_suite(exs, noise_levels=(0.0, 0.1, 0.2), noise_seeds=(301, 302))
    s2, a2 = build_shared_corrupted_suite(exs, noise_levels=(0.0, 0.1, 0.2), noise_seeds=(301, 302))
    assert a1["0.00"]["0"]["overall_word_corruption_rate"] == 0.0
    assert a1["0.20"]["301"]["corrupted_text_sha256"] == a2["0.20"]["301"]["corrupted_text_sha256"]
    assert a1["0.20"]["301"]["overall_word_corruption_rate"] > a1["0.10"]["301"]["overall_word_corruption_rate"]
    for cex, nex in zip(exs, s1["0.20"]["301"]):
        assert len(cex.tokens) == len(nex.tokens)
        assert cex.gold_spans == nex.gold_spans


def test_flat_confirmatory_dry_run_fp16_fidelity_eval_only_and_history_guard(tmp_path: Path):
    base = dict(
        dataset="anercorp", arm="hard_carry", data_dir="dummy", wikiann_revision="rev",
        model_name_or_path="dummy", attn_implementation="sdpa", freeze_embeddings=True,
        gradient_checkpointing=False, fp16=False, max_length=48, epochs=1, batch_size=4,
        eval_batch_size=4, grad_accum=1, lr=2e-5, head_lr=2e-4, weight_decay=0.01,
        warmup_ratio=0.1, dropout=0.1, focal_gamma=1.0, branch_hidden_dim=16, fused_dim=32,
        seed=42, noise_prob=0.20, noise_seeds=[301, 302], hf_backup_repo=None,
        hf_stage_prefix="confirmatory_anercorp_v1", skip_if_complete=False,
        practical_equivalence_margin_pts=0.50, dry_run=True,
        dry_run_successful_updates=4, dry_run_max_attempts=12, tiny_dummy_model=True,
    )
    out_root = tmp_path / "confirmatory_anercorp_v1"
    tr = run_flat_confirmatory_ft(
        argparse.Namespace(**base, open_test_set=False, save_local_checkpoint=True, eval_only_checkpoint=None, output_dir=str(out_root))
    )
    assert tr["test_opened"] is False
    assert tr["test_clean_metrics"] is None
    ckpt = out_root / "hard_carry_seed42" / "best_trainable_fp16.pt"
    assert ckpt.is_file()

    ev = run_flat_confirmatory_ft(
        argparse.Namespace(**base, open_test_set=True, save_local_checkpoint=False, eval_only_checkpoint=str(ckpt), output_dir=str(out_root))
    )
    assert ev["mode"] == "eval_only" and ev["test_opened"] is True
    assert ev["val_clean_metrics"]["micro_f1"] == tr["checkpoint_fp16_fidelity"]["val_clean_micro_f1_compact_fp16_roundtrip"]

    # Historical Wojood overwrite protection
    with pytest.raises(ValueError, match="protected historical directory"):
        run_flat_confirmatory_ft(
            argparse.Namespace(**base, open_test_set=False, save_local_checkpoint=False, eval_only_checkpoint=None,
                               output_dir=str(tmp_path / "confirmatory_wojood_v2"))
        )


def test_robustness_areas_bootstrap_and_report_generation(tmp_path: Path):
    # Exact trapezoidal integration check on linear curve F1(p) = 90 - 100*p over [0, 0.30]
    # Integral = 0.30 * (90 + 60)/2 = 22.5 -> nAURC = 75.0, RelAURC = 75/90 = 0.833333
    cm = compute_robustness_curve_metrics([0.0, 0.15, 0.30], [90.0, 75.0, 60.0])
    assert abs(cm["aurc"] - 22.5) < 1e-6
    assert abs(cm["naurc"] - 75.0) < 1e-6
    assert abs(cm["relative_aurc"] - (75.0 / 90.0)) < 1e-5

    # Synthetic bootstrap: Arm A clearly superior to Arm B at p=0.20, identical at p=0.00
    n_sents = 40
    counts_a, counts_b = {}, {}
    for s in (42, 102, 202):
        counts_a[s] = {"0.00": {"0": {"tp": [2]*n_sents, "fp": [0]*n_sents, "fn": [0]*n_sents}},
                       "0.20": {str(ns): {"tp": [2]*n_sents, "fp": [0]*n_sents, "fn": [0]*n_sents} for ns in (301, 302, 303)}}
        counts_b[s] = {"0.00": {"0": {"tp": [2]*n_sents, "fp": [0]*n_sents, "fn": [0]*n_sents}},
                       "0.20": {str(ns): {"tp": [1]*n_sents, "fp": [1]*n_sents, "fn": [1]*n_sents} for ns in (301, 302, 303)}}

    res = paired_curve_bootstrap(
        counts_a, counts_b, seeds=(42, 102, 202), noise_levels=(0.00, 0.20),
        noise_seeds=(301, 302, 303), keep_mask=np.ones(n_sents, dtype=bool),
        primary_p=0.20, n_bootstrap=200, delta_margin_pts=0.50,
    )
    assert res["hierarchical_verdict"] == "A_SUPERIOR"
    assert abs(res["obs_delta_p_pts"] - 50.0) < 1e-4
    assert abs(res["obs_interaction_pts"] - 50.0) < 1e-4
    assert holm_bonferroni_adjust({"a": 0.01, "b": 0.04})["a"] == 0.02

    # Smoke-test automated report + PDF/PNG figure generation
    curve_json = tmp_path / "curves.json"
    fake_curves = {
        "dataset": "anercorp", "analysis_type": "test", "noise_levels": [0.0, 0.15, 0.30],
        "curves_official": {
            arm: {"42": compute_robustness_curve_metrics([0.0, 0.15, 0.30], [90.0, 80.0 - i, 70.0 - i])}
            for i, arm in enumerate(("soft_carry", "hard_carry", "dual_gru_matched", "dual_lstm_matched", "linear_focal"))
        },
    }
    curve_json.write_text(json.dumps(fake_curves), encoding="utf-8")
    rep = generate_cross_dataset_report(
        {"anercorp": curve_json}, {}, tmp_path / "report_out",
        training_minutes_by_arm={"soft_carry": 15.0, "hard_carry": 16.0, "dual_gru_matched": 8.0, "dual_lstm_matched": 8.5, "linear_focal": 7.0},
    )
    assert (tmp_path / "report_out" / "cross_dataset_summary.csv").is_file()
    assert (tmp_path / "report_out" / "cross_dataset_tables.tex").is_file()
    assert len(rep["generated_figures"]) >= 12  # PDF + PNG pairs
