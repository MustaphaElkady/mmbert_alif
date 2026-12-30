"""Unit and Regression Tests for Stage C2 — Matched Recurrent Controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.simple_tokenizer import SimpleArabicTokenizer
from src.data.wojood_loader import create_synthetic_wojood_examples
from src.eval.fragmentation_diagnostics.controlled_fragmentation import (
    expand_hidden_sequence,
    model_weights_sha256,
)
from src.eval.matched_repetition_c2 import ALL_FIVE_ARMS, RECOVERY_HF_REVISION
from src.eval.matched_repetition_c2.adapters import forward_head_all_readouts
from src.eval.matched_repetition_c2.runner import (
    build_shared_hetero_plans_by_batch,
    run_stage_c2,
)
from src.eval.matched_repetition_c2.stats_and_plots import compute_resistance_statistics
from src.models.heads.control_heads import build_pilot_ner_head


# 1. k=1 numerical equivalence across ALL 5 architectures & ALL 4 readouts
@pytest.mark.parametrize("arm", ALL_FIVE_ARMS)
def test_c2_k1_exact_equivalence_all_5_arms(arm: str):
    torch.manual_seed(42)
    head, _ = build_pilot_ner_head(arm, input_dim=32, num_labels=10, branch_hidden_dim=16, fused_dim=32, use_jit=False)
    head.eval()
    x = torch.randn(2, 6, 32)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]])
    wids = [[-1, 0, 1, -1, -1, -1], [-1, 0, 1, 2, 3, -1]]
    exp_h, exp_m, _, _, o2e = expand_hidden_sequence(x, mask, wids, repeat_k=1)

    with torch.inference_mode():
        ref = forward_head_all_readouts(head, x, mask, o2e, orig_seq_len=6, is_original_k1=True)["direction_aware_endpoint"]
        out = forward_head_all_readouts(head, exp_h, exp_m, o2e, orig_seq_len=6, is_original_k1=False)

    valid = mask.bool()
    for r, t in out.items():
        assert torch.allclose(ref[valid], t[valid], atol=1e-5), f"{arm} failed k=1 equivalence on {r}"


# 2. Bidirectional endpoint gathering for Dual-GRU & Dual-LSTM matches ALIF convention (fwd@e-1, bwd@s)
@pytest.mark.parametrize("arm", ("dual_gru_matched", "dual_lstm_matched"))
def test_c2_bidirectional_endpoint_padding_invariance(arm: str):
    torch.manual_seed(11)
    head, _ = build_pilot_ner_head(arm, input_dim=32, num_labels=8, branch_hidden_dim=16, fused_dim=32, use_jit=False)
    head.eval()
    x = torch.randn(2, 6, 32)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]])
    wids = [[-1, 0, 1, -1, -1, -1], [-1, 0, 1, 2, 3, -1]]

    exp_h_b, exp_m_b, _, _, o2e_b = expand_hidden_sequence(x, mask, wids, repeat_k=3)
    exp_h_s, exp_m_s, _, _, o2e_s = expand_hidden_sequence(x[:1], mask[:1, :4], [wids[0][:4]], repeat_k=3)
    with torch.inference_mode():
        out_b = forward_head_all_readouts(head, exp_h_b, exp_m_b, o2e_b, orig_seq_len=6)
        out_s = forward_head_all_readouts(head, exp_h_s, exp_m_s, o2e_s, orig_seq_len=4)
    assert torch.allclose(out_b["direction_aware_endpoint"][0, :4], out_s["direction_aware_endpoint"][0, :4], atol=1e-5)


# 3. Linear Focal exact invariance control under repetition (k=2, 3, 4)
def test_c2_linear_focal_invariance_control():
    torch.manual_seed(99)
    head, _ = build_pilot_ner_head("linear_focal", input_dim=32, num_labels=10, use_jit=False)
    head.eval()
    x = torch.randn(2, 7, 32)
    mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0], [1] * 7])
    wids = [[-1, 0, 1, 2, -1, -1, -1], [-1, 0, 1, 2, 3, 4, -1]]
    with torch.inference_mode():
        d0 = forward_head_all_readouts(head, x, mask, [], 7, is_original_k1=True)["direction_aware_endpoint"]
        for k in (2, 3, 4):
            exp_h, exp_m, _, _, o2e = expand_hidden_sequence(x, mask, wids, repeat_k=k)
            out = forward_head_all_readouts(head, exp_h, exp_m, o2e, orig_seq_len=7)
            for r in out:
                assert torch.allclose(d0[mask.bool()], out[r][mask.bool()], atol=1e-6)


# 4. Shared expansion plans deterministic & identical hash across calls
def test_c2_shared_hetero_plan_determinism_and_special_exclusion():
    tok = SimpleArabicTokenizer(vocab_size=2048)
    exs, schema = create_synthetic_wojood_examples(10, ner_mode="nested")
    p1, a1 = build_shared_hetero_plans_by_batch(exs, tok, schema, max_length=64, eval_batch_size=4, plan_seed=2026)
    p2, a2 = build_shared_hetero_plans_by_batch(exs, tok, schema, max_length=64, eval_batch_size=4, plan_seed=2026)
    assert p1 == p2
    assert a1["hetero_plan_sha256"] == a2["hetero_plan_sha256"]
    assert a1["special_and_padding_tokens_excluded"] is True


# 5. Paired bootstrap correctness (shared resampling indices, predeclared primary, Holm adjustment)
def test_c2_paired_bootstrap_shared_indices_and_holm():
    n = 30
    sids = [f"val_{i:05d}" for i in range(n)]

    def _c(tp_v):
        return {"sentence_ids": sids, "tp": [tp_v] * n, "fp": [2 - tp_v] * n, "fn": [2 - tp_v] * n}

    def _arm(d0_tp, k4_tp):
        return {
            "D0": {r: _c(d0_tp) for r in ("direction_aware_endpoint", "first_copy", "last_copy", "mean_copies")},
            "D1_k4": {r: _c(k4_tp) for r in ("direction_aware_endpoint", "first_copy", "last_copy", "mean_copies")},
        }

    # Hard: 100% -> 100% (res = 0); GRU: 100% -> 50% (res = -50) => resistance_diff = +50 pts
    stats = compute_resistance_statistics(
        {"hard_carry": _arm(2, 2), "dual_gru_matched": _arm(2, 1), "soft_carry": _arm(2, 1)},
        conditions=("D1_k4",),
        n_bootstrap=200,
    )
    assert stats["shared_resampling_indices_across_all_models"] is True
    assert stats["predeclared_primary"]["pair"] == ["hard_carry", "dual_gru_matched"]
    assert abs(stats["predeclared_primary"]["result"]["resistance_diff_pts"] - 50.0) < 1e-4
    assert "D1_k4__hard_carry_vs_soft_carry" in stats["secondary_exploratory_comparisons"]
    assert "holm_adjusted_p" in stats["secondary_exploratory_comparisons"]["D1_k4__hard_carry_vs_soft_carry"]


# 6. End-to-end Stage C2 runner (all 5 arms, 8 output files, 6 PDF+PNG figures, frozen weights, no test access)
def test_c2_end_to_end_runner_outputs_and_guards(tmp_path: Path):
    out_dir = tmp_path / "wojood_matched_repetition_c2_v1"
    res = run_stage_c2(
        argparse.Namespace(
            seed=42, arms=list(ALL_FIVE_ARMS), data_dir="dummy", model_name_or_path="dummy",
            hf_repo="mustaphaelkady/mmbert-alif-checkpoints-public",
            checkpoint_revision=RECOVERY_HF_REVISION, max_length=64, eval_batch_size=4,
            fp16=False, n_bootstrap=100, plan_seed=2026, output_dir=str(out_dir), tiny_dummy_model=True,
        )
    )
    assert res["manifest"]["test_opened"] is False
    assert res["manifest"]["train_split_accessed"] is False
    assert res["manifest"]["test_split_accessed"] is False
    for arm in ALL_FIVE_ARMS:
        assert res["results"]["runs"][arm]["parameters_frozen_and_verified_unchanged"] is True

    for fname in (
        "experiment_manifest.json",
        "checkpoint_integrity.json",
        "expansion_plan_audit.json",
        "matched_repetition_results.json",
        "paired_counts.json.gz",
        "resistance_statistics.json",
        "summary.csv",
        "scientific_audit.md",
    ):
        assert (out_dir / fname).is_file(), f"Missing {fname}"
    assert len(list((out_dir / "figures").glob("*.png"))) == 6
    assert len(list((out_dir / "figures").glob("*.pdf"))) == 6
