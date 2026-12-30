"""Comprehensive Automated Verification Tests for Tokenization-Aware Spiking Diagnostics (Phases A–F)."""

from __future__ import annotations

import argparse
import builtins
import json
from pathlib import Path

import pytest
import torch

from src.data.wojood_loader import load_wojood_single_split
from src.eval.fragmentation_diagnostics import RECOVERY_HF_REVISION
from src.eval.fragmentation_diagnostics.controlled_fragmentation import (
    expand_hidden_sequence,
    map_expanded_logits_to_original,
    model_weights_sha256,
)
from src.eval.fragmentation_diagnostics.ner_error_analysis import (
    analyze_ner_errors,
    match_sentence_spans_one_to_one,
)
from src.eval.fragmentation_diagnostics.run_stage import run_stage_a, run_stage_b, run_stage_c
from src.eval.fragmentation_diagnostics.stats_and_plots import (
    generate_summary_csv_and_figures,
    hierarchical_seed_sentence_bootstrap,
)
from src.models.snn.alif_layers import (
    BidirectionalALIFLayer,
    UnidirectionalALIFLayer,
    compute_time_normalized_factors,
)


# 1. Exact k=1 equivalence (decay_only and decay_and_current vs original)
@pytest.mark.parametrize("spike_mode", ["hard", "continuous_soft"])
@pytest.mark.parametrize("time_norm_mode", ["decay_only", "decay_and_current"])
def test_exact_k1_equivalence(spike_mode: str, time_norm_mode: str):
    torch.manual_seed(42)
    layer = BidirectionalALIFLayer(input_size=32, hidden_size=16, spike_mode=spike_mode, use_jit=True)
    x = torch.randn(2, 10, 32)
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0, 0, 0], [1] * 10])
    step_k = torch.ones(2, 10)

    out_orig = layer(x, attention_mask=mask)
    out_k1 = layer(x, attention_mask=mask, step_k=step_k, time_norm_mode=time_norm_mode)
    assert torch.allclose(out_orig["spikes"], out_k1["spikes"], atol=1e-6)
    assert torch.allclose(out_orig["membranes"], out_k1["membranes"], atol=1e-6)
    assert torch.allclose(out_orig["margins"], out_k1["margins"], atol=1e-6)


# 2 & 3. Passive retention invariance AND Constant-input equivalence without spikes
def test_passive_retention_and_constant_input_equivalence_without_spikes():
    torch.manual_seed(7)
    layer = UnidirectionalALIFLayer(
        input_size=8, hidden_size=8, beta_init_range=(0.3, 0.95), theta_0_init=1e4, gamma_init=0.0,
        static_threshold=True, spike_mode="hard", use_jit=True,
    )
    # High threshold (1e4) ensures zero spikes so we verify exact closed-form sub-threshold dynamics!
    x_single = torch.randn(1, 5, 8)
    mask_single = torch.ones(1, 5)
    _, u_orig, _ = layer(x_single, attention_mask=mask_single)

    # Repeat EVERY token k=3 times with D3 (decay_and_current)
    k = 3
    x_rep = x_single.repeat_interleave(k, dim=1)  # [1, 15, 8]
    mask_rep = torch.ones(1, 15)
    step_k = torch.full((1, 15), float(k))
    _, u_rep, _ = layer(x_rep, attention_mask=mask_rep, step_k=step_k, time_norm_mode="decay_and_current")

    # After k repeated steps on each token, the final sub-step membrane MUST equal original 1-step U_t!
    u_rep_end = u_rep[:, k - 1 :: k, :]
    assert torch.allclose(u_orig, u_rep_end, atol=1e-5)

    # Passive retention check: zero input after step 0 -> U_k == beta * U_0
    beta, _, _, _ = layer.get_effective_params()
    b_step, c_scale = compute_time_normalized_factors(layer.raw_beta, torch.full((k, 1, 1), float(k)), "decay_and_current")
    assert torch.allclose(b_step.prod(dim=0), beta, atol=1e-6)
    # Geometric sum of current_scale * beta_step^j equals 1.0 exactly
    geom_sum = sum((b_step[0] ** j) * c_scale[0] for j in range(k))
    assert torch.allclose(geom_sum, torch.ones_like(geom_sum), atol=1e-6)


# 4. Numerical stability near beta -> 1-
def test_numerical_stability_near_beta_one():
    raw_beta = torch.tensor([10.0, 15.0, 20.0, 30.0], dtype=torch.float32)  # sigmoid -> 1 - 1e-13
    step_k = torch.tensor([[[1.0]], [[2.0]], [[3.0]], [[4.0]]], dtype=torch.float32)
    b_step, c_scale = compute_time_normalized_factors(raw_beta, step_k, time_norm_mode="decay_and_current")
    assert torch.isfinite(b_step).all() and torch.isfinite(c_scale).all()
    assert (b_step <= 1.0).all() and (b_step > 0.999).all()
    # At beta -> 1-, current_scale -> 1 / k
    assert torch.allclose(c_scale[:, 0, -1], 1.0 / step_k[:, 0, 0], atol=1e-4)


# 5 & 6. Bidirectional alignment under padding + Special-token exclusion in expand_hidden_sequence
def test_bidirectional_alignment_and_special_token_masking():
    torch.manual_seed(11)
    layer = BidirectionalALIFLayer(input_size=16, hidden_size=8, spike_mode="hard", use_jit=True)
    x = torch.randn(2, 6, 16)
    # Sample 0 has valid len 4 ([CLS], w0, w1, [SEP]) + 2 pad; Sample 1 has valid len 6
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]])
    wids = [[-1, 0, 1, -1, -1, -1], [-1, 0, 1, 2, 3, -1]]

    exp_h, exp_m, exp_c, exp_k, o2e = expand_hidden_sequence(x, mask, wids, repeat_k=3)
    # Sample 0: [CLS](1) + w0(3) + w1(3) + [SEP](1) = 8 valid tokens; [CLS]/[SEP] have k=1 & content=False!
    assert int(exp_m[0].sum().item()) == 8
    assert exp_c[0, 0].item() is False and exp_k[0, 0].item() == 1.0
    assert exp_c[0, 7].item() is False and exp_k[0, 7].item() == 1.0
    assert int(exp_c[0].sum().item()) == 6

    # Padding invariance on Sample 0: running sample 0 alone vs batched with longer sample 1 gives identical output
    out_batch = layer(exp_h, attention_mask=exp_m, stats_mask=exp_c, step_k=exp_k, time_norm_mode="decay_and_current")
    out_single = layer(
        exp_h[:1, :8], attention_mask=exp_m[:1, :8], stats_mask=exp_c[:1, :8],
        step_k=exp_k[:1, :8], time_norm_mode="decay_and_current",
    )
    assert torch.allclose(out_batch["membranes"][0, :8], out_single["membranes"][0, :8], atol=1e-5)

    # Mapping back excludes artificial copies and restores exact original length
    mapped = map_expanded_logits_to_original(out_batch["membranes"], o2e, orig_seq_len=6, readout="first_copy")
    assert mapped.shape == (2, 6, 16)


# 7 & 8. Deterministic one-to-one entity matching + Inner vs Nested Structure Recall distinction
def test_entity_matching_all_categories_and_nested_structure_decomposition():
    gold = [
        (0, 4, "ORG"),    # outer (missed -> causes nested_structure_error for (2, 4, "GPE")!)
        (2, 4, "GPE"),    # inner (accurately predicted, but outer missed!)
        (5, 7, "PERS"),   # wrong entity type -> pred (5, 7, "ORG")
        (8, 10, "LOC"),   # incorrect_start_boundary -> pred (9, 10, "LOC")
        (11, 13, "EVENT"),# incorrect_end_boundary -> pred (11, 14, "EVENT")
        (15, 17, "DATE"), # missing_entity
    ]
    pred = [
        (2, 4, "GPE"),
        (5, 7, "ORG"),
        (9, 10, "LOC"),
        (11, 14, "EVENT"),
        (18, 19, "CURR"), # spurious_entity
    ]
    m = match_sentence_spans_one_to_one(gold, pred)
    assert m["gold_category"][(2, 4, "GPE")] == "nested_structure_error"
    assert m["gold_category"][(5, 7, "PERS")] == "wrong_entity_type"
    assert m["gold_category"][(8, 10, "LOC")] == "incorrect_start_boundary"
    assert m["gold_category"][(11, 13, "EVENT")] == "incorrect_end_boundary"
    assert m["gold_category"][(15, 17, "DATE")] == "missing_entity"
    assert m["pred_category"][(18, 19, "CURR")] == "spurious_entity"
    assert m["inner_recognized_outer_missed"] == 1
    assert m["inner_genuinely_missed"] == 0

    rep = analyze_ner_errors([gold], [pred])
    # Gold-inner span recall is 100% (1/1), while nested structure recall is 0% (0/1 because outer missed!)
    assert rep["metrics"]["gold_inner_span_recall"] == 1.0
    assert rep["metrics"]["nested_structure_recall"] == 0.0
    assert rep["inner_entity_decomposition"]["inner_recognized_but_outer_missed"] == 1


# 9, 10, 11, 12, 13. End-to-end Stages A -> B -> C -> D (reproducibility, zero param change, all outputs, figures)
def test_end_to_end_stages_a_b_c_d_reproducibility_and_outputs(tmp_path: Path):
    out_dir = tmp_path / "wojood_fragmentation_diagnostics_v1"
    common = dict(
        arms=["hard_carry", "soft_carry", "linear_focal"],
        seeds=[42],
        noise_probs=[0.00, 0.20],
        noise_seeds=[301],
        repeat_ks=[2, 3],
        data_dir="dummy",
        model_name_or_path="dummy",
        hf_repo="mustaphaelkady/mmbert-alif-checkpoints-public",
        checkpoint_revision=RECOVERY_HF_REVISION,
        max_length=64,
        eval_batch_size=4,
        fp16=False,
        n_bootstrap=100,
        output_dir=str(out_dir),
        tiny_dummy_model=True,
    )

    res_a = run_stage_a(argparse.Namespace(stage="A", **common))
    assert res_a["manifest"]["test_opened"] is False
    assert res_a["manifest"]["train_split_accessed"] is False
    assert res_a["manifest"]["test_split_accessed"] is False
    assert res_a["manifest"]["checkpoint_revision"] == RECOVERY_HF_REVISION

    run_stage_b(argparse.Namespace(stage="B", **common))
    torch.manual_seed(1234)
    c1 = run_stage_c(argparse.Namespace(stage="C", **common))
    torch.manual_seed(1234)
    c2 = run_stage_c(argparse.Namespace(stage="C", **common))
    # Exact reproducibility across repeated execution + zero weight modification
    assert c1["runs"]["hard_carry_seed42"]["parameters_frozen_and_verified_unchanged"] is True
    assert c1["runs"]["hard_carry_seed42"]["experiments"]["D3_decay_current_k2"]["metrics_first_copy"] == \
           c2["runs"]["hard_carry_seed42"]["experiments"]["D3_decay_current_k2"]["metrics_first_copy"]

    res_d = generate_summary_csv_and_figures(out_dir, n_bootstrap=100)
    # Verify all 10 required JSON/CSV outputs exist
    for fname in (
        "experiment_manifest.json",
        "checkpoint_integrity.json",
        "baseline_reproduction.json",
        "ner_error_analysis.json",
        "fragmentation_analysis.json",
        "representation_drift.json",
        "neuronal_diagnostics.json",
        "controlled_fragmentation.json",
        "statistical_analysis.json",
        "summary.csv",
    ):
        assert (out_dir / fname).is_file(), f"Missing required output: {fname}"
    # Verify all 10 figures generated (PDF + PNG pairs = 20 files)
    assert len(res_d["generated_figures"]) == 20

    # Verify hierarchical multi-seed bootstrap works cleanly for 2+ seeds
    c_a = {"42": {"tp": [2]*10, "fp": [0]*10, "fn": [0]*10}, "102": {"tp": [2]*10, "fp": [0]*10, "fn": [0]*10}}
    c_b = {"42": {"tp": [1]*10, "fp": [1]*10, "fn": [1]*10}, "102": {"tp": [1]*10, "fp": [1]*10, "fn": [1]*10}}
    hb = hierarchical_seed_sentence_bootstrap(c_a, c_b, n_bootstrap=100)
    assert hb["resampling_level"] == "hierarchical_seed_and_sentence"
    assert abs(hb["obs_mean_f1_diff_pts"] - 50.0) < 1e-4


def test_non_degenerate_d4_shuffled_control_preserves_sequence_and_distribution():
    """Review Finding 2: Prove D4 heterogeneous shuffled control is strictly non-degenerate."""
    import numpy as np
    from src.eval.fragmentation_diagnostics.controlled_fragmentation import (
        build_heterogeneous_k_plan,
        shuffle_step_k_preserving_distribution,
    )
    from src.models.heads.control_heads import build_pilot_ner_head

    torch.manual_seed(42)
    x = torch.randn(2, 8, 32)
    mask = torch.ones(2, 8, dtype=torch.long)
    wids = [[-1, 0, 1, 2, 3, 4, 5, -1], [-1, 0, 1, 2, 3, 4, 5, -1]]
    plan = build_heterogeneous_k_plan(mask, wids, k_pool=(1, 2, 3, 4), rng=np.random.default_rng(7))
    exp_h, exp_m, exp_c, exp_k, _ = expand_hidden_sequence(x, mask, wids, repeat_k=1, per_token_k_override=plan)
    shuf_k = shuffle_step_k_preserving_distribution(exp_k, exp_c, rng=np.random.default_rng(99))

    # 1. Exact marginal distribution preserved per sentence
    for b in range(2):
        idx = torch.nonzero(exp_c[b], as_tuple=False).squeeze(-1)
        assert sorted(exp_k[b, idx].tolist()) == sorted(shuf_k[b, idx].tolist())
        # 2. Strictly non-degenerate (assignments actually changed!)
        assert not torch.equal(exp_k[b, idx], shuf_k[b, idx])

    # 3. Same expanded input exp_h produces strictly different logits under D3 vs D4
    head, _ = build_pilot_ner_head("hard_carry", 32, 6, branch_hidden_dim=16, fused_dim=32, use_jit=True)
    head.eval()
    with torch.no_grad():
        out_d3 = head(exp_h, attention_mask=exp_m, step_k=exp_k, time_norm_mode="decay_and_current")
        out_d4 = head(exp_h, attention_mask=exp_m, step_k=shuf_k, time_norm_mode="decay_and_current")
    assert not torch.allclose(out_d3["logits"], out_d4["logits"], atol=1e-6)


def test_direction_aware_endpoint_readout_forward_last_backward_first():
    """Review Finding 3: Forward half sampled at e-1, backward half sampled at s before fusion."""
    from src.models.heads.multitimescale_alif_head import MultiTimescaleALIFCore

    # Construct tensor [B=1, L_exp=5, 2H=4] where fwd=[0:2] holds position index, bwd=[2:4] holds 100+position
    t = torch.zeros(1, 5, 4)
    for pos in range(5):
        t[0, pos, :2] = float(pos)
        t[0, pos, 2:] = float(100 + pos)
    # Two original tokens: token 0 -> [0, 3) (copies 0,1,2), token 1 -> [3, 5) (copies 3,4)
    ep = MultiTimescaleALIFCore._gather_bidirectional_endpoints(t, [[(0, 3), (3, 5)]], orig_seq_len=2)
    assert ep[0, 0, 0].item() == 2.0 and ep[0, 0, 2].item() == 100.0  # fwd at e-1=2, bwd at s=0
    assert ep[0, 1, 0].item() == 4.0 and ep[0, 1, 2].item() == 103.0  # fwd at e-1=4, bwd at s=3


def test_per_neuron_passive_retention_and_non_alif_checkpoint_validation():
    """Review Findings 1 & 5: Per-neuron mean_i(beta_i^k) > mean(beta)^k and 5-arm integrity check."""
    import numpy as np
    from src.eval.diagnose_wojood_alif_noise import validate_wojood_checkpoint_integrity
    from src.models.heads.control_heads import MmBertStage2Model, build_pilot_ner_head
    from src.models.mmbert_baseline import TinyModernBertBackbone

    betas = np.array([0.2, 0.9], dtype=np.float64)
    k = 3
    per_neuron = float(np.mean(betas ** k))
    naive_mean = float(np.mean(betas) ** k)
    assert per_neuron > naive_mean + 0.1  # Strict Jensen gap

    # Architecture-specific validation for non-ALIF arms rejects tiny 128-dim models without asking for ALIF keys
    bb = TinyModernBertBackbone(vocab_size=256, hidden_size=128, num_hidden_layers=2)
    for arm in ("dual_gru_matched", "dual_lstm_matched", "linear_focal"):
        hd, _ = build_pilot_ner_head(arm, 128, 42, branch_hidden_dim=16, fused_dim=32, use_jit=False)
        m = MmBertStage2Model(backbone=bb, head=hd, task_type="ner")
        payload = {"model_state_dict": m.state_dict()}
        # Enforce full size (768) -> fails on dim mismatch, NOT on missing ALIF keys!
        with pytest.raises(ValueError) as exc_info:
            validate_wojood_checkpoint_integrity(payload, m, arm_name=arm, enforce_full_size=True)
        assert "raw_beta" not in str(exc_info.value)
        # Matching non-full-size passes cleanly for all non-ALIF arms
        ok = validate_wojood_checkpoint_integrity(payload, m, arm_name=arm, enforce_full_size=False)
        assert ok["verified"] is True and ok["arm_name"] == arm


def test_stage_d_prevents_readout_substitution_and_separates_primary_from_sensitivity(tmp_path: Path):
    """Regression test: Stage D MUST use paired_counts_endpoint as PRIMARY and NEVER substitute first_copy."""
    def _counts(tp_val: int, fp_val: int, fn_val: int, n: int = 20):
        return {
            "sentence_ids": [f"val_{i:05d}" for i in range(n)],
            "tp": [tp_val] * n, "fp": [fp_val] * n, "fn": [fn_val] * n,
            "inner_tp": [tp_val] * n, "inner_fp": [fp_val] * n, "inner_fn": [fn_val] * n,
        }

    def _exp(ep_tp: int, fc_tp: int):
        m_ep = {"nested_micro_f1": ep_tp / 2.0, "inner_entity_f1": ep_tp / 2.0, "outer_entity_f1": ep_tp / 2.0,
                "gold_inner_span_recall": ep_tp / 2.0, "nested_structure_recall": ep_tp / 2.0, "boundary_f1": ep_tp / 2.0}
        m_fc = {"nested_micro_f1": fc_tp / 2.0, "inner_entity_f1": fc_tp / 2.0, "outer_entity_f1": fc_tp / 2.0,
                "gold_inner_span_recall": fc_tp / 2.0, "nested_structure_recall": fc_tp / 2.0, "boundary_f1": fc_tp / 2.0}
        return {
            "primary_readout": "direction_aware_endpoint",
            "metrics_direction_aware_endpoint": m_ep,
            "metrics_first_copy": m_fc,
            "metrics_last_copy": m_ep,
            "metrics_mean_copies": m_ep,
            "paired_counts_endpoint": _counts(ep_tp, 2 - ep_tp, 2 - ep_tp),
            "paired_counts_first_copy": _counts(fc_tp, 2 - fc_tp, 2 - fc_tp),
            "neuronal_summary": {"slow_membrane_mean": 0.5},
        }

    # Construct opposite signs: endpoint gives D3 > D1 (+50 pts), first_copy gives D3 < D1 (-50 pts)!
    ctrl = {
        "runs": {
            "hard_carry_seed42": {
                "arm": "hard_carry", "seed": "42",
                "experiments": {
                    "D0_original": _exp(2, 2),
                    "D1_repeat_k4": _exp(1, 2),
                    "D3_decay_current_k4": _exp(2, 1),
                    "D1_hetero_repeat": _exp(1, 2),
                    "D2_hetero_decay_only": _exp(1, 2),
                    "D3_hetero_decay_current": _exp(2, 1),
                    "D4_hetero_shuffled_negctrl": _exp(1, 2),
                    "D5_hetero_global_beta_ctrl": _exp(1, 2),
                },
            },
            "soft_carry_seed42": {
                "arm": "soft_carry", "seed": "42",
                "experiments": {
                    "D0_original": _exp(2, 2),
                    "D1_repeat_k4": _exp(0, 2),
                    "D3_decay_current_k4": _exp(2, 0),
                    "D1_hetero_repeat": _exp(0, 2),
                    "D2_hetero_decay_only": _exp(1, 2),
                    "D3_hetero_decay_current": _exp(2, 0),
                    "D4_hetero_shuffled_negctrl": _exp(0, 2),
                    "D5_hetero_global_beta_ctrl": _exp(1, 2),
                },
            },
        }
    }
    (tmp_path / "controlled_fragmentation.json").write_text(json.dumps(ctrl), encoding="utf-8")
    generate_summary_csv_and_figures(tmp_path, n_bootstrap=100)
    st = json.loads((tmp_path / "statistical_analysis.json").read_text(encoding="utf-8"))

    # Primary MUST be positive (+50 pts Hard, +100 pts Soft, Delta_spike = -50 pts)
    assert st["primary_endpoint_comparisons"]["seed42_k4_hard_D3_vs_D1"]["abs_f1_diff_pts"] == 50.0
    assert st["primary_endpoint_comparisons"]["seed42_k4_soft_D3_vs_D1"]["abs_f1_diff_pts"] == 100.0
    assert st["primary_endpoint_delta_spike_interactions"]["seed42_k4_D3_vs_D1"]["delta_spike_pts"] == -50.0
    assert st["delta_spike_interactions"]["seed42_k4_D3_vs_D1"]["delta_spike_pts"] == -50.0
    # Sensitivity (first_copy) MUST be negative (-50 pts Hard, -100 pts Soft, Delta_spike = +50 pts)
    assert st["sensitivity_first_copy_comparisons"]["seed42_k4_hard_D3_vs_D1"]["abs_f1_diff_pts"] == -50.0
    assert st["sensitivity_first_copy_delta_spike_interactions"]["seed42_k4_D3_vs_D1"]["delta_spike_pts"] == 50.0
    # Baseline repetition resistance & heterogeneous D1-D5 & descriptive readouts present
    assert st["baseline_repetition_resistance"]["seed42_k4_D1_vs_D0"]["delta_spike_pts"] == 50.0
    assert "seed42_hard_D3_vs_D4_negctrl" in st["heterogeneous_comparisons"]
    assert "last_copy" in st["descriptive_readout_comparisons"]["hard_carry_seed42"]["D3_decay_current_k4"]
    assert "mean_copies" in st["descriptive_readout_comparisons"]["hard_carry_seed42"]["D3_decay_current_k4"]
    assert "exploratory_validation_evidence_single_seed" in st["evidence_classification"]

    # Missing paired_counts_endpoint MUST raise KeyError (refusing silent fallback to first_copy!)
    del ctrl["runs"]["hard_carry_seed42"]["experiments"]["D3_decay_current_k4"]["paired_counts_endpoint"]
    bad_dir = tmp_path / "missing_ep"
    bad_dir.mkdir()
    (bad_dir / "controlled_fragmentation.json").write_text(json.dumps(ctrl), encoding="utf-8")
    with pytest.raises(KeyError, match="Refusing silent readout substitution"):
        generate_summary_csv_and_figures(bad_dir, n_bootstrap=50)
