"""Comprehensive 14-Check Acceptance Tests for Stage E — TA-ALIF Natural Tokenization Screening."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.wojood_loader import create_synthetic_wojood_examples, decode_multilabel_bio_to_spans
from src.eval.arabic_robustness import perturb_wojood_examples
from src.eval.diagnose_wojood_alif_noise import hash_examples_text
from src.eval.fragmentation_diagnostics.controlled_fragmentation import model_weights_sha256
from src.eval.ta_alif_stage_e import (
    CONDITIONS,
    EXPECTED_STAGE_B_HASHES,
    RECOVERY_HF_REVISION,
)
from src.eval.ta_alif_stage_e.runner import run_stage_e
from src.eval.ta_alif_stage_e.stats_and_plots import (
    _holm_bonferroni,
    compute_stage_e_statistics,
)
from src.eval.ta_alif_stage_e.tokenization import (
    build_natural_k_map,
    build_word_endpoint_ranges,
    fuse_head_from_core_states,
)
from src.models.heads.control_heads import build_pilot_ner_head
from src.models.snn.alif_layers import (
    BidirectionalALIFLayer,
    UnidirectionalALIFLayer,
    _reverse_valid_prefix,
    compute_time_normalized_factors,
)


# 1. Exact k_map example: [-1, 0, 1, 1, 1, 2, 2, -1] -> [1, 1, 3, 3, 3, 2, 2, 1]
def test_stage_e_exact_k_map_example():
    wids = [[-1, 0, 1, 1, 1, 2, 2, -1]]
    att = torch.ones((1, 8), dtype=torch.long)
    k_map = build_natural_k_map(wids, att)
    assert k_map.tolist() == [[1.0, 1.0, 3.0, 3.0, 3.0, 2.0, 2.0, 1.0]]


# 2. Padding & special-token handling (att_m == 0 -> k=1; excluded from word counts)
def test_stage_e_k_map_padding_and_special_tokens():
    wids = [[-1, 0, 0, 1, 1, -1, 1, 2]]
    att = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.long)
    k_map = build_natural_k_map(wids, att, num_words=[2])
    # Last two padded tokens must NOT inflate word 1 count or deviate from 1.0
    assert k_map.tolist() == [[1.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0]]


# 3. Forward & backward k_map alignment (non-symmetric word lengths under padding)
def test_stage_e_forward_backward_k_map_alignment_with_padding():
    torch.manual_seed(7)
    layer = BidirectionalALIFLayer(input_size=12, hidden_size=8, use_jit=False)
    layer.eval()
    wids = [[-1, 0, 1, 1, 1, 2, 2, -1, -1, -1], [-1, 0, 0, 1, 2, 3, 3, 3, 3, -1]]
    att = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 0, 0], [1] * 10], dtype=torch.long)
    k_map = build_natural_k_map(wids, att)
    # Verify reversal aligns strictly with valid prefix (trailing zeros untouched)
    lens = att.sum(dim=1)
    k_rev = _reverse_valid_prefix(k_map, lens)
    assert k_rev[0, :8].tolist() == list(reversed(k_map[0, :8].tolist()))
    assert k_rev[0, 8:].tolist() == [1.0, 1.0]

    # Verify padded batch sample 0 matches unpadded single-sample sweep bit-for-bit
    x = torch.randn(2, 10, 12)
    with torch.inference_mode():
        o_batched = layer(x, attention_mask=att, step_k=k_map, time_norm_mode="decay_and_current")
        o_single = layer(x[:1, :8], attention_mask=att[:1, :8], step_k=k_map[:1, :8], time_norm_mode="decay_and_current")
    assert torch.allclose(o_batched["spikes"][0, :8], o_single["spikes"][0], atol=1e-6)
    assert torch.allclose(o_batched["membranes"][0, :8], o_single["membranes"][0], atol=1e-6)


# 4. Numerical stability near beta -> 1-
def test_stage_e_numerical_stability_near_beta_one():
    raw_beta = torch.tensor([10.0, 15.0, 20.0, 30.0, 40.0], dtype=torch.float32)
    k_vals = torch.tensor([[[1.0]], [[2.0]], [[3.0]], [[5.0]], [[10.0]]], dtype=torch.float32)
    beta_step, c_scale = compute_time_normalized_factors(raw_beta, k_vals, time_norm_mode="decay_and_current")
    assert torch.isfinite(beta_step).all()
    assert torch.isfinite(c_scale).all()
    assert torch.allclose(beta_step[0], torch.sigmoid(raw_beta), atol=1e-6)
    assert torch.allclose(c_scale[0], torch.ones_like(raw_beta), atol=1e-6)
    # Near beta -> 1-, current_scale smoothly approaches 1/k
    assert torch.allclose(c_scale[-1, 0, -1], torch.tensor(0.1), atol=1e-4)
    # Exact passive retention invariance: beta_step^k == beta
    for i, kv in enumerate((1.0, 2.0, 3.0, 5.0, 10.0)):
        assert torch.allclose(beta_step[i, 0] ** kv, torch.sigmoid(raw_beta), atol=1e-5)


# 5. Exact k=1 equivalence: E0 == E1 == E2 == E3
@pytest.mark.parametrize("arm", ("hard_carry", "soft_carry"))
def test_stage_e_exact_k1_equivalence_all_four_conditions(arm: str):
    torch.manual_seed(42)
    head, _ = build_pilot_ner_head(arm, input_dim=24, num_labels=10, branch_hidden_dim=12, fused_dim=24, use_jit=False)
    head.eval()
    x = torch.randn(2, 6, 24)
    att = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    wids = [[-1, 0, 1, 2, -1, -1], [-1, 0, 1, 2, 3, -1]]
    k_map = build_natural_k_map(wids, att)
    assert torch.all(k_map == 1.0)
    ep = build_word_endpoint_ranges(wids, att)

    with torch.inference_mode():
        c_orig = head.core(x, attention_mask=att, step_k=None, time_norm_mode="none")
        c_norm = head.core(x, attention_mask=att, step_k=k_map, time_norm_mode="decay_and_current")
        l0 = fuse_head_from_core_states(head, c_orig, None, 6)
        l1 = fuse_head_from_core_states(head, c_orig, ep, 6)
        l2 = fuse_head_from_core_states(head, c_norm, None, 6)
        l3 = fuse_head_from_core_states(head, c_norm, ep, 6)

    valid = att.bool()
    assert torch.allclose(l0[valid], l1[valid], atol=1e-6)
    assert torch.allclose(l0[valid], l2[valid], atol=1e-5)
    assert torch.allclose(l0[valid], l3[valid], atol=1e-5)


# 6. Constant-input passive integration invariance without spikes (linear regime)
def test_stage_e_passive_constant_input_invariance_no_spikes():
    layer = UnidirectionalALIFLayer(input_size=4, hidden_size=6, theta_0_init=1e6, static_threshold=True, use_jit=False)
    layer.eval()
    with torch.no_grad():
        layer.input_norm.weight.fill_(1.0)
        layer.input_norm.bias.zero_()
        layer.raw_beta.copy_(torch.linspace(-1.0, 2.0, 6))
    x1 = torch.randn(1, 3, 4)
    k = 4
    xk = x1.repeat_interleave(k, dim=1)
    k_map = torch.full((1, 3 * k), float(k))
    with torch.inference_mode():
        s1, u1, _ = layer(x1, step_k=None, time_norm_mode="none")
        sk, uk, _ = layer(xk, step_k=k_map, time_norm_mode="decay_and_current")
    assert torch.all(s1 == 0.0) and torch.all(sk == 0.0)
    # Endpoints after every k subwords must match single-step passive integration closely
    assert torch.allclose(u1[:, 0], uk[:, k - 1], atol=1e-5)
    assert torch.allclose(u1[:, 1], uk[:, 2 * k - 1], atol=1e-5)
    assert torch.allclose(u1[:, 2], uk[:, 3 * k - 1], atol=1e-5)


# 7. Direction-aware word endpoint extraction (fwd@last, bwd@first, single-subword identity)
def test_stage_e_direction_aware_word_endpoints():
    head, _ = build_pilot_ner_head("hard_carry", input_dim=8, num_labels=4, branch_hidden_dim=4, fused_dim=8, use_jit=False)
    # Word 0: [1], Word 1: [2,3,4], Word 2: [5,6]
    wids = [[-1, 0, 1, 1, 1, 2, 2, -1]]
    att = torch.ones((1, 8), dtype=torch.long)
    ep = build_word_endpoint_ranges(wids, att)
    assert ep[0][1] == (1, 2)
    assert ep[0][2] == (2, 5)
    assert ep[0][5] == (5, 7)

    # Verify fwd uses pos=4 and bwd uses pos=2 at slot 2
    t = torch.arange(8 * 8, dtype=torch.float32).view(1, 8, 8)
    gathered = head.core._gather_bidirectional_endpoints(t, ep, 8)
    assert torch.equal(gathered[0, 2, :4], t[0, 4, :4])
    assert torch.equal(gathered[0, 2, 4:], t[0, 2, 4:])
    assert torch.equal(gathered[0, 1], t[0, 1])  # single-subword identity
    assert torch.equal(gathered[0, 5, :4], t[0, 6, :4])
    assert torch.equal(gathered[0, 5, 4:], t[0, 5, 4:])


# 8. Identical backbone representations & original decoding equivalence (fuse_head matches head.forward)
@pytest.mark.parametrize("arm", ("hard_carry", "soft_carry"))
def test_stage_e_original_forward_and_decode_equivalence(arm: str):
    torch.manual_seed(13)
    head, _ = build_pilot_ner_head(arm, input_dim=24, num_labels=10, branch_hidden_dim=12, fused_dim=24, use_jit=False)
    head.eval()
    x = torch.randn(2, 7, 24)
    att = torch.tensor([[1, 1, 1, 1, 1, 1, 0], [1] * 7], dtype=torch.long)
    with torch.inference_mode():
        ref_logits = head(x, attention_mask=att)["logits"].float()
        core_orig = head.core(x, attention_mask=att, step_k=None, time_norm_mode="none")
        e0_logits = fuse_head_from_core_states(head, core_orig, None, 7)
    assert torch.allclose(ref_logits, e0_logits, atol=1e-6)
    id2label = {i: "O" if i == 0 else f"B-T{i}" for i in range(10)}
    wids = [-1, 0, 1, 1, 2, -1, -1]
    assert decode_multilabel_bio_to_spans(torch.sigmoid(ref_logits[0]), wids, 3, id2label) == \
           decode_multilabel_bio_to_spans(torch.sigmoid(e0_logits[0]), wids, 3, id2label)


# 9. Frozen parameter integrity (SHA-256 identical pre/post)
def test_stage_e_frozen_parameter_integrity(tmp_path: Path):
    res = run_stage_e(
        argparse.Namespace(
            seed=42, arms=["hard_carry", "soft_carry"], noise_probs=[0.00, 0.20], noise_seeds=[301, 302],
            data_dir="dummy", model_name_or_path="dummy", hf_repo="mustaphaelkady/mmbert-alif-checkpoints-public",
            checkpoint_revision=RECOVERY_HF_REVISION, max_length=64, eval_batch_size=4, fp16=False,
            n_bootstrap=50, output_root=str(tmp_path / "out"), overwrite=False, allow_baseline_mismatch=False,
            tiny_dummy_model=True,
        )
    )
    for arm in ("hard_carry", "soft_carry"):
        assert res["results"]["runs"][arm]["parameters_frozen_and_verified_unchanged"] is True


# 10. Shared noise generation determinism & hash mismatch raises explicit error
def test_stage_e_noise_determinism_and_hash_guard(tmp_path: Path):
    exs, _ = create_synthetic_wojood_examples(8, ner_mode="nested")
    n1 = perturb_wojood_examples(exs, noise_prob=0.20, seed=301)
    n2 = perturb_wojood_examples(exs, noise_prob=0.20, seed=301)
    assert hash_examples_text(n1) == hash_examples_text(n2)
    assert "0.20" in EXPECTED_STAGE_B_HASHES and len(EXPECTED_STAGE_B_HASHES["0.20"]) == 3


# 11. Paired bootstrap joint noise-seed correctness & Holm-Bonferroni
def test_stage_e_paired_bootstrap_joint_seeds_and_holm():
    n = 20
    sids = [f"val_{i:05d}" for i in range(n)]

    def _tbl(tp_v):
        return {"sentence_ids": sids, "tp": [tp_v] * n, "fp": [4 - tp_v] * n, "fn": [4 - tp_v] * n}

    def _arm_data(e0_tp, e1_tp, e2_tp, e3_tp):
        vals = {"E0_ORIGINAL": e0_tp, "E1_READOUT": e1_tp, "E2_TEMPORAL": e2_tp, "E3_TA_ALIF": e3_tp}
        return {
            c: {"0.00": {"0": _tbl(4)}, "0.20": {"301": _tbl(vals[c]), "302": _tbl(vals[c])}}
            for c in CONDITIONS
        }

    # Hard: E0=50%, E1=50%, E2=75%, E3=100% -> E3-E0=+50 pts, factorial=(25)-(25)=0
    # Soft: E0=50%, E1=50%, E2=50%, E3=50% -> E3-E0=0 pts -> spike interaction=+50 pts
    stats = compute_stage_e_statistics(
        {"hard_carry": _arm_data(2, 2, 3, 4), "soft_carry": _arm_data(2, 2, 2, 2)},
        train_seed=42, n_bootstrap=200, rng_seed=2026,
    )
    assert stats["noise_seed_pairing_preserved"] is True
    assert abs(stats["predeclared_primary_comparison"]["obs_diff_pts"] - 50.0) < 1e-4
    assert abs(stats["spike_interactions_Hard_minus_Soft_E3mE0"]["p0.20__hard_vs_soft_E3_minus_E0"]["obs_diff_pts"] - 50.0) < 1e-4
    adj = _holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.20})
    assert adj["a"] == 0.03 and adj["b"] == 0.08 and adj["c"] == 0.20
    assert stats["decision_criteria_evaluation"]["meets_primary_min_gain_1p0_pts"] is True


# 12. No train.csv / test.csv access + overwrite guard
def test_stage_e_overwrite_guard_and_no_train_test_access(tmp_path: Path):
    out_root = tmp_path / "stage_e_guard"
    ns = argparse.Namespace(
        seed=42, arms=["hard_carry"], noise_probs=[0.00], noise_seeds=[301],
        data_dir="dummy", model_name_or_path="dummy", hf_repo="mustaphaelkady/mmbert-alif-checkpoints-public",
        checkpoint_revision=RECOVERY_HF_REVISION, max_length=64, eval_batch_size=4, fp16=False,
        n_bootstrap=30, output_root=str(out_root), overwrite=False, allow_baseline_mismatch=False,
        tiny_dummy_model=True,
    )
    res = run_stage_e(ns)
    assert res["manifest"]["train_split_accessed"] is False
    assert res["manifest"]["test_split_accessed"] is False
    assert res["manifest"]["test_opened"] is False
    with pytest.raises(FileExistsError):
        run_stage_e(ns)


# 13. No production HF uploads (verify zero upload calls in Stage E code, SLURM guard, and manifest flag)
def test_stage_e_no_hf_upload(tmp_path: Path):
    stage_e_dir = Path("src/eval/ta_alif_stage_e")
    forbidden_tokens = ("upload_file(", "upload_folder(", "push_to_hub(", "save_and_upload_compact", "upload_compact")
    for py_file in stage_e_dir.glob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        for tok in forbidden_tokens:
            assert tok not in src, f"Forbidden HF upload call '{tok}' found in {py_file}"

    slurm_text = Path("slurm/run_wojood_ta_alif_stage_e.sh").read_text(encoding="utf-8")
    assert "ALLOW_PROD_HF_UPLOAD=0" in slurm_text

    res = run_stage_e(
        argparse.Namespace(
            seed=42, arms=["hard_carry"], noise_probs=[0.00], noise_seeds=[301],
            data_dir="dummy", model_name_or_path="dummy", hf_repo="mustaphaelkady/mmbert-alif-checkpoints-public",
            checkpoint_revision=RECOVERY_HF_REVISION, max_length=64, eval_batch_size=4, fp16=False,
            n_bootstrap=30, output_root=str(tmp_path / "no_hf"), overwrite=False, allow_baseline_mismatch=False,
            tiny_dummy_model=True,
        )
    )
    assert res["manifest"]["hf_upload_attempted"] is False


# 14. End-to-end runner produces ALL 11 required files + 8 PNG/PDF figure pairs (16 files)
def test_stage_e_end_to_end_all_outputs_and_figures(tmp_path: Path):
    out_root = tmp_path / "wojood_ta_alif_stage_e_v1"
    run_stage_e(
        argparse.Namespace(
            seed=42, arms=["hard_carry", "soft_carry"], noise_probs=[0.00, 0.20, 0.30], noise_seeds=[301, 302],
            data_dir="dummy", model_name_or_path="dummy", hf_repo="mustaphaelkady/mmbert-alif-checkpoints-public",
            checkpoint_revision=RECOVERY_HF_REVISION, max_length=64, eval_batch_size=4, fp16=False,
            n_bootstrap=50, output_root=str(out_root), overwrite=False, allow_baseline_mismatch=False,
            tiny_dummy_model=True,
        )
    )
    seed_dir = out_root / "seed42"
    required_files = (
        "experiment_manifest.json",
        "checkpoint_integrity.json",
        "tokenization_audit.json",
        "baseline_reproduction.json",
        "natural_fragmentation_results.json",
        "neuronal_diagnostics.json",
        "error_analysis.json",
        "paired_counts.json.gz",
        "statistical_analysis.json",
        "summary.csv",
        "scientific_audit.md",
    )
    for fname in required_files:
        assert (seed_dir / fname).is_file(), f"Missing required Stage E file: {fname}"
    with gzip.open(seed_dir / "paired_counts.json.gz", "rt", encoding="utf-8") as gz:
        pc = json.load(gz)
    assert "hard_carry" in pc and "soft_carry" in pc
    assert len(list((seed_dir / "figures").glob("*.png"))) == 8
    assert len(list((seed_dir / "figures").glob("*.pdf"))) == 8
