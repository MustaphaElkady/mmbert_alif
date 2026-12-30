"""Unit, Numerical Equivalence, Gradient, Diagnostic, and Safe-Backup Tests for Phase 1 E3 Damped Reset."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

from src.data.simple_tokenizer import SimpleArabicTokenizer
from src.data.wojood_loader import create_synthetic_wojood_examples
from src.eval.arabic_robustness import perturb_wojood_examples
from src.eval.diagnose_wojood_alif_noise import (
    compute_delta_spike_interaction,
    measure_word_level_fragmentation,
    run_pretraining_diagnostics,
)
from src.eval.wojood_alif_e3_reset import resolve_exp_tag, run_e3_reset_experiment
from src.models.heads.control_heads import build_pilot_ner_head, count_trainable_params
from src.models.snn.alif_layers import UnidirectionalALIFLayer


@pytest.mark.parametrize("spike_mode", ["hard", "continuous_soft"])
@pytest.mark.parametrize("use_jit", [True, False])
def test_e0_and_e3a_eta1_are_bit_for_bit_identical(spike_mode: str, use_jit: bool):
    """Requirement 4: Verify reset_eta=1.0 reproduces original E0 adaptive reset exactly (forward + backward)."""
    torch.manual_seed(42)
    x = torch.randn(2, 12, 32, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], [1] * 12])

    torch.manual_seed(123)
    layer_e0 = UnidirectionalALIFLayer(
        input_size=32, hidden_size=16, spike_mode=spike_mode, use_jit=use_jit,
    )
    layer_e3a_1 = UnidirectionalALIFLayer(
        input_size=32, hidden_size=16, spike_mode=spike_mode, use_jit=use_jit,
        reset_mode="damped_adapted", reset_eta=1.0, reset_learnable=False,
    )
    layer_e3a_1.load_state_dict(layer_e0.state_dict())

    s0, u0, m0 = layer_e0(x, attention_mask=mask)
    x2 = x.detach().clone().requires_grad_(True)
    s1, u1, m1 = layer_e3a_1(x2, attention_mask=mask)

    assert torch.equal(s0, s1)
    assert torch.equal(u0, u1)
    assert torch.equal(m0, m1)

    (s0.sum() + u0.sum()).backward()
    (s1.sum() + u1.sum()).backward()
    assert torch.allclose(x.grad, x2.grad, atol=1e-7)
    for (n0, p0), (n1, p1) in zip(layer_e0.named_parameters(), layer_e3a_1.named_parameters()):
        assert n0 == n1
        assert torch.allclose(p0.grad, p1.grad, atol=1e-7)


@pytest.mark.parametrize("reset_mode,eta", [("damped_adapted", 0.50), ("damped_base", 0.50), ("damped_base", 0.25)])
def test_e3a_and_e3b_match_exact_step_by_step_equations(reset_mode: str, eta: float):
    """Verify JIT and non-JIT E3a/E3b match the hand-derived recurrence equations exactly."""
    torch.manual_seed(7)
    layer_jit = UnidirectionalALIFLayer(
        input_size=16, hidden_size=8, spike_mode="hard", use_jit=True,
        reset_mode=reset_mode, reset_eta=eta, reset_learnable=False,
    )
    layer_py = UnidirectionalALIFLayer(
        input_size=16, hidden_size=8, spike_mode="hard", use_jit=False,
        reset_mode=reset_mode, reset_eta=eta, reset_learnable=False,
    )
    layer_py.load_state_dict(layer_jit.state_dict())

    x = torch.randn(2, 10, 16)
    mask = torch.ones(2, 10)
    sj, uj, mj = layer_jit(x, attention_mask=mask)
    sp, up, mp = layer_py(x, attention_mask=mask)
    assert torch.allclose(sj, sp, atol=1e-6)
    assert torch.allclose(uj, up, atol=1e-6)
    assert torch.allclose(mj, mp, atol=1e-6)

    # Hand-verify exact recurrence on x
    with torch.no_grad():
        currents = layer_jit.input_proj(layer_jit.input_norm(x.float()))
        beta, rho, theta_0, gamma_eff = layer_jit.get_effective_params()
        u = torch.zeros(2, 8)
        b = torch.zeros(2, 8)
        s_prev = torch.zeros(2, 8)
        for t in range(10):
            theta_prev = theta_0 + gamma_eff * b
            ref = theta_0 if reset_mode == "damped_base" else theta_prev
            u = beta * u + currents[:, t, :] - eta * ref * s_prev
            b = rho * b + s_prev
            theta_t = theta_0 + gamma_eff * b
            margin = u - theta_t
            s_prev = (margin >= 0.0).float()
            assert torch.allclose(uj[:, t, :], u, atol=1e-5)
            assert torch.allclose(sj[:, t, :], s_prev, atol=1e-6)


def test_exact_parameter_counts_e0_e3a_e3b_e3c():
    """E0/E3a/E3b have identical parameter counts (+0); E3c adds exactly +4*H trainable params (+768 at H=192)."""
    h_e0, _ = build_pilot_ner_head("hard_carry", 768, 42, branch_hidden_dim=192, fused_dim=384, use_jit=False)
    h_e3a, _ = build_pilot_ner_head(
        "hard_carry", 768, 42, branch_hidden_dim=192, fused_dim=384, use_jit=False,
        reset_mode="damped_adapted", reset_eta=0.50, reset_learnable=False,
    )
    h_e3b, _ = build_pilot_ner_head(
        "hard_carry", 768, 42, branch_hidden_dim=192, fused_dim=384, use_jit=False,
        reset_mode="damped_base", reset_eta=0.50, reset_learnable=False,
    )
    h_e3c, _ = build_pilot_ner_head(
        "hard_carry", 768, 42, branch_hidden_dim=192, fused_dim=384, use_jit=False,
        reset_mode="damped_adapted", reset_eta=0.75, reset_learnable=True,
    )

    p0 = count_trainable_params(h_e0)
    assert p0 == 1_357_867
    assert count_trainable_params(h_e3a) == p0
    assert count_trainable_params(h_e3b) == p0
    assert count_trainable_params(h_e3c) == p0 + 768  # 4 unidirectional ALIF layers * 192

    # Verify E3c sigmoid initialization is exact 0.75
    eta_vals = h_e3c.core.fast_branch.fwd_alif.get_effective_reset_eta(torch.device("cpu"))
    assert torch.allclose(eta_vals, torch.full_like(eta_vals, 0.75), atol=1e-5)


@pytest.mark.parametrize("arm", ["hard_carry", "soft_carry"])
@pytest.mark.parametrize("reset_mode", ["damped_adapted", "damped_base"])
def test_e3c_learnable_eta_receives_finite_nonzero_gradients(arm: str, reset_mode: str):
    """Verify learnable reset_eta in E3c receives finite, non-zero gradients on both Hard & Soft ALIF."""
    torch.manual_seed(11)
    head, _ = build_pilot_ner_head(
        arm, input_dim=64, num_labels=10, branch_hidden_dim=16, fused_dim=32,
        use_jit=True, reset_mode=reset_mode, reset_eta=0.75, reset_learnable=True,
    )
    x = torch.randn(2, 16, 64) * 1.5
    mask = torch.ones(2, 16)
    labels = torch.zeros(2, 16, 10)
    labels[:, 2:5, 1] = 1.0
    out = head(x, attention_mask=mask, labels=labels, loss_mask=mask)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    eta_params = [(n, p) for n, p in head.named_parameters() if "raw_reset_eta" in n]
    assert len(eta_params) == 4
    for name, p in eta_params:
        assert p.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"


def test_damped_reset_reduces_post_spike_membrane_undershoot():
    """Verify lowering reset_eta reduces negative post-spike membrane undershoot under bursty input."""
    torch.manual_seed(99)
    h_full, _ = build_pilot_ner_head(
        "hard_carry", input_dim=32, num_labels=6, branch_hidden_dim=16, fused_dim=32,
        use_jit=True, reset_mode="damped_adapted", reset_eta=1.0, reset_learnable=False,
    )
    h_damp = copy.deepcopy(h_full)
    for m in h_damp.modules():
        if isinstance(m, UnidirectionalALIFLayer):
            m.reset_eta_init = 0.25

    x = torch.randn(4, 24, 32) * 1.2
    mask = torch.ones(4, 24)
    o_full = h_full(x, attention_mask=mask)
    o_damp = h_damp(x, attention_mask=mask)

    u_full = o_full["slow_diagnostics"]["post_spike_u_mean"]
    u_damp = o_damp["slow_diagnostics"]["post_spike_u_mean"]
    assert u_full is not None and u_damp is not None
    assert u_damp > u_full  # Less negative post-spike undershoot when eta=0.25 vs 1.0


def test_pretraining_diagnostics_and_delta_spike_interaction(tmp_path: Path):
    """Test word-level fragmentation audit, pre-training diagnostic script, and Delta_spike CI."""
    tok = SimpleArabicTokenizer(vocab_size=2048)
    clean_ex, _ = create_synthetic_wojood_examples(12, ner_mode="nested")
    noisy_ex = perturb_wojood_examples(clean_ex, noise_prob=0.20, seed=301)
    frag = measure_word_level_fragmentation(clean_ex, noisy_ex, tok, max_length=64)
    assert frag["total_words"] > 0 and frag["clean_subwords_per_word"] >= 1.0

    rep = run_pretraining_diagnostics(
        argparse.Namespace(
            arm="hard_carry", checkpoint=None, data_dir="dummy", model_name_or_path="dummy",
            max_length=64, eval_batch_size=4, fp16=False, noise_prob=0.20,
            noise_seeds=[301], output_json=str(tmp_path / "diag.json"), tiny_dummy_model=True,
        )
    )
    assert rep["test_opened"] is False
    assert (tmp_path / "diag.json").is_file()
    nd = rep["clean"]["neuronal_diagnostics"]
    assert nd["total_content_tokens_measured"] > 0 and nd["total_excluded_pad_or_special_tokens"] > 0
    assert "fast" in nd and "post_spike_u_mean" in nd["slow"]
    assert "activity_weighted_post_u_mean" in nd["slow"]
    # For hard_carry (binary s in {0, 1}), activity_weighted_post_u_mean == post_spike_u_mean
    if nd["slow"]["post_spike_u_mean"] is not None:
        assert abs(nd["slow"]["post_spike_u_mean"] - nd["slow"]["activity_weighted_post_u_mean"]) < 1e-4

    # Delta_spike interaction test: Hard gains +50 pts, Soft gains 0 pts -> Delta_spike = +50 pts > 0
    n = 30
    hm = {"tp": [2] * n, "fp": [0] * n, "fn": [0] * n}
    ho = {"tp": [1] * n, "fp": [1] * n, "fn": [1] * n}
    sm = {"tp": [1] * n, "fp": [1] * n, "fn": [1] * n}
    so = {"tp": [1] * n, "fp": [1] * n, "fn": [1] * n}
    inter = compute_delta_spike_interaction(hm, ho, sm, so, n_bootstrap=300)
    assert abs(inter["delta_spike_pts"] - 50.0) < 1e-4
    assert inter["spike_specific_positive_ci95"] is True

    # Identical gains -> exact 0.0 Delta_spike
    inter0 = compute_delta_spike_interaction(hm, ho, hm, ho, n_bootstrap=200)
    assert inter0["delta_spike_pts"] == 0.0 and inter0["delta_spike_ci95_pts"] == [0.0, 0.0]


def test_e3_runner_isolation_historical_guard_and_safe_hf_verification(tmp_path: Path):
    """Test E3 runner output isolation, test_opened=False, historical guard, and Requirement 11 local ckpt preservation."""
    assert resolve_exp_tag("subtractive_adapted", 1.0, False) == "E0_orig_eta1p00"
    assert resolve_exp_tag("damped_adapted", 0.75, False) == "E3a_adapted_eta0p75"
    assert resolve_exp_tag("damped_base", 0.50, False) == "E3b_base_eta0p50"
    assert resolve_exp_tag("damped_adapted", 0.75, True) == "E3c_adapted_init0p75"

    def _args(out_dir: Path, dry_run: bool = False, hf_repo: str | None = None):
        return argparse.Namespace(
            arm="hard_carry", reset_mode="damped_base", reset_eta=0.50, reset_learnable=False,
            data_dir="dummy", model_name_or_path="dummy", attn_implementation="sdpa",
            freeze_embeddings=True, gradient_checkpointing=False, fp16=False, max_length=48,
            epochs=1, batch_size=4, eval_batch_size=4, grad_accum=1, lr=2e-5, head_lr=2e-4,
            weight_decay=0.01, warmup_ratio=0.1, dropout=0.1, pos_weight=2.0, focal_gamma=1.0,
            pred_threshold=0.5, branch_hidden_dim=16, fused_dim=32, seed=42, noise_prob=0.20,
            noise_seeds=[301], output_dir=str(out_dir), hf_backup_repo=hf_repo,
            hf_stage_prefix="alif_v2_e3_reset", dry_run=dry_run, tiny_dummy_model=True,
        )

    # Historical Wojood protection
    with pytest.raises(ValueError, match="protected historical directory"):
        run_e3_reset_experiment(_args(tmp_path / "confirmatory_wojood_v2", dry_run=True))

    # Requirement 11a: Remote verification FAILS -> local .pt MUST be preserved!
    api_fail = MagicMock()
    api_fail.file_exists.return_value = False
    res_fail = run_e3_reset_experiment(
        _args(tmp_path / "e3_fail", dry_run=False, hf_repo="owner/repo-public"), hf_api_override=api_fail
    )
    assert res_fail["test_opened"] is False
    assert res_fail["checkpoint_backup"]["hf_verified_remote"] is False
    assert res_fail["checkpoint_backup"]["local_checkpoint_retained"] is True
    assert Path(res_fail["checkpoint_backup"]["local_checkpoint_path"]).is_file()

    # Requirement 11b: Remote verification SUCCEEDS -> local .pt safely removed!
    api_ok = MagicMock()
    api_ok.file_exists.return_value = True
    res_ok = run_e3_reset_experiment(
        _args(tmp_path / "e3_ok", dry_run=False, hf_repo="owner/repo-public"), hf_api_override=api_ok
    )
    assert res_ok["checkpoint_backup"]["hf_verified_remote"] is True
    assert res_ok["checkpoint_backup"]["local_checkpoint_retained"] is False
    assert not (tmp_path / "e3_ok" / "E3b_base_eta0p50" / "hard_carry_seed42" / "best_trainable_fp16.pt").exists()


def test_validation_only_loader_never_reads_train_or_test_csv(tmp_path: Path, monkeypatch):
    """Requirement 3: Prove load_wojood_single_split('validation') NEVER opens train.csv or test.csv."""
    import builtins
    from src.data.wojood_loader import load_wojood_single_split

    (tmp_path / "val.csv").write_text(
        "sentence_id,token,tags\n1,أعلنت,O\n1,جامعة,B-ORG\n1,بيرزيت,I-ORG B-GPE\n",
        encoding="utf-8",
    )
    (tmp_path / "train.csv").write_text("CORRUPT_DO_NOT_READ\n", encoding="utf-8")
    (tmp_path / "test.csv").write_text("CORRUPT_DO_NOT_READ\n", encoding="utf-8")

    real_open = builtins.open
    opened_files = []

    def _guarded_open(file, *args, **kwargs):
        s = str(file).replace("\\", "/")
        opened_files.append(s)
        if s.endswith("/train.csv") or s.endswith("/test.csv"):
            raise AssertionError(f"FORBIDDEN split file accessed during validation-only load: {s}")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _guarded_open)
    exs, schema, val_path = load_wojood_single_split("validation", data_dir=str(tmp_path), ner_mode="nested")
    assert len(exs) == 1
    assert val_path.name == "val.csv"
    assert not any(f.endswith("/train.csv") or f.endswith("/test.csv") for f in opened_files)


def test_checkpoint_integrity_rejects_tiny_dummy_and_unpinned_hf_revision(tmp_path: Path):
    """Requirements 1 & 2: Reject tiny (128/16/32) checkpoints and refuse unpinned hf:// URIs."""
    from src.eval.diagnose_wojood_alif_noise import validate_wojood_checkpoint_integrity
    from src.models.heads.control_heads import MmBertStage2Model
    from src.models.mmbert_baseline import TinyModernBertBackbone

    # Build a tiny dummy checkpoint (128 / 16 / 32) like the corrupted Dec-24 HF main files
    bb_tiny = TinyModernBertBackbone(vocab_size=512, hidden_size=128, num_hidden_layers=2)
    hd_tiny, _ = build_pilot_ner_head("hard_carry", 128, 42, branch_hidden_dim=16, fused_dim=32, use_jit=False)
    m_tiny = MmBertStage2Model(backbone=bb_tiny, head=hd_tiny, task_type="ner")
    tiny_payload = {"model_state_dict": m_tiny.state_dict()}

    # Full-size integrity check MUST reject tiny (128/16/32) checkpoint explicitly
    with pytest.raises(ValueError, match="Checkpoint integrity validation FAILED"):
        validate_wojood_checkpoint_integrity(
            tiny_payload, m_tiny,
            expected_backbone_dim=768, expected_alif_dim=192, expected_fused_dim=384, expected_num_labels=42,
            enforce_full_size=True,
        )

    # Unpinned hf:// URI without --checkpoint_revision MUST be refused (no silent fallback to main)
    with pytest.raises(ValueError, match="Refusing unpinned HF checkpoint download"):
        run_pretraining_diagnostics(
            argparse.Namespace(
                arm="hard_carry",
                checkpoint="hf://mustaphaelkady/mmbert-alif-checkpoints-public/confirmatory_wojood_v2/hard_carry_seed42/best_trainable_fp16.pt",
                checkpoint_revision=None,
                historical_summary_json=None,
                data_dir="dummy", model_name_or_path="dummy",
                max_length=64, eval_batch_size=4, fp16=False, noise_prob=0.20,
                noise_seeds=[301], output_json=None, tiny_dummy_model=True,
            )
        )


def test_global_hf_upload_guard_blocks_pytest_and_dryrun(monkeypatch):
    """Requirement 4: Real HF uploads MUST be blocked under pytest/dry_run/tiny_dummy even when HF_TOKEN is set."""
    from src.utils.hf_checkpoint import upload_compact_checkpoint_to_hf

    monkeypatch.setenv("HF_TOKEN", "hf_fake_token_for_guard_test")
    monkeypatch.setenv("ALLOW_PROD_HF_UPLOAD", "1")
    # Inside pytest, PYTEST_CURRENT_TEST is set -> real upload (api_override=None) MUST be blocked!
    ok_pytest = upload_compact_checkpoint_to_hf(
        None,
        repo_id="mustaphaelkady/mmbert-alif-checkpoints-public",
        stage_prefix="confirmatory_wojood_v2",
        run_subdir="hard_carry_seed42",
        epoch=1, global_step=1, best_metric=0.5, metrics={}, is_best=True,
    )
    assert ok_pytest is False

    # Even if PYTEST_CURRENT_TEST were cleared, dry_run / tiny_dummy / missing opt-in MUST block!
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    ok_dry = upload_compact_checkpoint_to_hf(
        None,
        repo_id="mustaphaelkady/mmbert-alif-checkpoints-public",
        stage_prefix="confirmatory_wojood_v2",
        run_subdir="hard_carry_seed42",
        epoch=1, global_step=1, best_metric=0.5, metrics={}, is_best=True,
        is_dry_run=True,
    )
    assert ok_dry is False

    monkeypatch.setenv("ALLOW_PROD_HF_UPLOAD", "0")
    ok_no_optin = upload_compact_checkpoint_to_hf(
        None,
        repo_id="mustaphaelkady/mmbert-alif-checkpoints-public",
        stage_prefix="confirmatory_wojood_v2",
        run_subdir="hard_carry_seed42",
        epoch=1, global_step=1, best_metric=0.5, metrics={}, is_best=True,
    )
    assert ok_no_optin is False
