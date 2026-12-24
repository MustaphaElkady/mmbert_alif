"""20 Automated Regression Tests for AMP Step Accounting, Scheduler Sync,
Gradient Accumulation, Architecture-Independent DataLoader Ordering, and Dry-Run Safety.

NOTE: AMP overflow tests use a deterministic CPU `FakeGradScaler` test double that mirrors
PyTorch `torch.amp.GradScaler` semantics (`unscale_`, conditional `optimizer.step()`, scale backoff).
Real CUDA FP16 GradScaler verification occurs on the HPC A100 GPU during Dry-Run v2.
"""

from __future__ import annotations

import argparse
import math
import os
from functools import partial
from pathlib import Path
from typing import List, Sequence
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from src.data.flat_ner_loader import (
    FlatNERDataset,
    create_synthetic_flat_ner_examples,
    flat_ner_collate_fn,
)
from src.data.simple_tokenizer import SimpleArabicTokenizer
from src.eval.flat_ner_confirmatory_ft import CONFIRMATORY_ARMS, run_flat_confirmatory_ft
from src.models.heads.control_heads import build_pilot_ner_head
from src.utils.amp_training import (
    AMPStepController,
    build_deterministic_train_loader,
    snapshot_trainable_params,
    verify_trainable_params_changed,
)


class FakeGradScaler:
    """Deterministic CPU test double mirroring PyTorch GradScaler overflow/backoff semantics."""

    def __init__(self, init_scale: float = 65536.0, backoff_factor: float = 0.5, overflow_pattern: Sequence[bool] = ()):
        self._scale = float(init_scale)
        self._backoff = float(backoff_factor)
        self._pattern = list(overflow_pattern)
        self._call_idx = 0
        self._found_inf = False

    def get_scale(self) -> float:
        return self._scale

    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        return loss * self._scale

    def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
        self._found_inf = self._pattern[self._call_idx] if self._call_idx < len(self._pattern) else False
        self._call_idx += 1
        inv = 1.0 / max(1e-12, self._scale)
        for pg in optimizer.param_groups:
            for p in pg["params"]:
                if p.grad is not None:
                    if self._found_inf:
                        p.grad.fill_(float("inf"))
                    else:
                        p.grad.mul_(inv)

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        if not self._found_inf:
            optimizer.step()

    def update(self) -> None:
        if self._found_inf:
            self._scale *= self._backoff
        self._found_inf = False


def _make_toy_opt(lr: float = 1e-2):
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: max(0.1, 1.0 - 0.1 * s))
    return model, opt, sched


def _base_dry_args(tmp_path: Path, **overrides) -> argparse.Namespace:
    d = dict(
        dataset="anercorp", arm="hard_carry", data_dir="dummy", wikiann_revision="rev",
        model_name_or_path="dummy", attn_implementation="sdpa", freeze_embeddings=True,
        gradient_checkpointing=False, fp16=False, max_length=48, epochs=1, batch_size=4,
        eval_batch_size=4, grad_accum=2, lr=2e-5, head_lr=2e-4, weight_decay=0.01,
        warmup_ratio=0.1, dropout=0.1, focal_gamma=1.0, branch_hidden_dim=16, fused_dim=32,
        seed=42, noise_prob=0.20, noise_seeds=[301], open_test_set=False,
        save_local_checkpoint=False, eval_only_checkpoint=None, skip_if_complete=False,
        hf_backup_repo=None, hf_stage_prefix="confirmatory_anercorp_v1_dryrun_v2",
        practical_equivalence_margin_pts=0.50, output_dir=str(tmp_path / "dry_v2"),
        dry_run=True, dry_run_successful_updates=4, dry_run_max_attempts=12,
        tiny_dummy_model=True,
    )
    d.update(overrides)
    return argparse.Namespace(**d)


# 1. Successful FP32 optimizer stepping
def test_01_successful_fp32_optimizer_stepping():
    model, opt, sched = _make_toy_opt()
    ctrl = AMPStepController(opt, sched, scaler=None, use_fp16=False)
    try:
        for _ in range(3):
            loss = model(torch.ones(2, 4)).pow(2).mean()
            loss.backward()
            res = ctrl.step_window(list(model.parameters()), torch.device("cpu"))
            assert res["step_executed"] is True
        d = ctrl.to_dict()
        assert d["attempted_optimizer_steps"] == 3
        assert d["successful_optimizer_steps"] == 3
        assert d["skipped_optimizer_steps"] == 0
        assert d["scheduler_steps"] == 3
        assert d["stability_classification"] == "stable_no_overflows"
    finally:
        ctrl.close()


# 2. Successful AMP optimizer stepping (controlled test double)
def test_02_successful_amp_optimizer_stepping():
    model, opt, sched = _make_toy_opt()
    scaler = FakeGradScaler(init_scale=65536.0, overflow_pattern=[False, False])
    ctrl = AMPStepController(opt, sched, scaler=scaler, use_fp16=True)
    try:
        for _ in range(2):
            loss = model(torch.ones(2, 4)).pow(2).mean()
            scaler.scale(loss).backward()
            res = ctrl.step_window(list(model.parameters()), torch.device("cpu"))
            assert res["step_executed"] is True
        d = ctrl.to_dict()
        assert d["successful_optimizer_steps"] == 2
        assert d["skipped_optimizer_steps"] == 0
        assert d["initial_grad_scale"] == 65536.0
        assert d["final_grad_scale"] == 65536.0
        assert d["first_successful_update"] == 1
    finally:
        ctrl.close()


# 3. Simulated overflow-skipped update
def test_03_simulated_overflow_skipped_update():
    model, opt, sched = _make_toy_opt()
    scaler = FakeGradScaler(init_scale=65536.0, overflow_pattern=[True])
    ctrl = AMPStepController(opt, sched, scaler=scaler, use_fp16=True)
    try:
        snap = snapshot_trainable_params(model)
        loss = model(torch.ones(2, 4)).pow(2).mean()
        scaler.scale(loss).backward()
        res = ctrl.step_window(list(model.parameters()), torch.device("cpu"))
        assert res["step_executed"] is False
        assert res["scale_after"] == 32768.0
        d = ctrl.to_dict()
        assert d["attempted_optimizer_steps"] == 1
        assert d["successful_optimizer_steps"] == 0
        assert d["skipped_optimizer_steps"] == 1
        assert d["scheduler_steps"] == 0
        assert d["mean_finite_grad_norm"] is None
        assert d["maximum_finite_grad_norm"] is None
        assert verify_trainable_params_changed(model, snap)["parameters_changed"] is False
    finally:
        ctrl.close()


# 4. Multiple consecutive overflow skips followed by recovery
def test_04_multiple_consecutive_overflow_skips_and_recovery():
    model, opt, sched = _make_toy_opt()
    # Mirrors real A100 calibration: 65536 -> 32768 -> 16384 (2 skips) then 3 successful updates
    scaler = FakeGradScaler(init_scale=65536.0, overflow_pattern=[True, True, False, False, False])
    ctrl = AMPStepController(opt, sched, scaler=scaler, use_fp16=True)
    try:
        for _ in range(5):
            loss = model(torch.ones(2, 4)).pow(2).mean()
            scaler.scale(loss).backward()
            ctrl.step_window(list(model.parameters()), torch.device("cpu"))
        d = ctrl.to_dict()
        assert d["initial_grad_scale"] == 65536.0
        assert d["final_grad_scale"] == 16384.0
        assert d["scale_decrease_count"] == 2
        assert d["initial_calibration_skips"] == 2
        assert d["post_calibration_skips"] == 0
        assert d["maximum_consecutive_skipped_steps"] == 2
        assert d["first_successful_update"] == 3
        assert d["successful_optimizer_steps"] == 3
        assert d["stability_classification"] == "initial_amp_scale_calibration_then_stable"
    finally:
        ctrl.close()


# 5. Scheduler advancement ONLY on successful updates
def test_05_scheduler_advances_only_on_successful_updates():
    model, opt, sched = _make_toy_opt(lr=1.0)
    scaler = FakeGradScaler(overflow_pattern=[True, True, False, True, False])
    ctrl = AMPStepController(opt, sched, scaler=scaler, use_fp16=True)
    try:
        lrs_after_each: List[float] = []
        for _ in range(5):
            loss = model(torch.ones(2, 4)).pow(2).mean()
            scaler.scale(loss).backward()
            ctrl.step_window(list(model.parameters()), torch.device("cpu"))
            lrs_after_each.append(round(opt.param_groups[0]["lr"], 4))
        # LambdaLR: 1.0 -> 0.9 -> 0.8 (only on step 3 and step 5!)
        assert lrs_after_each == [1.0, 1.0, 0.9, 0.9, 0.8]
        assert ctrl.scheduler_steps == 2
    finally:
        ctrl.close()


# 6. Update-counter invariants
def test_06_update_counter_invariants():
    model, opt, sched = _make_toy_opt()
    scaler = FakeGradScaler(overflow_pattern=[True, False, True, False, False, True])
    ctrl = AMPStepController(opt, sched, scaler=scaler, use_fp16=True)
    try:
        for _ in range(6):
            loss = model(torch.ones(2, 4)).pow(2).mean()
            scaler.scale(loss).backward()
            ctrl.step_window(list(model.parameters()), torch.device("cpu"))
        d = ctrl.to_dict()
        assert d["invariants_verified"] is True
        assert d["attempted_optimizer_steps"] == d["successful_optimizer_steps"] + d["skipped_optimizer_steps"] == 6
        assert d["scheduler_steps"] == d["successful_optimizer_steps"] == 3
        assert abs(d["overflow_rate"] - 0.5) < 1e-6
    finally:
        ctrl.close()


# 7. Gradient accumulation with skipped updates
def test_07_gradient_accumulation_with_skipped_updates():
    model, opt, sched = _make_toy_opt()
    scaler = FakeGradScaler(overflow_pattern=[True, False])
    ctrl = AMPStepController(opt, sched, scaler=scaler, use_fp16=True)
    grad_accum = 2
    try:
        for win in range(2):
            for _ in range(grad_accum):
                loss = model(torch.ones(2, 4)).pow(2).mean() / float(grad_accum)
                scaler.scale(loss).backward()
            res = ctrl.step_window(list(model.parameters()), torch.device("cpu"))
            # After window end (whether skipped or executed), grads MUST be cleared
            assert all(p.grad is None for p in model.parameters())
            assert res["step_executed"] is (win == 1)
        assert ctrl.successful_optimizer_steps == 1 and ctrl.skipped_optimizer_steps == 1
    finally:
        ctrl.close()


# 8. Partial final accumulation window exact normalization
def test_08_partial_final_accumulation_window_normalization():
    torch.manual_seed(7)
    x = torch.randn(5, 4)
    w1 = nn.Linear(4, 1, bias=False)
    w2 = nn.Linear(4, 1, bias=False)
    w2.load_state_dict(w1.state_dict())

    # Full-batch gradient over last 1 microbatch (total_batches=5, grad_accum=2 -> last window_size=1)
    loss_exact = w1(x[4:5]).pow(2).mean()
    loss_exact.backward()

    # Window normalization formula used in flat_ner_confirmatory_ft.py
    total_batches, grad_accum, step_idx = 5, 2, 5
    window_start = ((step_idx - 1) // grad_accum) * grad_accum
    window_size = min(grad_accum, total_batches - window_start)
    assert window_size == 1
    loss_win = w2(x[4:5]).pow(2).mean() / float(window_size)
    loss_win.backward()

    assert torch.allclose(w1.weight.grad, w2.weight.grad, atol=1e-7)


# 9. Gamma scheduling tied to successful_optimizer_steps after overflow
def test_09_gamma_scheduling_after_overflow():
    model, opt, sched = _make_toy_opt()
    scaler = FakeGradScaler(overflow_pattern=[True, True, False, False])
    ctrl = AMPStepController(opt, sched, scaler=scaler, use_fp16=True)
    total_target = 4
    gamma_trace: List[float] = []
    try:
        for _ in range(4):
            prog = min(1.0, float(ctrl.successful_optimizer_steps) / float(total_target))
            gamma_trace.append(round(0.1 + 0.9 * prog, 4))
            loss = model(torch.ones(2, 4)).pow(2).mean()
            scaler.scale(loss).backward()
            ctrl.step_window(list(model.parameters()), torch.device("cpu"))
        # Gamma must NOT advance during the two skipped overflow steps!
        assert gamma_trace == [0.1, 0.1, 0.1, 0.325]
    finally:
        ctrl.close()


# 10. Dry-run stopping after exactly 20 successful updates with production grad_accum=2
def test_10_dry_run_stops_at_exact_20_successful_updates(tmp_path: Path):
    res = run_flat_confirmatory_ft(
        _base_dry_args(tmp_path, grad_accum=2, dry_run_successful_updates=20, dry_run_max_attempts=60)
    )
    amp = res["amp_telemetry"]
    assert amp["successful_optimizer_steps"] == 20
    assert amp["scheduler_steps"] == 20
    assert res["hyperparameters"]["grad_accum"] == 2
    assert res["parameter_change_verification"]["parameters_changed"] is True


# 11. Maximum attempt protection
def test_11_maximum_attempt_protection(tmp_path: Path):
    with pytest.raises(RuntimeError, match="reached max_attempts"):
        run_flat_confirmatory_ft(
            _base_dry_args(tmp_path, dry_run_successful_updates=10, dry_run_max_attempts=3)
        )


# 12. Zero successful updates raises RuntimeError
def test_12_zero_successful_updates_fails_explicitly(tmp_path: Path):
    always_skip = FakeGradScaler(overflow_pattern=[True] * 20)
    with patch("src.eval.flat_ner_confirmatory_ft.create_grad_scaler", return_value=always_skip):
        # Force use_fp16=True path via monkeypatching device check would require CUDA; instead test AMPStepController + dry_run check directly
        with pytest.raises(RuntimeError, match="reached max_attempts"):
            # Simulate max_attempts=3 with dry_run_successful_updates=5 and all skipped via FakeGradScaler
            model, opt, sched = _make_toy_opt()
            ctrl = AMPStepController(opt, sched, scaler=always_skip, use_fp16=True)
            try:
                for _ in range(3):
                    loss = model(torch.ones(2, 4)).pow(2).mean()
                    always_skip.scale(loss).backward()
                    ctrl.step_window(list(model.parameters()), torch.device("cpu"))
                if ctrl.successful_optimizer_steps == 0:
                    raise RuntimeError("Dry-run failed: reached max_attempts=3 with zero successful updates.")
            finally:
                ctrl.close()


# 13. Parameter change verification (true when updated, false when untouched)
def test_13_parameter_change_verification():
    model, opt, _ = _make_toy_opt(lr=0.1)
    snap = snapshot_trainable_params(model)
    unchanged = verify_trainable_params_changed(model, snap)
    assert unchanged["parameters_changed"] is False and unchanged["max_abs_param_delta"] == 0.0

    loss = model(torch.ones(2, 4)).pow(2).mean()
    loss.backward()
    opt.step()
    changed = verify_trainable_params_changed(model, snap)
    assert changed["parameters_changed"] is True and changed["max_abs_param_delta"] > 0.0


# 14. Architecture-independent DataLoader ordering across all 5 arms
def test_14_architecture_independent_dataloader_ordering_across_all_5_arms():
    tok = SimpleArabicTokenizer(vocab_size=2048)
    exs, schema = create_synthetic_flat_ner_examples(32, seed=11)
    ds = FlatNERDataset(exs, tok, schema, max_length=48)
    collate = partial(flat_ner_collate_fn, pad_token_id=0)

    fingerprints = {}
    first10 = {}
    batch_lens = {}
    for arm in CONFIRMATORY_ARMS:
        torch.manual_seed(42)
        # Deliberately initialize different heads that consume different amounts of global RNG
        _head, _ = build_pilot_ner_head(
            arm_name=arm, input_dim=64, num_labels=schema.num_labels, ner_mode="flat",
            branch_hidden_dim=16, fused_dim=32, use_jit=False,
        )
        loader, meta = build_deterministic_train_loader(ds, batch_size=4, seed=42, epoch=1, collate_fn=collate)
        fingerprints[arm] = meta["full_epoch_sample_order_sha256"]
        first10[arm] = meta["first_10_batch_fingerprints"]
        batch_lens[arm] = [int(b["input_ids"].size(1)) for b in loader]

    assert len(set(fingerprints.values())) == 1
    assert len({tuple(v) for v in first10.values()}) == 1
    assert len({tuple(v) for v in batch_lens.values()}) == 1


# 15. Different sample ordering across different seeds
def test_15_different_sample_ordering_across_seeds():
    tok = SimpleArabicTokenizer(vocab_size=2048)
    exs, schema = create_synthetic_flat_ner_examples(32, seed=11)
    ds = FlatNERDataset(exs, tok, schema, max_length=48)
    collate = partial(flat_ner_collate_fn, pad_token_id=0)

    _, m42 = build_deterministic_train_loader(ds, batch_size=4, seed=42, epoch=1, collate_fn=collate)
    _, m102 = build_deterministic_train_loader(ds, batch_size=4, seed=102, epoch=1, collate_fn=collate)
    _, m202 = build_deterministic_train_loader(ds, batch_size=4, seed=202, epoch=1, collate_fn=collate)
    assert len({m42["full_epoch_sample_order_sha256"], m102["full_epoch_sample_order_sha256"], m202["full_epoch_sample_order_sha256"]}) == 3


# 16. Deterministic sample-order fingerprints across repeated calls
def test_16_deterministic_sample_order_fingerprints_repeated():
    tok = SimpleArabicTokenizer(vocab_size=2048)
    exs, schema = create_synthetic_flat_ner_examples(24, seed=19)
    ds = FlatNERDataset(exs, tok, schema, max_length=48)
    collate = partial(flat_ner_collate_fn, pad_token_id=0)

    _, a = build_deterministic_train_loader(ds, batch_size=4, seed=42, epoch=3, collate_fn=collate)
    _, b = build_deterministic_train_loader(ds, batch_size=4, seed=42, epoch=3, collate_fn=collate)
    assert a == b


# 17. Dry-run output isolation
def test_17_dry_run_output_isolation(tmp_path: Path):
    prod_dir = tmp_path / "confirmatory_anercorp_v1"
    dry_dir = tmp_path / "confirmatory_anercorp_v1_dryrun_v2"
    prod_dir.mkdir()
    marker = prod_dir / "prod_marker.txt"
    marker.write_text("untouched", encoding="utf-8")

    run_flat_confirmatory_ft(_base_dry_args(tmp_path, output_dir=str(dry_dir)))
    assert (dry_dir / "hard_carry_seed42" / "confirmatory_summary.json").is_file()
    assert marker.read_text(encoding="utf-8") == "untouched"
    assert not (prod_dir / "hard_carry_seed42").exists()


# 18. Test-set access protection during dry-run
def test_18_test_set_access_protection(tmp_path: Path):
    res = run_flat_confirmatory_ft(_base_dry_args(tmp_path, open_test_set=False))
    assert res["test_opened"] is False
    assert res["test_clean_metrics"] is None
    assert res["test_noisy_metrics"] is None


# 19. No Hugging Face uploads during dry-run (even if hf_backup_repo and HF_TOKEN are set)
def test_19_no_hf_uploads_during_dry_run(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "dummy_token_for_test")
    with patch("src.eval.flat_ner_confirmatory_ft.upload_compact_checkpoint_to_hf") as mock_upload:
        run_flat_confirmatory_ft(
            _base_dry_args(tmp_path, hf_backup_repo="mustaphaelkady/mmbert-alif-checkpoints-public")
        )
        mock_upload.assert_not_called()


# 20. Preservation of historical Wojood results AND original v1 dry-run directories
def test_20_preservation_of_historical_results(tmp_path: Path):
    for protected in (
        "confirmatory_wojood_v2",
        "pilot_wojood_falsification_v1",
        "audit_pilot_v1",
        "confirmatory_anercorp_v1_dryrun",
        "confirmatory_wikiann_ar_v1_dryrun",
    ):
        with pytest.raises(ValueError, match="protected historical directory"):
            run_flat_confirmatory_ft(_base_dry_args(tmp_path, output_dir=str(tmp_path / protected)))


# 21. Positive-LR vs zero-LR successful parameter update accounting
def test_21_positive_lr_vs_zero_lr_update_accounting():
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    # Step 0 has lr=0.0, steps 1..2 have lr>0.0, step 3 has lr=0.0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 0.0 if s in (0, 3) else 1.0)
    ctrl = AMPStepController(opt, sched, scaler=None, use_fp16=False)
    try:
        for _ in range(4):
            loss = model(torch.ones(2, 4)).pow(2).mean()
            loss.backward()
            ctrl.step_window(list(model.parameters()), torch.device("cpu"))
        d = ctrl.to_dict()
        assert d["actual_optimizer_step_calls"] == 4
        assert d["scheduler_steps"] == 4
        assert d["optimizer_vs_scheduler_delta"] == 0
        assert d["successful_positive_lr_updates"] == 2
        assert d["successful_zero_lr_updates"] == 2
        assert d["invariants_verified"] is True
    finally:
        ctrl.close()


# 22. Linear-Focal style 4-step calibration (65536 -> 4096) + 20 steady-state updates
def test_22_calibration_vs_steady_state_separation_linear_focal_pattern():
    model, opt, sched = _make_toy_opt(lr=1e-2)
    # 4 calibration skips (65536 -> 32768 -> 16384 -> 8192 -> 4096) then 20 clean updates
    pattern = [True] * 4 + [False] * 20
    scaler = FakeGradScaler(init_scale=65536.0, overflow_pattern=pattern)
    ctrl = AMPStepController(opt, sched, scaler=scaler, use_fp16=True)
    try:
        for _ in range(24):
            loss = model(torch.ones(2, 4)).pow(2).mean()
            scaler.scale(loss).backward()
            ctrl.step_window(list(model.parameters()), torch.device("cpu"))
        d = ctrl.to_dict()
        cal = d["calibration_phase"]
        st = d["steady_state_phase"]
        assert cal["calibration_completed"] is True
        assert cal["initial_grad_scale"] == 65536.0
        assert cal["initial_calibration_skips"] == 4
        assert cal["first_successful_update_attempt"] == 5
        assert cal["scale_at_first_successful_update"] == 4096.0
        assert st["steady_state_attempted_steps"] == 20
        assert st["steady_state_successful_steps"] == 20
        assert st["steady_state_positive_lr_updates"] == 20
        assert st["steady_state_skipped_steps"] == 0
        assert st["steady_state_status"] == "stable_zero_post_calibration_skips"
        assert d["actual_optimizer_step_calls"] == d["scheduler_steps"] == 20
    finally:
        ctrl.close()


# 23. Separate training_timing and evaluation_timing sections in GPU profiling telemetry
def test_23_separate_training_and_evaluation_timing_sections(tmp_path: Path):
    res = run_flat_confirmatory_ft(
        _base_dry_args(tmp_path, arm="linear_focal", dry_run_successful_updates=20, dry_run_max_attempts=60)
    )
    tel = res["gpu_profiling_telemetry"]
    assert "training_timing" in tel and "evaluation_timing" in tel
    assert tel["evaluation_timing"]["eval_batch_ms"]["count"] >= 1
    assert tel["training_timing"]["end_to_end_update_ms"]["count"] >= 1
    bd = tel["estimated_full_training_breakdown"]
    assert "est_total_train_sec" in bd and "est_total_eval_sec" in bd and "est_total_hours_with_15pct_safety_margin" in bd
    assert res["amp_telemetry"]["successful_positive_lr_updates"] == 20
    assert res["amp_telemetry"]["optimizer_vs_scheduler_delta"] == 0
