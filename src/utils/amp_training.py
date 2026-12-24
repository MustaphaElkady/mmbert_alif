"""Reusable Versioned AMP Update Controller, Telemetry Tracker, Deterministic Sampler & GPU Phase Timer.

Fixes unconditional `scheduler.step()` and `opt_steps` increments when PyTorch `GradScaler`
skips FP16 overflow steps, isolates DataLoader shuffling from model-init RNG consumption,
and provides synchronized CUDA phase timing.
"""

from __future__ import annotations

import hashlib
import math
import random
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _stats_summary(values: Sequence[float], warmup_drop: int = 0) -> Dict[str, Any]:
    vals = list(values)
    if not vals:
        return {"count": 0, "mean": None, "median": None, "p95": None}
    steady = vals[warmup_drop:] if len(vals) > warmup_drop else vals
    arr = np.asarray(steady, dtype=np.float64)
    return {
        "count": int(arr.size),
        "total_recorded": len(vals),
        "warmup_excluded": int(len(vals) - arr.size),
        "mean": round(float(arr.mean()), 3),
        "median": round(float(np.median(arr)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
    }


def _extract_backbone_head_lrs(optimizer: torch.optim.Optimizer) -> Tuple[float, float]:
    lrs = [float(pg["lr"]) for pg in optimizer.param_groups]
    if not lrs:
        return 0.0, 0.0
    if len(lrs) == 1:
        return lrs[0], lrs[0]
    return min(lrs), max(lrs)


class AMPStepController:
    """Ground-truth AMP optimizer-step accounting using an optimizer post-step hook + GradScaler state.

    Guarantees:
    - Never infers step success from `scaler.step()` returning `None`.
    - Advances `scheduler.step()` ONLY when `optimizer.step()` actually executed.
    - Enforces invariants:
        attempted_optimizer_steps == successful_optimizer_steps + skipped_optimizer_steps
        scheduler_steps == successful_optimizer_steps
    - Reports `None` (not `0.0`) for `mean_finite_grad_norm` / `maximum_finite_grad_norm`
      when zero finite gradients were observed.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        scaler: Any,
        use_fp16: bool,
        max_grad_norm: float = 1.0,
    ) -> None:
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scaler = scaler
        self.use_fp16 = bool(use_fp16)
        self.max_grad_norm = float(max_grad_norm)

        self._hook_step_counter = 0
        self._hook_handle = optimizer.register_step_post_hook(self._on_optimizer_step)

        init_scale = float(scaler.get_scale()) if (self.use_fp16 and hasattr(scaler, "get_scale")) else 1.0
        self.initial_grad_scale: float = init_scale
        self.final_grad_scale: float = init_scale
        self.minimum_grad_scale: float = init_scale
        self.maximum_grad_scale: float = init_scale

        self.attempted_optimizer_steps: int = 0
        self.successful_optimizer_steps: int = 0
        self.successful_positive_lr_updates: int = 0
        self.successful_zero_lr_updates: int = 0
        self.skipped_optimizer_steps: int = 0
        self.scheduler_steps: int = 0

        self.scale_decrease_count: int = 0
        self.scale_increase_count: int = 0
        self.first_successful_update: Optional[int] = None
        self.scale_at_first_successful_update: Optional[float] = None
        self.initial_calibration_skips: int = 0
        self.post_calibration_skips: int = 0
        self.consecutive_skipped_steps: int = 0
        self.maximum_consecutive_skipped_steps: int = 0

        self.finite_gradient_count: int = 0
        self.nonfinite_gradient_count: int = 0
        self.nonfinite_loss_count: int = 0
        self._finite_grad_norms: List[float] = []
        self.lr_history: List[Dict[str, Any]] = []

    def _on_optimizer_step(self, _opt: Any, _args: Any, _kwargs: Any) -> None:
        self._hook_step_counter += 1

    def close(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def record_nonfinite_loss(self) -> None:
        self.nonfinite_loss_count += 1

    def step_window(
        self,
        trainable_params: Sequence[nn.Parameter],
        device: torch.device,
    ) -> Dict[str, Any]:
        """Execute unscale -> clip -> scaler.step -> scaler.update -> zero_grad -> conditional scheduler.step."""
        self.attempted_optimizer_steps += 1
        scale_before = float(self.scaler.get_scale()) if (self.use_fp16 and hasattr(self.scaler, "get_scale")) else 1.0
        hook_before = self._hook_step_counter

        _sync_if_cuda(device)
        t_clip0 = time.perf_counter()
        if self.use_fp16:
            self.scaler.unscale_(self.optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(list(trainable_params), self.max_grad_norm).item())
        _sync_if_cuda(device)
        clip_ms = (time.perf_counter() - t_clip0) * 1000.0

        is_finite_grad = math.isfinite(grad_norm)
        if is_finite_grad:
            self.finite_gradient_count += 1
            self._finite_grad_norms.append(grad_norm)
        else:
            self.nonfinite_gradient_count += 1

        pre_step_lrs = [float(pg["lr"]) for pg in self.optimizer.param_groups]
        _sync_if_cuda(device)
        t_opt0 = time.perf_counter()
        if self.use_fp16:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            if is_finite_grad:
                self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        _sync_if_cuda(device)
        opt_ms = (time.perf_counter() - t_opt0) * 1000.0

        scale_after = float(self.scaler.get_scale()) if (self.use_fp16 and hasattr(self.scaler, "get_scale")) else 1.0
        self.final_grad_scale = scale_after
        self.minimum_grad_scale = min(self.minimum_grad_scale, scale_after)
        self.maximum_grad_scale = max(self.maximum_grad_scale, scale_after)
        if scale_after < scale_before:
            self.scale_decrease_count += 1
        elif scale_after > scale_before:
            self.scale_increase_count += 1

        step_executed = self._hook_step_counter > hook_before
        if step_executed:
            self.successful_optimizer_steps += 1
            if any(lr > 0.0 for lr in pre_step_lrs):
                self.successful_positive_lr_updates += 1
            else:
                self.successful_zero_lr_updates += 1
            self.consecutive_skipped_steps = 0
            if self.first_successful_update is None:
                self.first_successful_update = self.attempted_optimizer_steps
                self.scale_at_first_successful_update = scale_before
            if self.scheduler is not None:
                self.scheduler.step()
            self.scheduler_steps += 1
            bb_lr, hd_lr = _extract_backbone_head_lrs(self.optimizer)
            if len(self.lr_history) < 200 or self.successful_optimizer_steps % 50 == 0:
                self.lr_history.append(
                    {
                        "successful_step": self.successful_optimizer_steps,
                        "attempted_step": self.attempted_optimizer_steps,
                        "pre_step_max_lr": max(pre_step_lrs) if pre_step_lrs else 0.0,
                        "backbone_lr": bb_lr,
                        "head_lr": hd_lr,
                    }
                )
        else:
            self.skipped_optimizer_steps += 1
            self.consecutive_skipped_steps += 1
            self.maximum_consecutive_skipped_steps = max(
                self.maximum_consecutive_skipped_steps, self.consecutive_skipped_steps
            )
            if self.first_successful_update is None:
                self.initial_calibration_skips += 1
            else:
                self.post_calibration_skips += 1

        # Strict accounting invariants
        assert self.attempted_optimizer_steps == self.successful_optimizer_steps + self.skipped_optimizer_steps
        assert self.scheduler_steps == self.successful_optimizer_steps

        return {
            "step_executed": step_executed,
            "grad_norm": grad_norm if is_finite_grad else None,
            "is_finite_grad": is_finite_grad,
            "scale_before": scale_before,
            "scale_after": scale_after,
            "clip_ms": clip_ms,
            "optimizer_ms": opt_ms,
        }

    def classify_stability(self) -> str:
        if self.nonfinite_loss_count > 0:
            return "nonfinite_loss_detected"
        if self.successful_optimizer_steps == 0:
            return "no_successful_updates"
        if self.post_calibration_skips > max(3, int(0.15 * self.attempted_optimizer_steps)):
            return "persistent_numerical_instability"
        if self.initial_calibration_skips > 0 and self.post_calibration_skips == 0:
            return "initial_amp_scale_calibration_then_stable"
        if self.skipped_optimizer_steps > 0:
            return "intermittent_amp_overflows_recovered"
        return "stable_no_overflows"

    def to_dict(self) -> Dict[str, Any]:
        bb_lr, hd_lr = _extract_backbone_head_lrs(self.optimizer)
        steady_attempted = max(0, self.attempted_optimizer_steps - self.initial_calibration_skips)
        steady_overflow_rate = round(self.post_calibration_skips / max(1, steady_attempted), 6) if steady_attempted > 0 else 0.0
        if self.first_successful_update is None:
            steady_status = "not_reached"
        elif self.post_calibration_skips == 0:
            steady_status = "stable_zero_post_calibration_skips"
        elif self.post_calibration_skips > max(3, int(0.15 * self.attempted_optimizer_steps)):
            steady_status = "unstable_persistent_post_calibration_overflows"
        else:
            steady_status = "intermittent_post_calibration_overflows_recovered"
        return {
            "attempted_optimizer_steps": self.attempted_optimizer_steps,
            "actual_optimizer_step_calls": self._hook_step_counter,
            "successful_optimizer_steps": self.successful_optimizer_steps,
            "successful_positive_lr_updates": self.successful_positive_lr_updates,
            "successful_zero_lr_updates": self.successful_zero_lr_updates,
            "skipped_optimizer_steps": self.skipped_optimizer_steps,
            "scheduler_steps": self.scheduler_steps,
            "optimizer_vs_scheduler_delta": self._hook_step_counter - self.scheduler_steps,
            "overflow_rate": round(self.skipped_optimizer_steps / max(1, self.attempted_optimizer_steps), 6),
            "initial_grad_scale": self.initial_grad_scale,
            "final_grad_scale": self.final_grad_scale,
            "minimum_grad_scale": self.minimum_grad_scale,
            "maximum_grad_scale": self.maximum_grad_scale,
            "scale_decrease_count": self.scale_decrease_count,
            "scale_increase_count": self.scale_increase_count,
            "first_successful_update": self.first_successful_update,
            "scale_at_first_successful_update": self.scale_at_first_successful_update,
            "initial_calibration_skips": self.initial_calibration_skips,
            "post_calibration_skips": self.post_calibration_skips,
            "calibration_phase": {
                "calibration_completed": self.first_successful_update is not None,
                "initial_grad_scale": self.initial_grad_scale,
                "first_successful_update_attempt": self.first_successful_update,
                "initial_calibration_skips": self.initial_calibration_skips,
                "scale_at_first_successful_update": self.scale_at_first_successful_update,
            },
            "steady_state_phase": {
                "steady_state_attempted_steps": steady_attempted,
                "steady_state_successful_steps": self.successful_optimizer_steps,
                "steady_state_positive_lr_updates": self.successful_positive_lr_updates,
                "steady_state_skipped_steps": self.post_calibration_skips,
                "steady_state_overflow_rate": steady_overflow_rate,
                "steady_state_status": steady_status,
            },
            "consecutive_skipped_steps": self.consecutive_skipped_steps,
            "maximum_consecutive_skipped_steps": self.maximum_consecutive_skipped_steps,
            "finite_gradient_count": self.finite_gradient_count,
            "nonfinite_gradient_count": self.nonfinite_gradient_count,
            "nonfinite_loss_count": self.nonfinite_loss_count,
            "mean_finite_grad_norm": (
                round(float(np.mean(self._finite_grad_norms)), 6) if self._finite_grad_norms else None
            ),
            "maximum_finite_grad_norm": (
                round(float(np.max(self._finite_grad_norms)), 6) if self._finite_grad_norms else None
            ),
            "final_backbone_lr": bb_lr,
            "final_head_lr": hd_lr,
            "lr_history_sample": self.lr_history[:30],
            "stability_classification": self.classify_stability(),
            "invariants_verified": (
                self.attempted_optimizer_steps == self.successful_optimizer_steps + self.skipped_optimizer_steps
                and self.scheduler_steps == self.successful_optimizer_steps
                and self._hook_step_counter == self.successful_optimizer_steps
                and self.successful_optimizer_steps == self.successful_positive_lr_updates + self.successful_zero_lr_updates
            ),
        }


def snapshot_trainable_params(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Capture detached FP32 CPU clones of trainable parameters to verify real weight updates."""
    return {
        name: p.detach().float().cpu().clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }


def verify_trainable_params_changed(
    model: nn.Module,
    initial_snapshot: Dict[str, torch.Tensor],
) -> Dict[str, Any]:
    """Compare current trainable weights against initial snapshot."""
    max_abs_diff = 0.0
    sq_sum = 0.0
    changed_tensors = 0
    total_tensors = 0
    for name, p in model.named_parameters():
        if not p.requires_grad or name not in initial_snapshot:
            continue
        total_tensors += 1
        diff = (p.detach().float().cpu() - initial_snapshot[name]).abs()
        cur_max = float(diff.max().item()) if diff.numel() > 0 else 0.0
        if cur_max > 0.0:
            changed_tensors += 1
        max_abs_diff = max(max_abs_diff, cur_max)
        sq_sum += float((diff ** 2).sum().item())
    return {
        "parameters_changed": changed_tensors > 0 and max_abs_diff > 0.0,
        "changed_parameter_tensors": int(changed_tensors),
        "total_trainable_tensors": int(total_tensors),
        "max_abs_param_delta": round(max_abs_diff, 8),
        "l2_param_delta": round(math.sqrt(sq_sum), 8),
    }


def _deterministic_worker_init(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_deterministic_train_loader(
    dataset: Dataset,
    batch_size: int,
    seed: int,
    epoch: int,
    collate_fn: Callable,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Tuple[DataLoader, Dict[str, Any]]:
    """Build an architecture-independent shuffled DataLoader using a dedicated torch.Generator.

    Because the generator is freshly seeded from `(seed, epoch)` rather than global torch RNG,
    all 5 model architectures receive the EXACT same ordered training batches for a given
    `(dataset, seed, epoch)`, while different seeds produce independent shuffles.
    """
    sampler_seed = int(seed) + int(epoch) * 100003
    gen = torch.Generator()
    gen.manual_seed(sampler_seed)

    # Compute exact deterministic epoch order fingerprint using an identical mirror generator
    mirror_gen = torch.Generator()
    mirror_gen.manual_seed(sampler_seed)
    perm = torch.randperm(len(dataset), generator=mirror_gen).tolist()

    def _ex_id(i: int) -> str:
        if hasattr(dataset, "examples"):
            return str(dataset.examples[i].example_id)
        return f"idx_{i}"

    ordered_ids = [_ex_id(i) for i in perm]
    full_sha = hashlib.sha256("\n".join(ordered_ids).encode("utf-8")).hexdigest()

    first_10_batches: List[List[str]] = []
    first_10_hashes: List[str] = []
    for b_idx in range(min(10, math.ceil(len(ordered_ids) / max(1, batch_size)))):
        b_ids = ordered_ids[b_idx * batch_size : (b_idx + 1) * batch_size]
        first_10_batches.append(b_ids)
        first_10_hashes.append(hashlib.sha256(",".join(b_ids).encode("utf-8")).hexdigest()[:16])

    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=True,
        generator=gen,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        worker_init_fn=_deterministic_worker_init if num_workers > 0 else None,
        collate_fn=collate_fn,
    )
    order_meta = {
        "sampler_seed": sampler_seed,
        "epoch": int(epoch),
        "num_examples": len(dataset),
        "full_epoch_sample_order_sha256": full_sha,
        "first_10_batch_fingerprints": first_10_hashes,
        "first_3_batch_example_ids": first_10_batches[:3],
    }
    return loader, order_meta


class GPUPhaseTimer:
    """Synchronized GPU phase latency tracker separating warm-up from steady-state timings."""

    def __init__(self, warmup_steps: int = 3) -> None:
        self.warmup_steps = int(warmup_steps)
        self.data_load_ms: List[float] = []
        self.forward_ms: List[float] = []
        self.backward_ms: List[float] = []
        self.clip_ms: List[float] = []
        self.optimizer_ms: List[float] = []
        self.end_to_end_update_ms: List[float] = []
        self.eval_batch_ms: List[float] = []
        self.batch_seq_lens: List[int] = []
        self.total_tokens: int = 0

    def to_dict(
        self,
        device: torch.device,
        num_train_updates_per_epoch: int,
        val_clean_sec: float,
        val_noisy_sec: float,
        fp16_check_sec: float,
        total_wall_sec: float,
        planned_epochs: int = 10,
    ) -> Dict[str, Any]:
        e2e_stats = _stats_summary(self.end_to_end_update_ms, warmup_drop=self.warmup_steps)
        steady_e2e_ms = float(e2e_stats["mean"] or 0.0)
        est_train_ep_sec = (steady_e2e_ms / 1000.0) * max(1, num_train_updates_per_epoch)
        est_total_train_sec = planned_epochs * est_train_ep_sec
        est_total_eval_sec = planned_epochs * val_clean_sec + val_noisy_sec + fp16_check_sec
        est_total_sec = est_total_train_sec + est_total_eval_sec
        total_train_s = sum(self.end_to_end_update_ms) / 1000.0

        seq_arr = np.asarray(self.batch_seq_lens, dtype=np.float64) if self.batch_seq_lens else np.asarray([0.0])
        train_timing = {
            "cuda_synchronized": device.type == "cuda",
            "data_load_ms": _stats_summary(self.data_load_ms, warmup_drop=self.warmup_steps),
            "forward_ms": _stats_summary(self.forward_ms, warmup_drop=self.warmup_steps),
            "backward_ms": _stats_summary(self.backward_ms, warmup_drop=self.warmup_steps),
            "clip_ms": _stats_summary(self.clip_ms, warmup_drop=self.warmup_steps),
            "optimizer_ms": _stats_summary(self.optimizer_ms, warmup_drop=self.warmup_steps),
            "end_to_end_update_ms": e2e_stats,
            "tokens_per_sec": round(self.total_tokens / max(1e-6, total_train_s), 1),
            "batch_seq_len_distribution": {
                "min": int(seq_arr.min()),
                "mean": round(float(seq_arr.mean()), 2),
                "median": round(float(np.median(seq_arr)), 2),
                "p95": round(float(np.percentile(seq_arr, 95)), 2),
                "max": int(seq_arr.max()),
            },
        }
        eval_timing = {
            "cuda_synchronized": device.type == "cuda",
            "eval_batch_ms": _stats_summary(self.eval_batch_ms, warmup_drop=0),
            "measured_val_clean_sec": round(val_clean_sec, 2),
            "measured_val_noisy_sec": round(val_noisy_sec, 2),
            "measured_fp16_check_sec": round(fp16_check_sec, 2),
        }
        return {
            "device_type": device.type,
            "cuda_synchronized": device.type == "cuda",
            "peak_allocated_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else 0.0,
            "peak_reserved_vram_mb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2) if device.type == "cuda" else 0.0,
            "training_timing": train_timing,
            "evaluation_timing": eval_timing,
            "data_load_ms": train_timing["data_load_ms"],
            "forward_ms": train_timing["forward_ms"],
            "backward_ms": train_timing["backward_ms"],
            "clip_ms": train_timing["clip_ms"],
            "optimizer_ms": train_timing["optimizer_ms"],
            "end_to_end_update_ms": e2e_stats,
            "eval_batch_ms": eval_timing["eval_batch_ms"],
            "tokens_per_sec": train_timing["tokens_per_sec"],
            "batch_seq_len_distribution": train_timing["batch_seq_len_distribution"],
            "measured_val_clean_sec": eval_timing["measured_val_clean_sec"],
            "measured_val_noisy_sec": eval_timing["measured_val_noisy_sec"],
            "measured_fp16_check_sec": eval_timing["measured_fp16_check_sec"],
            "total_wall_clock_sec": round(total_wall_sec, 2),
            "estimated_full_training_breakdown": {
                "planned_epochs": int(planned_epochs),
                "updates_per_epoch": int(num_train_updates_per_epoch),
                "est_train_sec_per_epoch": round(est_train_ep_sec, 1),
                "est_val_sec_per_epoch": round(val_clean_sec, 1),
                "est_total_train_sec": round(est_total_train_sec, 1),
                "est_total_eval_sec": round(est_total_eval_sec, 1),
                "est_final_noisy_plus_fp16_sec": round(val_noisy_sec + fp16_check_sec, 1),
                "est_total_hours_single_run": round(est_total_sec / 3600.0, 3),
                "est_total_hours": round(est_total_sec / 3600.0, 3),
                "est_total_hours_with_15pct_safety_margin": round((est_total_sec * 1.15) / 3600.0, 3),
                "note": (
                    "Separated CUDA-synchronized estimate: planned_epochs*(steady_e2e_update_sec*updates_per_epoch "
                    "+ val_clean_sec) + val_noisy_sec + fp16_check_sec. Excludes first 3 warmup steps and initial "
                    "AMP scale-calibration overhead (~seconds); add 15% safety margin for SLURM --time."
                ),
            },
        }
