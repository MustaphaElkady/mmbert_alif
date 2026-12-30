"""Numerically stable, FP16-safe Bidirectional & Chunked ALIF layers.

Implements the Adaptive Leaky Integrate-and-Fire (ALIF) dynamics strictly following
ANTIGRAVITY_GUARDRAILS.md:
- Membrane update (soft reset):
    U_t = beta * U_{t-1} + I_t - theta_{t-1} * s_{t-1}
- Adaptation trace & adaptive threshold:
    b_t = rho * b_{t-1} + s_{t-1}
    theta_t = theta_0 + (gamma_scale * gamma) * b_t
- Spike emission:
    s_t = Heaviside(U_t - theta_t)  with ATan or FastSigmoid surrogate gradient.
- FP32 Membrane Dynamics:
    All recurrence updates execute inside `autocast(enabled=False)` in FP32, then cast
    outputs back to the input dtype (FP16 on Kaggle T4) to prevent underflow/NaN.
- Chunked ALIF:
    For long sequences (`L >= chunk_threshold`, e.g., 1024), processes chunks of
    `chunk_size` (128 or 256) with detached state carry-over across chunks to prevent
    vanishing surrogate gradients and reduce T4 VRAM.
- Optional SpikingJelly (`cupy`) detection with automatic fallback to TorchScript-fused
  PyTorch recurrence kernels.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

# Detect optional SpikingJelly + CuPy acceleration backend
try:
    import cupy  # noqa: F401
    import spikingjelly  # noqa: F401

    HAS_SPIKINGJELLY_CUPY = True
except Exception:
    HAS_SPIKINGJELLY_CUPY = False


class ATanSurrogate(torch.autograd.Function):
    """Heaviside step with smooth Arctangent surrogate derivative."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return (x >= 0.0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x,) = ctx.saved_tensors
        alpha = ctx.alpha
        denom = 1.0 + (math.pi * 0.5 * alpha * x).pow(2)
        grad_x = grad_output * (alpha * 0.5) / denom
        return grad_x, None


class FastSigmoidSurrogate(torch.autograd.Function):
    """Heaviside step with FastSigmoid surrogate derivative."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float = 10.0) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return (x >= 0.0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x,) = ctx.saved_tensors
        alpha = ctx.alpha
        denom = (1.0 + alpha * x.abs()).pow(2)
        grad_x = grad_output * 0.5 / denom
        return grad_x, None


def _surrogate_spike(x: torch.Tensor, surrogate_type: str, alpha: float) -> torch.Tensor:
    if surrogate_type == "atan":
        return ATanSurrogate.apply(x, alpha)
    if surrogate_type == "fast_sigmoid":
        return FastSigmoidSurrogate.apply(x, alpha)
    raise ValueError(f"Unsupported surrogate_type '{surrogate_type}'. Use 'atan' or 'fast_sigmoid'.")


def _logit(p: torch.Tensor) -> torch.Tensor:
    p_clamped = p.clamp(1e-4, 1.0 - 1e-4)
    return torch.log(p_clamped / (1.0 - p_clamped))


@torch.jit.script
def _alif_chunk_atan_jit(
    currents: torch.Tensor,
    mask: torch.Tensor,
    beta: torch.Tensor,
    rho: torch.Tensor,
    theta_0: torch.Tensor,
    gamma_eff: torch.Tensor,
    reset_eta: torch.Tensor,
    u_init: torch.Tensor,
    b_init: torch.Tensor,
    s_init: torch.Tensor,
    alpha: float,
    hard_spikes: bool,
    reset_state_per_step: bool,
    use_base_reset: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """TorchScript-compiled ALIF recurrence chunk with ATan STE (hard) or Continuous-Soft activation.

    - `hard_spikes=True`: Exact Heaviside forward + ATan surrogate backward (`Full-ALIF` / `LIF`).
    - `hard_spikes=False`: Continuous non-spiking counterpart (`Continuous-Soft-ALIF`), removing
      discrete Heaviside binarization while preserving identical leaky membrane & adaptation dynamics.
    - `reset_state_per_step=True`: Explicitly zeroes `(u, b, s_prev)` before every token step
      (`hard_reset` / `soft_reset` state-reset falsification controls).
    - `use_base_reset=False` (E0 / E3a / E3c-adapted): subtracts `reset_eta * theta_prev * s_prev`.
      When `reset_eta == 1.0`, reduces bit-for-bit to original `theta_prev * s_prev`.
    - `use_base_reset=True` (E3b / E3c-base): subtracts `reset_eta * theta_0 * s_prev`.
    - `mask`: `[T, B, 1]` valid-token mask freezes states to 0 on padding tokens.
    """
    seq_len = currents.size(0)
    batch_size = currents.size(1)
    hidden = currents.size(2)

    spikes = torch.empty((seq_len, batch_size, hidden), dtype=currents.dtype, device=currents.device)
    membranes = torch.empty((seq_len, batch_size, hidden), dtype=currents.dtype, device=currents.device)
    margins = torch.empty((seq_len, batch_size, hidden), dtype=currents.dtype, device=currents.device)

    u = u_init
    b = b_init
    s_prev = s_init
    pi_half_alpha = 1.5707963267948966 * alpha

    for t in range(seq_len):
        m_t = mask[t]
        if reset_state_per_step:
            u = torch.zeros_like(u)
            b = torch.zeros_like(b)
            s_prev = torch.zeros_like(s_prev)
        theta_prev = theta_0 + gamma_eff * b
        reset_ref = theta_0 if use_base_reset else theta_prev
        u = (beta * u + currents[t] - (reset_eta * reset_ref) * s_prev) * m_t
        b = (rho * b + s_prev) * m_t
        theta_t = theta_0 + gamma_eff * b
        margin = (u - theta_t) * m_t

        soft_s = 0.5 + (1.0 / 3.141592653589793) * torch.atan(pi_half_alpha * margin)
        if hard_spikes:
            hard_s = (margin >= 0.0).to(currents.dtype)
            s = (hard_s.detach() + (soft_s - soft_s.detach())) * m_t
        else:
            s = soft_s * m_t

        spikes[t] = s
        membranes[t] = u
        margins[t] = margin
        s_prev = s

    return spikes, membranes, margins, u, b, s_prev


@torch.jit.script
def _alif_chunk_fast_sigmoid_jit(
    currents: torch.Tensor,
    mask: torch.Tensor,
    beta: torch.Tensor,
    rho: torch.Tensor,
    theta_0: torch.Tensor,
    gamma_eff: torch.Tensor,
    reset_eta: torch.Tensor,
    u_init: torch.Tensor,
    b_init: torch.Tensor,
    s_init: torch.Tensor,
    alpha: float,
    hard_spikes: bool,
    reset_state_per_step: bool,
    use_base_reset: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """TorchScript-compiled ALIF recurrence chunk with FastSigmoid STE (hard) or Continuous-Soft."""
    seq_len = currents.size(0)
    batch_size = currents.size(1)
    hidden = currents.size(2)

    spikes = torch.empty((seq_len, batch_size, hidden), dtype=currents.dtype, device=currents.device)
    membranes = torch.empty((seq_len, batch_size, hidden), dtype=currents.dtype, device=currents.device)
    margins = torch.empty((seq_len, batch_size, hidden), dtype=currents.dtype, device=currents.device)

    u = u_init
    b = b_init
    s_prev = s_init

    for t in range(seq_len):
        m_t = mask[t]
        if reset_state_per_step:
            u = torch.zeros_like(u)
            b = torch.zeros_like(b)
            s_prev = torch.zeros_like(s_prev)
        theta_prev = theta_0 + gamma_eff * b
        reset_ref = theta_0 if use_base_reset else theta_prev
        u = (beta * u + currents[t] - (reset_eta * reset_ref) * s_prev) * m_t
        b = (rho * b + s_prev) * m_t
        theta_t = theta_0 + gamma_eff * b
        margin = (u - theta_t) * m_t

        soft_s = 0.5 * (1.0 + margin / (1.0 + alpha * torch.abs(margin)))
        if hard_spikes:
            hard_s = (margin >= 0.0).to(currents.dtype)
            s = (hard_s.detach() + (soft_s - soft_s.detach())) * m_t
        else:
            s = soft_s * m_t

        spikes[t] = s
        membranes[t] = u
        margins[t] = margin
        s_prev = s

    return spikes, membranes, margins, u, b, s_prev


@torch.jit.script
def _alif_chunk_time_norm_jit(
    currents: torch.Tensor,
    mask: torch.Tensor,
    beta_step: torch.Tensor,
    current_scale: torch.Tensor,
    rho: torch.Tensor,
    theta_0: torch.Tensor,
    gamma_eff: torch.Tensor,
    reset_eta: torch.Tensor,
    u_init: torch.Tensor,
    b_init: torch.Tensor,
    s_init: torch.Tensor,
    alpha: float,
    hard_spikes: bool,
    reset_state_per_step: bool,
    use_base_reset: bool,
    use_atan: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """TorchScript-compiled ALIF chunk with per-step time-normalized decay `beta_step [T, B, H]`
    and current scaling `current_scale [T, B, H]` for Phase E controlled fragmentation (D2/D3/D5).

    Update equation:
      U_t = (beta_step_t * U_{t-1} + current_scale_t * I_t - (reset_eta * reset_ref) * s_{t-1}) * m_t
    """
    seq_len = currents.size(0)
    batch_size = currents.size(1)
    hidden = currents.size(2)

    spikes = torch.empty((seq_len, batch_size, hidden), dtype=currents.dtype, device=currents.device)
    membranes = torch.empty((seq_len, batch_size, hidden), dtype=currents.dtype, device=currents.device)
    margins = torch.empty((seq_len, batch_size, hidden), dtype=currents.dtype, device=currents.device)

    u = u_init
    b = b_init
    s_prev = s_init
    pi_half_alpha = 1.5707963267948966 * alpha

    for t in range(seq_len):
        m_t = mask[t]
        if reset_state_per_step:
            u = torch.zeros_like(u)
            b = torch.zeros_like(b)
            s_prev = torch.zeros_like(s_prev)
        theta_prev = theta_0 + gamma_eff * b
        reset_ref = theta_0 if use_base_reset else theta_prev
        u = (beta_step[t] * u + current_scale[t] * currents[t] - (reset_eta * reset_ref) * s_prev) * m_t
        b = (rho * b + s_prev) * m_t
        theta_t = theta_0 + gamma_eff * b
        margin = (u - theta_t) * m_t

        if use_atan:
            soft_s = 0.5 + (1.0 / 3.141592653589793) * torch.atan(pi_half_alpha * margin)
        else:
            soft_s = 0.5 * (1.0 + margin / (1.0 + alpha * torch.abs(margin)))
        if hard_spikes:
            hard_s = (margin >= 0.0).to(currents.dtype)
            s = (hard_s.detach() + (soft_s - soft_s.detach())) * m_t
        else:
            s = soft_s * m_t

        spikes[t] = s
        membranes[t] = u
        margins[t] = margin
        s_prev = s

    return spikes, membranes, margins, u, b, s_prev


def compute_time_normalized_factors(
    raw_beta: torch.Tensor,
    step_k: torch.Tensor,
    time_norm_mode: str = "decay_and_current",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Numerically stable per-step decay `beta_step = beta^(1/k)` and current scale `(1 - beta^(1/k)) / (1 - beta)`.

    Uses `log_beta = logsigmoid(raw_beta) <= 0` and `expm1(log_beta / k) / expm1(log_beta)`,
    with smooth analytic limit `1 / k` as `beta -> 1-` (`|log_beta| < 1e-6`), guaranteeing:
    - Exact identity at `k = 1` (`beta_step = beta`, `current_scale = 1`).
    - Exact passive retention invariance: `(beta^(1/k))^k = beta`.
    - Exact constant-input equivalence without spikes: `sum_{j=0}^{k-1} beta_step^j * current_scale = 1`.
    - Zero NaN/Inf even when `beta = 1 - 1e-12`.
    """
    # raw_beta: [H], step_k: [T, B, 1] -> outputs [T, B, H] in FP32
    log_beta = torch.nn.functional.logsigmoid(raw_beta.float()).view(1, 1, -1)  # <= 0
    k = step_k.float().clamp_min(1.0)  # [T, B, 1]
    if time_norm_mode == "none":
        beta_val = torch.sigmoid(raw_beta.float()).view(1, 1, -1).expand(k.size(0), k.size(1), -1)
        return beta_val, torch.ones_like(beta_val)

    x_step = log_beta / k
    beta_step = torch.exp(x_step)
    if time_norm_mode == "decay_only":
        return beta_step, torch.ones_like(beta_step)
    if time_norm_mode == "decay_and_current":
        small = log_beta.abs() < 1e-6
        safe_denom = torch.where(small, torch.full_like(log_beta, -1.0), torch.expm1(log_beta))
        ratio = torch.expm1(x_step) / safe_denom
        c_scale = torch.where(small, 1.0 / k, ratio)
        # Preserve exact 1.0 wherever k == 1.0
        c_scale = torch.where(k == 1.0, torch.ones_like(c_scale), c_scale)
        return beta_step, c_scale
    raise ValueError(f"Unsupported time_norm_mode '{time_norm_mode}'. Use 'none', 'decay_only', or 'decay_and_current'.")


def _reverse_valid_prefix(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Reverse valid prefix `[0 .. L_i - 1]` per sample while keeping trailing padding at `[L_i .. L - 1]`.

    Guarantees exact bit-for-bit padding invariance in backward ALIF sweeps even under
    fixed-stride parallel chunking (`C=64, W=16`), because trailing padding never shifts
    chunk boundaries for valid tokens.
    """
    bsz, seq_len = x.shape[0], x.shape[1]
    pos = torch.arange(seq_len, device=x.device, dtype=torch.long).unsqueeze(0).expand(bsz, seq_len)
    lens = lengths.to(device=x.device, dtype=torch.long).unsqueeze(1)
    rev_idx = torch.where(pos < lens, (lens - 1 - pos).clamp_min(0), pos)
    if x.ndim == 2:
        return torch.gather(x, dim=1, index=rev_idx)
    gather_idx = rev_idx.unsqueeze(-1).expand_as(x)
    return torch.gather(x, dim=1, index=gather_idx)


class UnidirectionalALIFLayer(nn.Module):
    """Single-direction Adaptive Leaky Integrate-and-Fire (ALIF) sequence layer.

    Features:
    - Pre-projection `LayerNorm` to stabilize synaptic currents and prevent dead neurons.
    - Learnable per-channel decay `beta = sigmoid(raw_beta)` in `(0, 1)`.
    - Learnable per-channel adaptation decay `rho = sigmoid(raw_rho)` in `(0, 1)`.
    - Learnable base threshold `theta_0` and adaptive increment `gamma` (or frozen `gamma = 0`
      when `static_threshold=True` for LIF ablation).
    - `gamma_scale` runtime multiplier for epoch-1 `gamma_warmup` scheduling.
    - Chunked recurrence (`chunk_size`) for long sequences (`L >= chunk_threshold`).
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        beta_init_range: Tuple[float, float] = (0.5, 0.8),
        rho_init: float = 0.85,
        theta_0_init: float = 0.35,
        gamma_init: float = 0.25,
        static_threshold: bool = False,
        surrogate_type: str = "atan",
        surrogate_alpha: float = 2.0,
        chunk_size: int = 256,
        chunk_threshold: int = 1024,
        parallel_chunks: bool = False,
        chunk_overlap: int = 16,
        spike_mode: str = "hard",
        use_jit: bool = True,
        reset_mode: str = "subtractive_adapted",
        reset_eta: float = 1.0,
        reset_learnable: bool = False,
    ) -> None:
        super().__init__()
        if surrogate_type not in ("atan", "fast_sigmoid"):
            raise ValueError(f"Unsupported surrogate_type '{surrogate_type}'.")
        if spike_mode not in ("hard", "continuous_soft", "hard_reset", "soft_reset", "state_reset"):
            raise ValueError(
                f"Unsupported spike_mode '{spike_mode}'. "
                "Use 'hard', 'continuous_soft', 'hard_reset', 'soft_reset', or 'state_reset'."
            )
        if reset_mode not in ("subtractive_adapted", "damped_adapted", "damped_base"):
            raise ValueError(
                f"Unsupported reset_mode '{reset_mode}'. "
                "Use 'subtractive_adapted', 'damped_adapted', or 'damped_base'."
            )
        if not (0.0 < float(reset_eta) <= 1.0):
            raise ValueError(f"reset_eta must be in (0, 1], got {reset_eta}.")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.static_threshold = static_threshold
        self.surrogate_type = surrogate_type
        self.surrogate_alpha = float(surrogate_alpha)
        self.chunk_size = int(chunk_size)
        self.chunk_threshold = int(chunk_threshold)
        self.parallel_chunks = bool(parallel_chunks)
        self.chunk_overlap = max(0, int(chunk_overlap))
        self.spike_mode = str(spike_mode)
        self.use_jit = bool(use_jit)
        self.reset_mode = str(reset_mode)
        self.reset_eta_init = float(reset_eta)
        self.reset_learnable = bool(reset_learnable)
        self.use_base_reset = self.reset_mode == "damped_base"

        # Guardrail §3.2: LayerNorm before synaptic current projection
        self.input_norm = nn.LayerNorm(input_size)
        self.input_proj = nn.Linear(input_size, hidden_size)
        # Positive bias shifts initial firing rate cleanly into ~0.3-0.5
        nn.init.constant_(self.input_proj.bias, 0.25)

        # Learnable per-channel beta strictly in (0, 1) via sigmoid
        beta_vals = torch.linspace(beta_init_range[0], beta_init_range[1], hidden_size)
        self.raw_beta = nn.Parameter(_logit(beta_vals))

        # Learnable per-channel adaptation decay rho strictly in (0, 1)
        rho_vals = torch.full((hidden_size,), float(rho_init))
        self.raw_rho = nn.Parameter(_logit(rho_vals))

        # Learnable base firing threshold theta_0
        self.theta_0 = nn.Parameter(torch.full((hidden_size,), float(theta_0_init)))

        # Learnable adaptive threshold increment gamma (frozen at 0 for static LIF control)
        if static_threshold:
            self.gamma = nn.Parameter(torch.zeros(hidden_size), requires_grad=False)
        else:
            self.gamma = nn.Parameter(torch.full((hidden_size,), float(gamma_init)))

        # Runtime warmup multiplier (ramped from e.g. 0.1 -> 1.0 during epoch 1)
        self.register_buffer("gamma_scale", torch.tensor(1.0, dtype=torch.float32), persistent=False)

        # Phase 1 Controlled Damped Reset (E0/E3a/E3b fixed: +0 params; E3c learnable: +H params)
        if self.reset_learnable:
            eta_init_vals = torch.full((hidden_size,), float(self.reset_eta_init))
            self.raw_reset_eta = nn.Parameter(_logit(eta_init_vals))
        else:
            self.raw_reset_eta = None

    def set_gamma_scale(self, scale: float) -> None:
        """Set epoch-1 gamma warmup multiplier in [0, 1]."""
        self.gamma_scale.fill_(float(scale))

    def get_effective_reset_eta(self, device: torch.device) -> torch.Tensor:
        """Return effective reset damping vector `[1, H]` in FP32."""
        if self.raw_reset_eta is not None:
            return torch.sigmoid(self.raw_reset_eta.float()).view(1, -1)
        return torch.full((1, self.hidden_size), self.reset_eta_init, dtype=torch.float32, device=device)

    def get_effective_params(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        beta = torch.sigmoid(self.raw_beta.float()).view(1, -1)
        rho = torch.sigmoid(self.raw_rho.float()).view(1, -1)
        # Keep theta_0 strictly positive so soft-reset cannot flip into positive feedback
        theta_0 = self.theta_0.float().clamp_min(1e-3).view(1, -1)
        if self.static_threshold:
            gamma_eff = torch.zeros_like(theta_0)
        else:
            gamma_eff = (self.gamma.float().abs() * self.gamma_scale.float()).view(1, -1)
        return beta, rho, theta_0, gamma_eff

    def forward(
        self,
        x: torch.Tensor,
        modulatory_current: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        step_k: Optional[torch.Tensor] = None,
        time_norm_mode: str = "none",
        global_beta_power: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run ALIF recurrence over `[B, L, D_in]`.

        Optional inference-only time-step normalization (Phase E D2/D3/D5):
        - `step_k`: `[B, L]` per-token repetition/fragmentation factor `k_t >= 1`.
        - `time_norm_mode`: `'none'`, `'decay_only'` (D2), or `'decay_and_current'` (D3).
        - `global_beta_power`: optional scalar `p` replacing `beta` with `beta^(1/p)` globally (D5).
        When `step_k is None` and `global_beta_power is None`, executes the exact original path.

        Returns:
            spikes: `[B, L, H]` (cast back to `x.dtype`)
            membranes: `[B, L, H]` (cast back to `x.dtype`)
            margins: `[B, L, H]` (`U_t - theta_t`, cast back to `x.dtype`)
        """
        orig_dtype = x.dtype
        bsz, seq_len, _ = x.shape

        # Guardrail §3.1: Execute all membrane dynamics in FP32 inside autocast(enabled=False)
        device_type = x.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            x_fp32 = x.float()
            currents = self.input_proj(self.input_norm(x_fp32))  # [B, L, H]
            if modulatory_current is not None:
                currents = currents + modulatory_current.float()

            if attention_mask is not None:
                mask_f = attention_mask.float().unsqueeze(-1)  # [B, L, 1]
                currents = currents * mask_f
            else:
                mask_f = torch.ones((bsz, seq_len, 1), dtype=torch.float32, device=x.device)

            hard_spikes = self.spike_mode in ("hard", "hard_reset", "state_reset")
            reset_state_per_step = self.spike_mode in ("hard_reset", "soft_reset", "state_reset")

            use_time_norm = (
                (step_k is not None and time_norm_mode != "none")
                or (global_beta_power is not None and abs(float(global_beta_power) - 1.0) > 1e-8)
            )
            if use_time_norm:
                currents_t = currents.transpose(0, 1).contiguous()
                mask_t = mask_f.transpose(0, 1).contiguous()
                _, rho, theta_0, gamma_eff = self.get_effective_params()
                reset_eta = self.get_effective_reset_eta(x.device)
                if global_beta_power is not None and abs(float(global_beta_power) - 1.0) > 1e-8:
                    k_t = torch.full((seq_len, bsz, 1), float(global_beta_power), dtype=torch.float32, device=x.device)
                    eff_mode = "decay_only" if time_norm_mode == "none" else time_norm_mode
                else:
                    k_t = step_k.float().transpose(0, 1).unsqueeze(-1).contiguous()  # [L, B, 1]
                    eff_mode = time_norm_mode
                beta_step, c_scale = compute_time_normalized_factors(self.raw_beta, k_t, time_norm_mode=eff_mode)
                u_init = torch.zeros((bsz, self.hidden_size), dtype=torch.float32, device=x.device)
                b_init = torch.zeros_like(u_init)
                s_init = torch.zeros_like(u_init)
                s_c, u_c, m_c, _, _, _ = _alif_chunk_time_norm_jit(
                    currents_t, mask_t, beta_step, c_scale, rho, theta_0, gamma_eff, reset_eta,
                    u_init, b_init, s_init, self.surrogate_alpha,
                    hard_spikes, reset_state_per_step, self.use_base_reset,
                    self.surrogate_type == "atan",
                )
                spikes = s_c.transpose(0, 1).contiguous()
                membranes = u_c.transpose(0, 1).contiguous()
                margins = m_c.transpose(0, 1).contiguous()
            elif self.parallel_chunks and self.chunk_size > 0 and seq_len > self.chunk_size:
                c_size = self.chunk_size
                w_ov = min(self.chunk_overlap, c_size)
                pad_right = (c_size - (seq_len % c_size)) % c_size
                currents_p = torch.nn.functional.pad(currents, (0, 0, w_ov, pad_right))
                mask_p = torch.nn.functional.pad(mask_f, (0, 0, w_ov, pad_right))
                n_chunks = (seq_len + pad_right) // c_size
                windows = currents_p.unfold(dimension=1, size=w_ov + c_size, step=c_size)
                m_windows = mask_p.unfold(dimension=1, size=w_ov + c_size, step=c_size)
                c_par = (
                    windows.permute(3, 0, 1, 2)
                    .contiguous()
                    .view(w_ov + c_size, bsz * n_chunks, self.hidden_size)
                )
                m_par = (
                    m_windows.permute(3, 0, 1, 2)
                    .contiguous()
                    .view(w_ov + c_size, bsz * n_chunks, 1)
                )
                beta, rho, theta_0, gamma_eff = self.get_effective_params()
                reset_eta = self.get_effective_reset_eta(x.device)
                u_init = torch.zeros((bsz * n_chunks, self.hidden_size), dtype=torch.float32, device=x.device)
                b_init = torch.zeros_like(u_init)
                s_init = torch.zeros_like(u_init)

                if self.surrogate_type == "atan":
                    s_p, u_p, m_p, _, _, _ = _alif_chunk_atan_jit(
                        c_par, m_par, beta, rho, theta_0, gamma_eff, reset_eta, u_init, b_init, s_init,
                        self.surrogate_alpha, hard_spikes, reset_state_per_step, self.use_base_reset,
                    )
                else:
                    s_p, u_p, m_p, _, _, _ = _alif_chunk_fast_sigmoid_jit(
                        c_par, m_par, beta, rho, theta_0, gamma_eff, reset_eta, u_init, b_init, s_init,
                        self.surrogate_alpha, hard_spikes, reset_state_per_step, self.use_base_reset,
                    )

                # Discard the W warm-up prefix steps and stitch chunks back to [B, seq_len, H]
                spikes = (
                    s_p[w_ov:]
                    .view(c_size, bsz, n_chunks, self.hidden_size)
                    .permute(1, 2, 0, 3)
                    .contiguous()
                    .view(bsz, n_chunks * c_size, self.hidden_size)[:, :seq_len]
                )
                membranes = (
                    u_p[w_ov:]
                    .view(c_size, bsz, n_chunks, self.hidden_size)
                    .permute(1, 2, 0, 3)
                    .contiguous()
                    .view(bsz, n_chunks * c_size, self.hidden_size)[:, :seq_len]
                )
                margins = (
                    m_p[w_ov:]
                    .view(c_size, bsz, n_chunks, self.hidden_size)
                    .permute(1, 2, 0, 3)
                    .contiguous()
                    .view(bsz, n_chunks * c_size, self.hidden_size)[:, :seq_len]
                )
            else:
                # Time-major `[L, B, H]` for sequential / carried-state chunked recurrence
                currents_t = currents.transpose(0, 1).contiguous()
                mask_t = mask_f.transpose(0, 1).contiguous()  # [L, B, 1]
                beta, rho, theta_0, gamma_eff = self.get_effective_params()
                reset_eta = self.get_effective_reset_eta(x.device)

                u_state = torch.zeros((bsz, self.hidden_size), dtype=torch.float32, device=x.device)
                b_state = torch.zeros((bsz, self.hidden_size), dtype=torch.float32, device=x.device)
                s_state = torch.zeros((bsz, self.hidden_size), dtype=torch.float32, device=x.device)

                use_chunking = (self.chunk_size > 0) and (seq_len >= self.chunk_threshold) and (seq_len > self.chunk_size)
                step_size = self.chunk_size if use_chunking else seq_len

                spike_chunks = []
                mem_chunks = []
                margin_chunks = []

                for start in range(0, seq_len, step_size):
                    end = min(seq_len, start + step_size)
                    c_chunk = currents_t[start:end]
                    m_chunk = mask_t[start:end]

                    if self.use_jit:
                        if self.surrogate_type == "atan":
                            s_c, u_c, m_c, u_state, b_state, s_state = _alif_chunk_atan_jit(
                                c_chunk, m_chunk, beta, rho, theta_0, gamma_eff, reset_eta,
                                u_state, b_state, s_state, self.surrogate_alpha,
                                hard_spikes, reset_state_per_step, self.use_base_reset,
                            )
                        else:
                            s_c, u_c, m_c, u_state, b_state, s_state = _alif_chunk_fast_sigmoid_jit(
                                c_chunk, m_chunk, beta, rho, theta_0, gamma_eff, reset_eta,
                                u_state, b_state, s_state, self.surrogate_alpha,
                                hard_spikes, reset_state_per_step, self.use_base_reset,
                            )
                    else:
                        s_list, u_list, m_list = [], [], []
                        for t in range(c_chunk.size(0)):
                            mt = m_chunk[t]
                            if reset_state_per_step:
                                u_state = torch.zeros_like(u_state)
                                b_state = torch.zeros_like(b_state)
                                s_state = torch.zeros_like(s_state)
                            theta_prev = theta_0 + gamma_eff * b_state
                            reset_ref = theta_0 if self.use_base_reset else theta_prev
                            u_state = (beta * u_state + c_chunk[t] - (reset_eta * reset_ref) * s_state) * mt
                            b_state = (rho * b_state + s_state) * mt
                            theta_t = theta_0 + gamma_eff * b_state
                            margin = (u_state - theta_t) * mt
                            if hard_spikes:
                                s_state = _surrogate_spike(margin, self.surrogate_type, self.surrogate_alpha) * mt
                            else:
                                if self.surrogate_type == "atan":
                                    s_state = (0.5 + (1.0 / math.pi) * torch.atan(0.5 * math.pi * self.surrogate_alpha * margin)) * mt
                                else:
                                    s_state = (0.5 * (1.0 + margin / (1.0 + self.surrogate_alpha * margin.abs()))) * mt
                            s_list.append(s_state)
                            u_list.append(u_state)
                            m_list.append(margin)
                        s_c = torch.stack(s_list, dim=0)
                        u_c = torch.stack(u_list, dim=0)
                        m_c = torch.stack(m_list, dim=0)

                    spike_chunks.append(s_c)
                    mem_chunks.append(u_c)
                    margin_chunks.append(m_c)

                    if use_chunking and end < seq_len:
                        u_state = u_state.detach()
                        b_state = b_state.detach()
                        s_state = s_state.detach()

                spikes = torch.cat(spike_chunks, dim=0).transpose(0, 1).contiguous()
                membranes = torch.cat(mem_chunks, dim=0).transpose(0, 1).contiguous()
                margins = torch.cat(margin_chunks, dim=0).transpose(0, 1).contiguous()

            if attention_mask is not None:
                mask_f = attention_mask.float().unsqueeze(-1)
                spikes = spikes * mask_f
                membranes = membranes * mask_f
                margins = margins * mask_f

        return spikes.to(orig_dtype), membranes.to(orig_dtype), margins.to(orig_dtype)


class BidirectionalALIFLayer(nn.Module):
    """Bidirectional ALIF layer combining forward and backward spiking dynamics."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        beta_init_range: Tuple[float, float] = (0.5, 0.8),
        rho_init: float = 0.85,
        theta_0_init: float = 0.35,
        gamma_init: float = 0.25,
        static_threshold: bool = False,
        surrogate_type: str = "atan",
        surrogate_alpha: float = 2.0,
        chunk_size: int = 256,
        chunk_threshold: int = 1024,
        parallel_chunks: bool = False,
        chunk_overlap: int = 16,
        spike_mode: str = "hard",
        use_jit: bool = True,
        reset_mode: str = "subtractive_adapted",
        reset_eta: float = 1.0,
        reset_learnable: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.output_size = hidden_size * 2

        kwargs = dict(
            input_size=input_size,
            hidden_size=hidden_size,
            beta_init_range=beta_init_range,
            rho_init=rho_init,
            theta_0_init=theta_0_init,
            gamma_init=gamma_init,
            static_threshold=static_threshold,
            surrogate_type=surrogate_type,
            surrogate_alpha=surrogate_alpha,
            chunk_size=chunk_size,
            chunk_threshold=chunk_threshold,
            parallel_chunks=parallel_chunks,
            chunk_overlap=chunk_overlap,
            spike_mode=spike_mode,
            use_jit=use_jit,
            reset_mode=reset_mode,
            reset_eta=reset_eta,
            reset_learnable=reset_learnable,
        )
        self.fwd_alif = UnidirectionalALIFLayer(**kwargs)
        self.bwd_alif = UnidirectionalALIFLayer(**kwargs)

    def set_gamma_scale(self, scale: float) -> None:
        self.fwd_alif.set_gamma_scale(scale)
        self.bwd_alif.set_gamma_scale(scale)

    def forward(
        self,
        x: torch.Tensor,
        modulatory_current_fwd: Optional[torch.Tensor] = None,
        modulatory_current_bwd: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        stats_mask: Optional[torch.Tensor] = None,
        step_k: Optional[torch.Tensor] = None,
        time_norm_mode: str = "none",
        global_beta_power: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run bidirectional ALIF over `[B, L, D_in]` and return spikes, membranes, margins, and stats."""
        s_fwd, u_fwd, m_fwd = self.fwd_alif(
            x,
            modulatory_current=modulatory_current_fwd,
            attention_mask=attention_mask,
            step_k=step_k,
            time_norm_mode=time_norm_mode,
            global_beta_power=global_beta_power,
        )

        # Reverse ONLY the valid prefix per sample (keeping trailing padding at tail)
        # so backward chunk boundaries and per-step `step_k` are 100% aligned & padding-invariant.
        if attention_mask is not None:
            valid_lengths = attention_mask.long().sum(dim=1)
            x_rev = _reverse_valid_prefix(x, valid_lengths)
            mask_rev = _reverse_valid_prefix(attention_mask, valid_lengths)
            step_k_rev = _reverse_valid_prefix(step_k, valid_lengths) if step_k is not None else None
            mod_bwd_rev = (
                _reverse_valid_prefix(modulatory_current_bwd, valid_lengths)
                if modulatory_current_bwd is not None
                else None
            )
            s_bwd_rev, u_bwd_rev, m_bwd_rev = self.bwd_alif(
                x_rev,
                modulatory_current=mod_bwd_rev,
                attention_mask=mask_rev,
                step_k=step_k_rev,
                time_norm_mode=time_norm_mode,
                global_beta_power=global_beta_power,
            )
            s_bwd = _reverse_valid_prefix(s_bwd_rev, valid_lengths)
            u_bwd = _reverse_valid_prefix(u_bwd_rev, valid_lengths)
            m_bwd = _reverse_valid_prefix(m_bwd_rev, valid_lengths)
        else:
            x_rev = torch.flip(x, dims=[1])
            step_k_rev = torch.flip(step_k, dims=[1]) if step_k is not None else None
            mod_bwd_rev = (
                torch.flip(modulatory_current_bwd, dims=[1])
                if modulatory_current_bwd is not None
                else None
            )
            s_bwd_rev, u_bwd_rev, m_bwd_rev = self.bwd_alif(
                x_rev,
                modulatory_current=mod_bwd_rev,
                attention_mask=None,
                step_k=step_k_rev,
                time_norm_mode=time_norm_mode,
                global_beta_power=global_beta_power,
            )
            s_bwd = torch.flip(s_bwd_rev, dims=[1])
            u_bwd = torch.flip(u_bwd_rev, dims=[1])
            m_bwd = torch.flip(m_bwd_rev, dims=[1])

        spikes = torch.cat([s_fwd, s_bwd], dim=-1)      # [B, L, 2*H]
        membranes = torch.cat([u_fwd, u_bwd], dim=-1)   # [B, L, 2*H]
        margins = torch.cat([m_fwd, m_bwd], dim=-1)     # [B, L, 2*H]

        # Compute firing rate, dead-neuron, membrane, post-spike undershoot & threshold diagnostics (no grad)
        # When `stats_mask` is provided (e.g. non-padding, non-special content tokens where word_id >= 0),
        # statistics exclude both padding AND special tokens ([CLS]/[SEP]) without altering forward activations.
        with torch.no_grad():
            s_fp32 = spikes.float()
            u_fp32 = membranes.float()
            m_fp32 = margins.float()
            theta_fp32 = u_fp32 - m_fp32  # Exact adaptive threshold theta_t on valid tokens

            eff_mask = stats_mask if stats_mask is not None else attention_mask
            if eff_mask is not None:
                valid_bool = eff_mask.bool()  # [B, L]
                valid = valid_bool.float().unsqueeze(-1)  # [B, L, 1]
                denom = (valid.sum() * spikes.size(-1)).clamp_min(1.0)
                firing_rate = (s_fp32 * valid).sum() / denom
                per_neuron_spikes = (s_fp32 * valid).sum(dim=(0, 1))
                u_valid = u_fp32[valid_bool]
                theta_valid = theta_fp32[valid_bool]
            else:
                valid_bool = torch.ones((spikes.size(0), spikes.size(1)), dtype=torch.bool, device=spikes.device)
                firing_rate = s_fp32.mean()
                per_neuron_spikes = s_fp32.sum(dim=(0, 1))
                u_valid = u_fp32.reshape(-1, spikes.size(-1))
                theta_valid = theta_fp32.reshape(-1, spikes.size(-1))
            dead_neuron_pct = (per_neuron_spikes <= 0.0).float().mean() * 100.0

            # Post-spike / post-supra-threshold membrane undershoot & continuous activity-weighted post-reset U_t:
            # - For Hard ALIF (s in {0, 1}): (s_{t-1} > 0.5) is exact discrete post-spike, and
            #   activity_weighted_post_u_mean == post_spike_u_mean identically.
            # - For Soft ALIF (s in (0, 1)): (s_{t-1} > 0.5) is exact post-supra-threshold (U_{t-1} > theta_{t-1}),
            #   while activity_weighted_post_u_mean = sum(s_{t-1} * U_t) / sum(s_{t-1}) captures graded continuous reset.
            if spikes.size(1) > 1:
                pair_valid = valid_bool[:, 1:] & valid_bool[:, :-1]  # [B, L-1]
                pv_exp = pair_valid.unsqueeze(-1)
                pv_f = pv_exp.float()
                s_prev_fwd = s_fwd[:, :-1].float()
                s_prev_bwd = s_bwd[:, 1:].float()
                u_next_fwd = u_fwd[:, 1:].float()
                u_next_bwd = u_bwd[:, :-1].float()

                fwd_post_mask = (s_prev_fwd > 0.5) & pv_exp
                bwd_post_mask = (s_prev_bwd > 0.5) & pv_exp
                u_post = torch.cat([u_next_fwd[fwd_post_mask], u_next_bwd[bwd_post_mask]], dim=0)

                w_num = (s_prev_fwd * u_next_fwd * pv_f).sum() + (s_prev_bwd * u_next_bwd * pv_f).sum()
                w_den = (s_prev_fwd * pv_f).sum() + (s_prev_bwd * pv_f).sum()
                act_weighted_u = float((w_num / w_den).item()) if float(w_den.item()) > 1e-8 else None
            else:
                u_post = torch.empty(0, dtype=torch.float32, device=spikes.device)
                act_weighted_u = None

            eta_all = torch.cat(
                [
                    self.fwd_alif.get_effective_reset_eta(spikes.device),
                    self.bwd_alif.get_effective_reset_eta(spikes.device),
                ],
                dim=-1,
            )

            diagnostics = {
                "membrane_mean": float(u_valid.mean().item()) if u_valid.numel() > 0 else 0.0,
                "membrane_std": float(u_valid.std().item()) if u_valid.numel() > 1 else 0.0,
                "membrane_min": float(u_valid.min().item()) if u_valid.numel() > 0 else 0.0,
                "membrane_max": float(u_valid.max().item()) if u_valid.numel() > 0 else 0.0,
                "threshold_mean": float(theta_valid.mean().item()) if theta_valid.numel() > 0 else 0.0,
                "threshold_std": float(theta_valid.std().item()) if theta_valid.numel() > 1 else 0.0,
                "threshold_max": float(theta_valid.max().item()) if theta_valid.numel() > 0 else 0.0,
                "post_spike_count": int(u_post.numel()),
                "post_spike_u_mean": float(u_post.mean().item()) if u_post.numel() > 0 else None,
                "post_spike_u_neg_frac": float((u_post < 0.0).float().mean().item()) if u_post.numel() > 0 else None,
                "activity_weighted_post_u_mean": act_weighted_u,
                "reset_eta_mean": float(eta_all.mean().item()),
                "reset_eta_min": float(eta_all.min().item()),
                "reset_eta_max": float(eta_all.max().item()),
            }

        return {
            "spikes": spikes,
            "membranes": membranes,
            "margins": margins,
            "firing_rate": firing_rate,
            "dead_neuron_pct": dead_neuron_pct,
            "diagnostics": diagnostics,
        }
