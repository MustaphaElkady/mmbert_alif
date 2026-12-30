"""Multi-Timescale ALIF Boundary Recovery Head for Arabic Nested NER and Extractive QA.

Architecture:
1. Two parallel Bidirectional ALIF branches over `mmbert-base` hidden states `H [B, N, D]`:
   - Fast branch (`beta_fast` in `[0.2, 0.5]`): captures short inner entities & Arabic
     clitic/prefix/suffix boundaries.
   - Slow branch (`beta_slow` in `[0.8, 0.95]`): integrates subword-fragmented outer
     entities and full QA answer spans.
2. Cross-Scale Modulation Gate:
   - Fast-branch spikes `s_fast` inject a learned gated modulatory current into the slow
     branch's forward & backward synaptic inputs so inner entity boundaries inform rather
     than fragment outer nested entities.
3. Sub-Threshold Readout (Guardrail §3.3):
   - Always fuses BOTH binary spikes and continuous sub-threshold membrane potentials:
     `[s_fast, U_fast, s_slow, U_slow]` + residual connection to `H` for continuous precision.
4. Task-Specific Outputs:
   - `MultiTimescaleALIFNERHead`: Multi-label Nested NER with optional class-weighted
     Focal BCE loss to prevent dead neurons on rare Wojood classes.
   - `MultiTimescaleALIFQAHead`: Slow membrane potential acts as a differentiable Evidence
     Accumulator for Start/End logits; NoAns abstention logit is derived natively from the
     maximum sub-threshold/spike margin across the passage.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.snn.alif_layers import BidirectionalALIFLayer


def binary_focal_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: Optional[torch.Tensor] = None,
    focal_gamma: float = 0.0,
) -> torch.Tensor:
    """Elementwise FP32 binary cross-entropy with optional focal modulation."""
    logits_f = logits.float()
    targets_f = targets.float()
    bce = F.binary_cross_entropy_with_logits(
        logits_f, targets_f, pos_weight=pos_weight, reduction="none"
    )
    if focal_gamma <= 0.0:
        return bce
    probs = torch.sigmoid(logits_f)
    p_t = probs * targets_f + (1.0 - probs) * (1.0 - targets_f)
    modulating_factor = (1.0 - p_t).clamp(min=1e-6).pow(focal_gamma)
    return modulating_factor * bce


class MultiTimescaleALIFCore(nn.Module):
    """Shared Fast + Slow Bidirectional ALIF backbone with Cross-Scale Modulation & Fusion."""

    def __init__(
        self,
        input_dim: int,
        branch_hidden_dim: int = 192,
        fused_dim: int = 384,
        beta_fast_range: Tuple[float, float] = (0.2, 0.5),
        beta_slow_range: Tuple[float, float] = (0.8, 0.95),
        rho_fast: float = 0.75,
        rho_slow: float = 0.90,
        theta_0_init: float = 0.35,
        gamma_init: float = 0.25,
        static_threshold: bool = False,
        surrogate_type: str = "atan",
        surrogate_alpha: float = 2.0,
        chunk_size: int = 256,
        chunk_threshold: int = 1024,
        dropout: float = 0.1,
        spike_mode: str = "hard",
        readout_mode: str = "both",
        use_jit: bool = True,
        reset_mode: str = "subtractive_adapted",
        reset_eta: float = 1.0,
        reset_learnable: bool = False,
    ) -> None:
        super().__init__()
        if readout_mode not in ("both", "spikes_only"):
            raise ValueError(f"Unsupported readout_mode '{readout_mode}'. Use 'both' or 'spikes_only'.")
        self.input_dim = input_dim
        self.branch_hidden_dim = branch_hidden_dim
        self.fused_dim = fused_dim
        self.static_threshold = static_threshold
        self.spike_mode = str(spike_mode)
        self.readout_mode = str(readout_mode)
        self.reset_mode = str(reset_mode)
        self.reset_eta = float(reset_eta)
        self.reset_learnable = bool(reset_learnable)

        # 1. Fast Bidirectional ALIF branch (short inner entities / clitic boundaries)
        self.fast_branch = BidirectionalALIFLayer(
            input_size=input_dim,
            hidden_size=branch_hidden_dim,
            beta_init_range=beta_fast_range,
            rho_init=rho_fast,
            theta_0_init=theta_0_init,
            gamma_init=gamma_init,
            static_threshold=static_threshold,
            surrogate_type=surrogate_type,
            surrogate_alpha=surrogate_alpha,
            chunk_size=chunk_size,
            chunk_threshold=chunk_threshold,
            spike_mode=spike_mode,
            use_jit=use_jit,
            reset_mode=reset_mode,
            reset_eta=reset_eta,
            reset_learnable=reset_learnable,
        )

        # 2. Cross-Scale Modulation Gate: fast spikes -> modulatory current for slow branch
        self.cross_scale_gate = nn.Sequential(
            nn.Linear(2 * branch_hidden_dim, 2 * branch_hidden_dim),
            nn.Tanh(),
        )
        # Learnable gate scalar initialized small so training starts smoothly
        self.cross_scale_alpha = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

        # 3. Slow Bidirectional ALIF branch (outer nested entities / full QA spans)
        self.slow_branch = BidirectionalALIFLayer(
            input_size=input_dim,
            hidden_size=branch_hidden_dim,
            beta_init_range=beta_slow_range,
            rho_init=rho_slow,
            theta_0_init=theta_0_init,
            gamma_init=gamma_init,
            static_threshold=static_threshold,
            surrogate_type=surrogate_type,
            surrogate_alpha=surrogate_alpha,
            chunk_size=chunk_size,
            chunk_threshold=chunk_threshold,
            spike_mode=spike_mode,
            use_jit=use_jit,
            reset_mode=reset_mode,
            reset_eta=reset_eta,
            reset_learnable=reset_learnable,
        )

        # 4. Sub-Threshold Readout Fusion: [s_fast, U_fast, s_slow, U_slow] -> fused_dim
        # Each bidirectional tensor has width 2 * branch_hidden_dim -> 4 * (2 * H) = 8 * H
        concat_dim = 8 * branch_hidden_dim
        self.fusion_norm = nn.LayerNorm(concat_dim)
        self.fusion_proj = nn.Sequential(
            nn.Linear(concat_dim, fused_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(fused_dim),
        )

    def set_gamma_scale(self, scale: float) -> None:
        self.fast_branch.set_gamma_scale(scale)
        self.slow_branch.set_gamma_scale(scale)

    @staticmethod
    def _gather_bidirectional_endpoints(
        tensor_2h: torch.Tensor,
        orig_to_exp: list,
        orig_seq_len: int,
    ) -> torch.Tensor:
        """Direction-aware endpoint readout before fusion for expanded `[B, L_exp, 2H]` tensors:
        - Forward half `[0:H]` is sampled at `e - 1` (completion of forward pass over repeated token).
        - Backward half `[H:2H]` is sampled at `s` (completion of backward pass in original order).
        """
        bsz, _, two_h = tensor_2h.shape
        half_h = two_h // 2
        out = torch.zeros((bsz, orig_seq_len, two_h), dtype=tensor_2h.dtype, device=tensor_2h.device)
        for b, ranges in enumerate(orig_to_exp):
            for t, (s, e) in enumerate(ranges):
                if t >= orig_seq_len:
                    break
                out[b, t, :half_h] = tensor_2h[b, e - 1, :half_h]
                out[b, t, half_h:] = tensor_2h[b, s, half_h:]
        return out

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        stats_mask: Optional[torch.Tensor] = None,
        step_k: Optional[torch.Tensor] = None,
        time_norm_mode: str = "none",
        global_beta_power: Optional[float] = None,
        endpoint_orig_to_exp: Optional[list] = None,
        endpoint_orig_seq_len: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        # Fast branch
        fast_out = self.fast_branch(
            hidden_states,
            attention_mask=attention_mask,
            stats_mask=stats_mask,
            step_k=step_k,
            time_norm_mode=time_norm_mode,
            global_beta_power=global_beta_power,
        )
        s_fast = fast_out["spikes"]      # [B, N, 2H]
        u_fast = fast_out["membranes"]   # [B, N, 2H]

        # Cross-scale modulation from fast spikes into slow synaptic current
        mod_full = self.cross_scale_alpha.to(s_fast.dtype) * self.cross_scale_gate(s_fast)
        mod_fwd, mod_bwd = mod_full.chunk(2, dim=-1)  # Each [B, N, H]

        # Slow branch modulated by fast spikes (current_scale in D3 scales total projected + modulatory current)
        slow_out = self.slow_branch(
            hidden_states,
            modulatory_current_fwd=mod_fwd,
            modulatory_current_bwd=mod_bwd,
            attention_mask=attention_mask,
            stats_mask=stats_mask,
            step_k=step_k,
            time_norm_mode=time_norm_mode,
            global_beta_power=global_beta_power,
        )
        s_slow = slow_out["spikes"]      # [B, N, 2H]
        u_slow = slow_out["membranes"]   # [B, N, 2H]
        m_slow = slow_out["margins"]     # [B, N, 2H]

        # Optional direction-aware endpoint readout BEFORE fusion (forward at e-1, backward at s)
        if endpoint_orig_to_exp is not None and endpoint_orig_seq_len is not None:
            s_fast_r = self._gather_bidirectional_endpoints(s_fast, endpoint_orig_to_exp, int(endpoint_orig_seq_len))
            u_fast_r = self._gather_bidirectional_endpoints(u_fast, endpoint_orig_to_exp, int(endpoint_orig_seq_len))
            s_slow_r = self._gather_bidirectional_endpoints(s_slow, endpoint_orig_to_exp, int(endpoint_orig_seq_len))
            u_slow_r = self._gather_bidirectional_endpoints(u_slow, endpoint_orig_to_exp, int(endpoint_orig_seq_len))
        else:
            s_fast_r, u_fast_r, s_slow_r, u_slow_r = s_fast, u_fast, s_slow, u_slow

        # Guardrail §3.3: Fuse BOTH binary spikes and sub-threshold membrane potentials.
        # In `spikes_only` falsification mode, zero out continuous membranes while keeping exact param count.
        if self.readout_mode == "spikes_only":
            fused_in = torch.cat([s_fast_r, torch.zeros_like(u_fast_r), s_slow_r, torch.zeros_like(u_slow_r)], dim=-1)
        else:
            fused_in = torch.cat([s_fast_r, u_fast_r, s_slow_r, u_slow_r], dim=-1)  # [B, N_out, 8H]
        fused = self.fusion_proj(self.fusion_norm(fused_in))                        # [B, N_out, fused_dim]

        return {
            "fused": fused,
            "s_fast": s_fast,
            "u_fast": u_fast,
            "s_slow": s_slow,
            "u_slow": u_slow,
            "m_slow": m_slow,
            "fast_firing_rate": fast_out["firing_rate"],
            "slow_firing_rate": slow_out["firing_rate"],
            "fast_dead_neuron_pct": fast_out["dead_neuron_pct"],
            "slow_dead_neuron_pct": slow_out["dead_neuron_pct"],
            "fast_diagnostics": fast_out["diagnostics"],
            "slow_diagnostics": slow_out["diagnostics"],
            "m_fast": fast_out["margins"],
        }


def multiclass_focal_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    focal_gamma: float = 1.0,
    ignore_index: int = -100,
) -> torch.Tensor:
    """FP32 Multiclass Focal Cross-Entropy for Flat BIO NER (no binary pos_weight transfer).

    L_t = -(1 - p_t)^gamma * log(p_t) averaged over valid (targets != ignore_index) tokens.
    When focal_gamma == 0.0, reduces exactly to standard F.cross_entropy.
    """
    flat_logits = logits.float().view(-1, logits.size(-1))
    flat_targets = targets.long().view(-1)
    valid = flat_targets != ignore_index
    if not valid.any():
        return flat_logits.sum() * 0.0
    ce = F.cross_entropy(flat_logits[valid], flat_targets[valid], reduction="none")
    if focal_gamma > 0.0:
        pt = torch.exp(-ce).clamp(1e-7, 1.0)
        loss = ((1.0 - pt) ** float(focal_gamma)) * ce
        return loss.mean()
    return ce.mean()


class MultiTimescaleALIFNERHead(nn.Module):
    """Multi-Timescale ALIF Boundary Recovery Head for Wojood Flat & Nested NER."""

    def __init__(
        self,
        input_dim: int,
        num_labels: int,
        ner_mode: str = "nested",
        branch_hidden_dim: int = 192,
        fused_dim: int = 384,
        static_threshold: bool = False,
        surrogate_type: str = "atan",
        surrogate_alpha: float = 2.0,
        chunk_size: int = 256,
        dropout: float = 0.1,
        pos_weight: float = 2.0,
        focal_gamma: float = 1.0,
        spike_mode: str = "hard",
        readout_mode: str = "both",
        use_jit: bool = True,
        reset_mode: str = "subtractive_adapted",
        reset_eta: float = 1.0,
        reset_learnable: bool = False,
    ) -> None:
        super().__init__()
        self.ner_mode = ner_mode
        self.num_labels = num_labels
        self.focal_gamma = float(focal_gamma)

        self.core = MultiTimescaleALIFCore(
            input_dim=input_dim,
            branch_hidden_dim=branch_hidden_dim,
            fused_dim=fused_dim,
            static_threshold=static_threshold,
            surrogate_type=surrogate_type,
            surrogate_alpha=surrogate_alpha,
            chunk_size=chunk_size,
            dropout=dropout,
            spike_mode=spike_mode,
            readout_mode=readout_mode,
            use_jit=use_jit,
            reset_mode=reset_mode,
            reset_eta=reset_eta,
            reset_learnable=reset_learnable,
        )
        self.classifier = nn.Linear(fused_dim, num_labels)
        self.register_buffer(
            "pos_weight_tensor",
            torch.full((num_labels,), float(pos_weight), dtype=torch.float32),
            persistent=False,
        )

    def set_gamma_scale(self, scale: float) -> None:
        self.core.set_gamma_scale(scale)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        stats_mask: Optional[torch.Tensor] = None,
        step_k: Optional[torch.Tensor] = None,
        time_norm_mode: str = "none",
        global_beta_power: Optional[float] = None,
        endpoint_orig_to_exp: Optional[list] = None,
        endpoint_orig_seq_len: Optional[int] = None,
    ) -> Dict[str, Any]:
        core_out = self.core(
            hidden_states,
            attention_mask=attention_mask,
            stats_mask=stats_mask,
            step_k=step_k,
            time_norm_mode=time_norm_mode,
            global_beta_power=global_beta_power,
            endpoint_orig_to_exp=endpoint_orig_to_exp,
            endpoint_orig_seq_len=endpoint_orig_seq_len,
        )
        logits = self.classifier(core_out["fused"])

        loss = None
        if labels is not None:
            if self.ner_mode == "nested":
                pw = self.pos_weight_tensor.to(device=logits.device, dtype=torch.float32)
                elem_loss = binary_focal_loss_with_logits(
                    logits, labels, pos_weight=pw, focal_gamma=self.focal_gamma
                )
                if loss_mask is not None:
                    mask = loss_mask.float().unsqueeze(-1)
                    denom = mask.sum().clamp_min(1.0) * self.num_labels
                    loss = (elem_loss * mask).sum() / denom
                else:
                    loss = elem_loss.mean()
            else:
                loss = multiclass_focal_cross_entropy(
                    logits, labels, focal_gamma=self.focal_gamma, ignore_index=-100
                )

        return {
            "loss": loss,
            "logits": logits,
            "fast_firing_rate": core_out["fast_firing_rate"],
            "slow_firing_rate": core_out["slow_firing_rate"],
            "fast_dead_neuron_pct": core_out["fast_dead_neuron_pct"],
            "slow_dead_neuron_pct": core_out["slow_dead_neuron_pct"],
            "fast_diagnostics": core_out["fast_diagnostics"],
            "slow_diagnostics": core_out["slow_diagnostics"],
        }


class MultiTimescaleALIFQAHead(nn.Module):
    """Multi-Timescale ALIF Head for Extractive QA (ArabicaQA & TyDi QA Arabic).

    - Uses the fused representation + slow membrane potential as a differentiable
      Evidence Accumulator for Start/End span logits.
    - Derives the NoAns (unanswerable) abstention logit natively from the maximum
      slow sub-threshold/spike margin `max_t(U_slow_t - theta_slow_t)` across the passage:
      if no span accumulates enough evidence to cross threshold, the head abstains.
    """

    def __init__(
        self,
        input_dim: int,
        branch_hidden_dim: int = 192,
        fused_dim: int = 384,
        static_threshold: bool = False,
        surrogate_type: str = "atan",
        surrogate_alpha: float = 2.0,
        chunk_size: int = 256,
        dropout: float = 0.1,
        no_ans_loss_weight: float = 1.0,
        no_ans_pos_weight: float = 1.0,
        use_jit: bool = True,
        spike_mode: str = "hard",
        readout_mode: str = "both",
    ) -> None:
        super().__init__()
        self.no_ans_loss_weight = float(no_ans_loss_weight)

        self.core = MultiTimescaleALIFCore(
            input_dim=input_dim,
            branch_hidden_dim=branch_hidden_dim,
            fused_dim=fused_dim,
            static_threshold=static_threshold,
            surrogate_type=surrogate_type,
            surrogate_alpha=surrogate_alpha,
            chunk_size=chunk_size,
            dropout=dropout,
            use_jit=use_jit,
            spike_mode=spike_mode,
            readout_mode=readout_mode,
        )
        # Span evidence accumulator over fused + slow membrane readout
        self.qa_outputs = nn.Linear(fused_dim, 2)

        # Native NoAns abstention head from max passage margin + CLS fused state
        no_ans_in = 2 * branch_hidden_dim + fused_dim
        self.no_ans_head = nn.Sequential(
            nn.LayerNorm(no_ans_in),
            nn.Dropout(dropout),
            nn.Linear(no_ans_in, 1),
        )
        self.register_buffer(
            "no_ans_pos_weight_tensor",
            torch.tensor([float(no_ans_pos_weight)], dtype=torch.float32),
            persistent=False,
        )

    def set_gamma_scale(self, scale: float) -> None:
        self.core.set_gamma_scale(scale)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        start_positions: Optional[torch.Tensor] = None,
        end_positions: Optional[torch.Tensor] = None,
        is_impossible: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        core_out = self.core(hidden_states, attention_mask=attention_mask)
        fused = core_out["fused"]      # [B, N, fused_dim]
        m_slow = core_out["m_slow"]    # [B, N, 2H]

        span_logits = self.qa_outputs(fused)
        start_logits, end_logits = span_logits.split(1, dim=-1)
        start_logits = start_logits.squeeze(-1)  # [B, N]
        end_logits = end_logits.squeeze(-1)      # [B, N]

        # Max-pool slow spike/sub-threshold margin across valid passage tokens
        if attention_mask is not None:
            masked_margin = m_slow.float().masked_fill(attention_mask.unsqueeze(-1) == 0, -1e4)
            max_margin = masked_margin.max(dim=1).values.to(fused.dtype)  # [B, 2H]
        else:
            max_margin = m_slow.max(dim=1).values  # [B, 2H]

        cls_fused = fused[:, 0, :]  # [B, fused_dim]
        no_ans_logit = self.no_ans_head(torch.cat([max_margin, cls_fused], dim=-1)).squeeze(-1)

        loss = None
        span_loss = None
        no_ans_loss = None

        if start_positions is not None and end_positions is not None:
            seq_len = start_logits.size(1)
            s_pos = start_positions.clamp(0, seq_len - 1)
            e_pos = end_positions.clamp(0, seq_len - 1)
            s_for_loss = start_logits.float()
            e_for_loss = end_logits.float()
            if attention_mask is not None:
                valid_ce = attention_mask.bool().clone()
                valid_ce[:, 0] = True
                s_for_loss = s_for_loss.masked_fill(~valid_ce, -1e4)
                e_for_loss = e_for_loss.masked_fill(~valid_ce, -1e4)
            start_loss = F.cross_entropy(s_for_loss, s_pos)
            end_loss = F.cross_entropy(e_for_loss, e_pos)
            span_loss = 0.5 * (start_loss + end_loss)
            loss = span_loss

            if is_impossible is not None:
                no_ans_loss = F.binary_cross_entropy_with_logits(
                    no_ans_logit.float(),
                    is_impossible.float(),
                    pos_weight=self.no_ans_pos_weight_tensor.to(
                        device=no_ans_logit.device, dtype=torch.float32
                    ),
                )
                loss = span_loss + self.no_ans_loss_weight * no_ans_loss

        return {
            "loss": loss,
            "span_loss": span_loss,
            "no_ans_loss": no_ans_loss,
            "start_logits": start_logits,
            "end_logits": end_logits,
            "no_ans_logit": no_ans_logit,
            "fast_firing_rate": core_out["fast_firing_rate"],
            "slow_firing_rate": core_out["slow_firing_rate"],
            "fast_dead_neuron_pct": core_out["fast_dead_neuron_pct"],
            "slow_dead_neuron_pct": core_out["slow_dead_neuron_pct"],
            "fast_diagnostics": core_out["fast_diagnostics"],
            "slow_diagnostics": core_out["slow_diagnostics"],
        }
