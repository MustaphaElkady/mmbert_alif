"""RoPE-Safe Mid-Network Routed mmBERT Encoder with Residual Bypass (Stage 3).

Splits `jhu-clsp/mmbert-base` (or `TinyModernBertBackbone`) at `split_layer = 11`:
1. Lower layers `0 .. split_layer - 1`: Full sequence `[B, N, D]`.
2. Mid-network router (`BiALIFTokenRouter`, static `Bi-LIF`, or `TopKMLPRouter`):
   Selects `M = ceil(tau * N)` tokens (preserving all `protected_mask` tokens such as
   `[CLS]`, `[SEP]`, and QA question tokens) in ascending temporal order.
3. Upper layers `split_layer .. num_layers - 1`:
   - Processes ONLY the compact packed tensor `[B, M, D]`.
   - **RoPE Position Preservation (Guardrail §1.3):** Passes original `packed_pos_ids = position_ids[:, idx]`
     into `rotary_emb` and upper layers so relative RoPE distances remain exact!
   - **Sliding-Window Consistency (Guardrail §1.3):** Recomputes the 4D local sliding-window
     mask directly from exact original distances `|pos_i - pos_j| <= local_attention // 2`
     (with diagonal always unmasked to prevent NaN softmax), or uses `"anchor_global"` mode.
4. Residual Bypass Scatter-Merge:
   - Unselected tokens (`m_i == 0`) pass through `ResidualBypassModule(H_mid)`.
   - Selected tokens (`m_i == 1`) are scaled by STE gate `m_ste` and scattered back into
     their exact original indices `[B, N, D]`, followed by `final_norm`.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from src.models.snn.bialif_router import BiALIFTokenRouter, ResidualBypassModule
from src.models.snn.continuous_router import BiGRURouter, TopKMLPRouter, assert_router_param_parity


def build_position_aware_4d_masks(
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    local_window: int,
    dtype: torch.dtype,
    upper_local_mask_mode: str = "distance_based",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build 4D additive `(full_mask, sliding_mask)` of shape `[B, 1, L, L]` from exact `position_ids`.

    - `0.0` means attend; `torch.finfo(dtype).min` means mask out.
    - In `"distance_based"` mode, token `i` attends to token `j` iff
      `|position_ids[i] - position_ids[j]| <= local_window // 2` AND `attention_mask[j] == 1`
      (diagonal `i == j` is always unmasked to prevent NaN softmax on padding rows).
    - In `"anchor_global"` mode, upper packed tokens attend globally to all surviving anchors.
    """
    bsz, seq_len = attention_mask.shape
    device = attention_mask.device
    min_val = torch.finfo(dtype).min

    # Key padding mask: [B, 1, 1, L]
    key_valid = attention_mask.bool().view(bsz, 1, 1, seq_len)
    eye = torch.eye(seq_len, dtype=torch.bool, device=device).view(1, 1, seq_len, seq_len)

    full_allowed = key_valid.expand(bsz, 1, seq_len, seq_len) | eye
    full_mask = torch.where(full_allowed, torch.zeros(1, dtype=dtype, device=device), torch.tensor(min_val, dtype=dtype, device=device))

    if upper_local_mask_mode == "anchor_global" or local_window <= 0:
        return full_mask, full_mask

    # Exact RoPE-consistent distance window: |pos_i - pos_j| <= local_window // 2
    half_win = max(1, local_window // 2)
    pos_i = position_ids.unsqueeze(2)  # [B, L, 1]
    pos_j = position_ids.unsqueeze(1)  # [B, 1, L]
    in_window = (pos_i - pos_j).abs() <= half_win  # [B, L, L]
    sliding_allowed = (in_window.unsqueeze(1) & key_valid) | eye
    sliding_mask = torch.where(
        sliding_allowed,
        torch.zeros(1, dtype=dtype, device=device),
        torch.tensor(min_val, dtype=dtype, device=device),
    )
    return full_mask, sliding_mask


def _compute_rotary_embeddings(
    backbone: nn.Module,
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
) -> Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]]:
    """Compute `(cos, sin)` rotary embeddings for `full_attention` and `sliding_attention`."""
    rotary_emb = getattr(backbone, "rotary_emb", None)
    if rotary_emb is None:
        return None

    sig = inspect.signature(rotary_emb.forward)
    params = set(sig.parameters.keys())
    if "layer_type" in params:
        return {
            "full_attention": rotary_emb(hidden_states, position_ids=position_ids, layer_type="full_attention"),
            "sliding_attention": rotary_emb(hidden_states, position_ids=position_ids, layer_type="sliding_attention"),
        }
    cos_sin = rotary_emb(hidden_states, position_ids=position_ids)
    return {"full_attention": cos_sin, "sliding_attention": cos_sin}


def _run_encoder_layer(
    layer: nn.Module,
    layer_idx: int,
    hidden_states: torch.Tensor,
    attention_mask_2d: torch.Tensor,
    full_mask_4d: torch.Tensor,
    sliding_mask_4d: torch.Tensor,
    position_ids: torch.Tensor,
    pos_emb_map: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]],
    global_every_n: int,
    use_grad_ckpt: bool,
) -> torch.Tensor:
    """Version-safe forward call for both Hugging Face `ModernBertLayer` and `TinyModernBertLayer`."""
    sig = inspect.signature(layer.forward)
    params = set(sig.parameters.keys())

    # TinyModernBertLayer path (offline unit tests)
    if "key_padding_mask" in params:
        kpm = attention_mask_2d == 0
        if use_grad_ckpt and layer.training:
            return torch_checkpoint(layer, hidden_states, kpm, use_reentrant=False)
        return layer(hidden_states, key_padding_mask=kpm)

    # Hugging Face ModernBertLayer path (transformers 4.48 - 5.x)
    attn_type = getattr(layer, "attention_type", None)
    if attn_type is None:
        attn_type = "full_attention" if (layer_idx % max(1, global_every_n) == 0) else "sliding_attention"

    layer_mask = full_mask_4d if attn_type == "full_attention" else sliding_mask_4d
    kwargs: Dict[str, Any] = {}
    if "attention_mask" in params:
        kwargs["attention_mask"] = layer_mask
    if "sliding_window_mask" in params:
        kwargs["sliding_window_mask"] = sliding_mask_4d
    if "position_ids" in params:
        kwargs["position_ids"] = position_ids
    if "position_embeddings" in params and pos_emb_map is not None:
        kwargs["position_embeddings"] = pos_emb_map[attn_type]

    if use_grad_ckpt and layer.training:
        def _fn(h: torch.Tensor) -> torch.Tensor:
            out = layer(h, **kwargs)
            return out[0] if isinstance(out, tuple) else out

        return torch_checkpoint(_fn, hidden_states, use_reentrant=False)

    out = layer(hidden_states, **kwargs)
    return out[0] if isinstance(out, tuple) else out


class RoutedMmBertEncoder(nn.Module):
    """Wraps `mmbert-base` (or `TinyModernBertBackbone`) with mid-network token routing + Residual Bypass."""

    def __init__(
        self,
        backbone: nn.Module,
        router_type: str = "bi_alif",
        split_layer: int = 11,
        router_hidden_dim: int = 128,
        target_tau: float = 0.6,
        lambda_rate: float = 0.5,
        surrogate_type: str = "atan",
        surrogate_alpha: float = 2.0,
        chunk_size: int = 64,
        chunk_overlap: int = 16,
        routing_mode: str = "packed",
        upper_local_mask_mode: str = "distance_based",
        spike_mode: str = "hard",
        readout_mode: str = "both",
        use_jit: bool = True,
    ) -> None:
        super().__init__()
        if router_type not in ("none", "bi_alif", "bi_lif", "topk_mlp", "bi_gru"):
            raise ValueError(f"Unsupported router_type '{router_type}'.")

        self.backbone = backbone
        self.config = backbone.config
        self.router_type = router_type
        self.routing_mode = routing_mode
        self.upper_local_mask_mode = upper_local_mask_mode

        layers = getattr(backbone, "layers", None)
        if layers is None:
            raise ValueError(f"Backbone {backbone.__class__.__name__} does not expose `.layers`.")

        num_layers = len(layers)
        # Clamp split_layer safely for tiny test backbones (e.g. 2 layers -> split at 1)
        self.split_layer = max(1, min(int(split_layer), num_layers - 1)) if num_layers > 1 else 0
        hidden_size = int(backbone.config.hidden_size)

        self.router: Optional[nn.Module] = None
        self.residual_bypass: Optional[nn.Module] = None
        self.router_info: Dict[str, Any] = {"router_type": router_type, "split_layer": self.split_layer}

        if router_type == "bi_alif":
            self.router = BiALIFTokenRouter(
                hidden_size=hidden_size,
                router_hidden_dim=router_hidden_dim,
                static_threshold=False,
                surrogate_type=surrogate_type,
                surrogate_alpha=surrogate_alpha,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                target_tau=target_tau,
                lambda_rate=lambda_rate,
                spike_mode=spike_mode,
                readout_mode=readout_mode,
                use_jit=use_jit,
            )
            self.residual_bypass = ResidualBypassModule(hidden_size)
        elif router_type == "bi_lif":
            self.router = BiALIFTokenRouter(
                hidden_size=hidden_size,
                router_hidden_dim=router_hidden_dim,
                static_threshold=True,
                surrogate_type=surrogate_type,
                surrogate_alpha=surrogate_alpha,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                target_tau=target_tau,
                lambda_rate=lambda_rate,
                spike_mode=spike_mode,
                readout_mode=readout_mode,
                use_jit=use_jit,
            )
            self.residual_bypass = ResidualBypassModule(hidden_size)
        elif router_type == "topk_mlp":
            ref_alif = BiALIFTokenRouter(
                hidden_size=hidden_size,
                router_hidden_dim=router_hidden_dim,
                static_threshold=False,
                use_jit=False,
            )
            self.router = TopKMLPRouter(
                hidden_size=hidden_size,
                ref_router_hidden_dim=router_hidden_dim,
                target_tau=target_tau,
                lambda_rate=lambda_rate,
            )
            parity = assert_router_param_parity(ref_alif, self.router, tol=0.05 if hidden_size < 256 else 0.02)
            self.router_info.update(parity)
            self.residual_bypass = ResidualBypassModule(hidden_size)
        elif router_type == "bi_gru":
            ref_alif = BiALIFTokenRouter(
                hidden_size=hidden_size,
                router_hidden_dim=router_hidden_dim,
                static_threshold=False,
                use_jit=False,
            )
            self.router = BiGRURouter(
                hidden_size=hidden_size,
                ref_router_hidden_dim=router_hidden_dim,
                target_tau=target_tau,
                lambda_rate=lambda_rate,
            )
            parity = assert_router_param_parity(ref_alif, self.router, tol=0.05 if hidden_size < 256 else 0.02)
            self.router_info.update(parity)
            self.residual_bypass = ResidualBypassModule(hidden_size)

        # Diagnostics exposed for unit tests and profiling
        self.last_upper_position_ids: Optional[torch.Tensor] = None
        self.last_upper_seq_len: int = 0

    def set_gamma_scale(self, scale: float) -> None:
        if self.router is not None and hasattr(self.router, "set_gamma_scale"):
            self.router.set_gamma_scale(scale)

    def set_rate_loss_scale(self, scale: float) -> None:
        if self.router is not None and hasattr(self.router, "set_rate_loss_scale"):
            self.router.set_rate_loss_scale(scale)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        protected_mask: Optional[torch.Tensor] = None,
        target_tau: Optional[float] = None,
        routing_mode: Optional[str] = None,
    ) -> SimpleNamespace:
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        if attention_mask is None:
            attention_mask = torch.ones((bsz, seq_len), dtype=torch.long, device=device)

        # Unrouted dense baseline path (`router_type == "none"`)
        if self.router is None:
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            self.last_upper_position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, seq_len)
            self.last_upper_seq_len = seq_len
            return SimpleNamespace(
                last_hidden_state=out.last_hidden_state,
                router_outputs=None,
            )

        # 1. Embeddings + Lower layers (0 .. split_layer - 1) on full [B, N, D]
        # When lower backbone layers are frozen (plug-and-play router distillation),
        # skip autograd graph through lower layers to halve training time & VRAM.
        lower_requires_grad = any(p.requires_grad for p in self.backbone.embeddings.parameters()) or any(
            p.requires_grad for idx_l in range(self.split_layer) for p in self.backbone.layers[idx_l].parameters()
        )
        with torch.set_grad_enabled(torch.is_grad_enabled() and lower_requires_grad):
            hidden_states = self.backbone.embeddings(input_ids)  # [B, N, D]
            position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, seq_len)

            local_window = int(getattr(self.config, "local_attention", 128) or 128)
            global_every_n = int(getattr(self.config, "global_attn_every_n_layers", 3) or 3)
            use_grad_ckpt = bool(getattr(self.backbone, "gradient_checkpointing", False)) or bool(
                getattr(self.backbone, "is_gradient_checkpointing", False)
            )

            full_mask_4d, sliding_mask_4d = build_position_aware_4d_masks(
                attention_mask=attention_mask,
                position_ids=position_ids,
                local_window=local_window,
                dtype=hidden_states.dtype,
                upper_local_mask_mode="distance_based",
            )
            lower_pos_emb = _compute_rotary_embeddings(self.backbone, hidden_states, position_ids)

            for layer_idx in range(self.split_layer):
                hidden_states = _run_encoder_layer(
                    layer=self.backbone.layers[layer_idx],
                    layer_idx=layer_idx,
                    hidden_states=hidden_states,
                    attention_mask_2d=attention_mask,
                    full_mask_4d=full_mask_4d,
                    sliding_mask_4d=sliding_mask_4d,
                    position_ids=position_ids,
                    pos_emb_map=lower_pos_emb,
                    global_every_n=global_every_n,
                    use_grad_ckpt=use_grad_ckpt and lower_requires_grad,
                )

        h_mid = hidden_states  # [B, N, D]

        # 3. Mid-Network Token Routing
        mode = routing_mode or self.routing_mode
        router_out = self.router(
            h_mid,
            attention_mask=attention_mask,
            protected_mask=protected_mask,
            target_tau=target_tau,
            routing_mode=mode,
        )

        bypass_out = self.residual_bypass(h_mid)  # [B, N, D]

        if mode == "soft_mask" or router_out["selected_indices"] is None:
            # Debug soft-mask mode: run upper layers on full [B, N, D]
            upper_h = h_mid
            self.last_upper_position_ids = position_ids
            self.last_upper_seq_len = seq_len
            for layer_idx in range(self.split_layer, len(self.backbone.layers)):
                upper_h = _run_encoder_layer(
                    layer=self.backbone.layers[layer_idx],
                    layer_idx=layer_idx,
                    hidden_states=upper_h,
                    attention_mask_2d=attention_mask,
                    full_mask_4d=full_mask_4d,
                    sliding_mask_4d=sliding_mask_4d,
                    position_ids=position_ids,
                    pos_emb_map=lower_pos_emb,
                    global_every_n=global_every_n,
                    use_grad_ckpt=use_grad_ckpt,
                )
            gate = router_out["soft_ste_mask"].to(upper_h.dtype).unsqueeze(-1)
            merged = gate * upper_h + (1.0 - gate) * bypass_out
        else:
            # 4. TRUE PACKED GATHERING with EXACT ORIGINAL RoPE position_ids[:, idx]
            idx = router_out["selected_indices"]          # [B, M] sorted ascending
            sel_ste = router_out["selected_ste_weights"]  # [B, M]
            packed_len = idx.size(1)

            gather_idx = idx.unsqueeze(-1).expand(-1, -1, h_mid.size(-1))
            packed_h = torch.gather(h_mid, dim=1, index=gather_idx)               # [B, M, D]
            # Apply STE gate BEFORE upper layers (1.0 in forward -> bit-exact; sends full
            # self-attention importance gradients back to the router through Layers 12..22!)
            packed_h = packed_h * sel_ste.to(packed_h.dtype).unsqueeze(-1)
            packed_pos_ids = torch.gather(position_ids, dim=1, index=idx)         # [B, M]
            packed_active = router_out.get("packed_active_mask")
            if packed_active is not None:
                packed_attn_mask = packed_active.long()                           # [B, M] strict B_i mask
            else:
                packed_attn_mask = torch.gather(attention_mask, dim=1, index=idx) # [B, M]

            self.last_upper_position_ids = packed_pos_ids
            self.last_upper_seq_len = packed_len

            upper_full_4d, upper_sliding_4d = build_position_aware_4d_masks(
                attention_mask=packed_attn_mask,
                position_ids=packed_pos_ids,
                local_window=local_window,
                dtype=packed_h.dtype,
                upper_local_mask_mode=self.upper_local_mask_mode,
            )
            upper_pos_emb = _compute_rotary_embeddings(self.backbone, packed_h, packed_pos_ids)

            for layer_idx in range(self.split_layer, len(self.backbone.layers)):
                packed_h = _run_encoder_layer(
                    layer=self.backbone.layers[layer_idx],
                    layer_idx=layer_idx,
                    hidden_states=packed_h,
                    attention_mask_2d=packed_attn_mask,
                    full_mask_4d=upper_full_4d,
                    sliding_mask_4d=upper_sliding_4d,
                    position_ids=packed_pos_ids,
                    pos_emb_map=upper_pos_emb,
                    global_every_n=global_every_n,
                    use_grad_ckpt=use_grad_ckpt,
                )

            # 5. Residual Bypass Scatter-Merge back into exact original [B, N, D] positions
            packed_scaled = packed_h * sel_ste.to(packed_h.dtype).unsqueeze(-1)
            # Zero out selected slots in bypass_out and scatter-add packed_scaled (differentiable!)
            keep_mask_3d = router_out["keep_mask"].to(bypass_out.dtype).unsqueeze(-1)
            merged = bypass_out * (1.0 - keep_mask_3d)
            merged = merged.scatter_add(1, gather_idx, packed_scaled.to(merged.dtype))

        final_hidden = self.backbone.final_norm(merged)
        return SimpleNamespace(
            last_hidden_state=final_hidden,
            router_outputs=router_out,
        )


class RoutedMmBertTaskModel(nn.Module):
    """Pairs `RoutedMmBertEncoder` with any Stage 1 or Stage 2 NER/QA head + rate budget loss."""

    def __init__(self, routed_encoder: RoutedMmBertEncoder, head: nn.Module, task_type: str) -> None:
        super().__init__()
        self.backbone = routed_encoder
        self.head = head
        self.task_type = task_type

    def set_gamma_scale(self, scale: float) -> None:
        self.backbone.set_gamma_scale(scale)
        if hasattr(self.head, "set_gamma_scale"):
            self.head.set_gamma_scale(scale)

    def set_rate_loss_scale(self, scale: float) -> None:
        self.backbone.set_rate_loss_scale(scale)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        protected_mask: Optional[torch.Tensor] = None,
        target_tau: Optional[float] = None,
        routing_mode: Optional[str] = None,
        **head_kwargs: Any,
    ) -> Dict[str, Any]:
        enc_out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            protected_mask=protected_mask,
            target_tau=target_tau,
            routing_mode=routing_mode,
        )
        hidden_states = enc_out.last_hidden_state
        router_out = enc_out.router_outputs

        head_out = self.head(hidden_states=hidden_states, attention_mask=attention_mask, **head_kwargs)
        head_out["last_hidden_state"] = hidden_states

        if router_out is not None:
            head_out["keep_rate"] = router_out["empirical_keep_rate"]
            head_out["soft_keep_rate"] = router_out["soft_keep_rate"]
            head_out["token_adjacency_rate"] = router_out["adjacency_rate"]
            head_out["rate_loss"] = router_out["rate_loss"]
            head_out["router_firing_rate"] = router_out["router_firing_rate"]
            head_out["router_dead_neuron_pct"] = router_out["router_dead_neuron_pct"]
            if head_out.get("loss") is not None:
                head_out["task_loss"] = head_out["loss"]
                head_out["loss"] = head_out["loss"] + router_out["rate_loss"]

        return head_out
