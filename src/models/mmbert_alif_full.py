"""Stage 4 Unified End-to-End Model: mmBERT + Mid-Network Router + Multi-Timescale Head.

Combines Stage 3's Mid-Network Token Router (with RoPE-aware Residual Bypass)
and Stage 2's Top-Level Multi-Timescale ALIF Boundary Recovery Head under one
clean factory supporting all 5 thesis ablation variants (plus the data-driven
Bi-LIF + Multi-ALIF hybrid discovered in Stages 2-3):

1. `dense_linear`:      router=none,     head=linear     (Stage 1 baseline)
2. `topk_mlp_router`:   router=topk_mlp, head=linear     (Continuous router control)
3. `dense_dual_gru`:    router=none,     head=dual_gru   (Continuous head control)
4. `lif_static_full`:   router=bi_lif,   head=multi_lif  (Static-threshold gamma=0 ablation)
5. `alif_full`:         router=bi_alif,  head=multi_alif (Proposed full Bi-ALIF + Multi-ALIF)
6. `hybrid_bilif_alif`: router=bi_lif,   head=multi_alif (Hybrid Bi-LIF router + Multi-ALIF head)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from src.models.heads.control_heads import build_stage2_ner_head, build_stage2_qa_head
from src.models.mmbert_baseline import (
    TinyModernBertBackbone,
    enable_gradient_checkpointing_safe,
    freeze_embedding_table,
    inspect_mmbert_architecture,
    load_mmbert_backbone,
)
from src.models.snn.routed_mmbert import RoutedMmBertEncoder, RoutedMmBertTaskModel
from src.train_stage3 import _LinearNERHeadAdapter, _LinearQAHeadAdapter


@dataclass(frozen=True)
class VariantSpec:
    name: str
    router_type: str
    head_type: str
    description: str


STAGE4_VARIANTS: Dict[str, VariantSpec] = {
    "dense_linear": VariantSpec(
        name="dense_linear",
        router_type="none",
        head_type="linear",
        description="Dense mmBERT-base baseline with linear task head",
    ),
    "topk_mlp_router": VariantSpec(
        name="topk_mlp_router",
        router_type="topk_mlp",
        head_type="linear",
        description="Parameter-matched continuous Top-k MLP router + linear head",
    ),
    "dense_dual_gru": VariantSpec(
        name="dense_dual_gru",
        router_type="none",
        head_type="dual_gru",
        description="Dense mmBERT-base + parameter-matched Dual-GRU boundary head",
    ),
    "lif_static_full": VariantSpec(
        name="lif_static_full",
        router_type="bi_lif",
        head_type="multi_lif",
        description="Static-threshold Bi-LIF router + Multi-LIF head (gamma=0 frozen)",
    ),
    "alif_full": VariantSpec(
        name="alif_full",
        router_type="bi_alif",
        head_type="multi_alif",
        description="Proposed end-to-end Bi-ALIF router + Multi-Timescale ALIF head",
    ),
    "hybrid_bilif_alif": VariantSpec(
        name="hybrid_bilif_alif",
        router_type="bi_lif",
        head_type="multi_alif",
        description="Hybrid Bi-LIF span-preserving router + Multi-Timescale ALIF head",
    ),
}


def get_variant_spec(variant: str) -> VariantSpec:
    if variant not in STAGE4_VARIANTS:
        raise ValueError(f"Unknown Stage 4 variant '{variant}'. Choose from {list(STAGE4_VARIANTS.keys())}.")
    return STAGE4_VARIANTS[variant]


class MmBertAlifFullModel(RoutedMmBertTaskModel):
    """Unified Stage 4 model exposing variant metadata and interpretability trace extraction."""

    def __init__(
        self,
        encoder: RoutedMmBertEncoder,
        task_head: nn.Module,
        task: str,
        variant_spec: VariantSpec,
    ) -> None:
        super().__init__(
            routed_encoder=encoder,
            head=task_head,
            task_type="ner" if task == "wojood_ner" else "qa",
        )
        self.variant_spec = variant_spec
        self.variant_name = variant_spec.name

    @property
    def encoder(self) -> RoutedMmBertEncoder:
        return self.backbone

    @property
    def task_head(self) -> nn.Module:
        return self.head

    @torch.no_grad()
    def extract_interpretability_traces(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        protected_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Run a forward pass and collect router keep scores/masks + fast/slow ALIF traces.

        Designed for Thesis Plot 2 (Arabic Spike-Activation Heatmap).
        """
        self.eval()
        enc_out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            protected_mask=protected_mask,
        )
        hidden = enc_out.last_hidden_state
        r_out = enc_out.router_outputs or {}

        keep_rate_t = r_out.get("empirical_keep_rate", r_out.get("keep_rate"))
        adj_rate_t = r_out.get("adjacency_rate", r_out.get("token_adjacency_rate"))
        traces: Dict[str, Any] = {
            "variant": self.variant_name,
            "router_type": self.variant_spec.router_type,
            "head_type": self.variant_spec.head_type,
            "keep_mask": r_out.get("keep_mask"),
            "keep_scores": r_out.get("scores", r_out.get("keep_scores")),
            "keep_rate": float(keep_rate_t.item()) if keep_rate_t is not None else 1.0,
            "token_adjacency_rate": float(adj_rate_t.item()) if adj_rate_t is not None else 1.0,
        }

        # Extract Fast vs. Slow ALIF spike & membrane traces if the head has a multi-timescale core
        head_core = getattr(self.head, "core", None)
        if head_core is not None and hasattr(head_core, "fast_branch") and hasattr(head_core, "slow_branch"):
            core_out = head_core(hidden, attention_mask=attention_mask)
            if "s_fast" in core_out:
                traces["fast_spike_activity"] = core_out["s_fast"].float().mean(dim=-1).cpu()
            if "s_slow" in core_out:
                traces["slow_spike_activity"] = core_out["s_slow"].float().mean(dim=-1).cpu()
            if "u_fast" in core_out:
                traces["fast_membrane_norm"] = core_out["u_fast"].float().norm(dim=-1).cpu()
            elif "h_fast" in core_out:
                traces["fast_membrane_norm"] = core_out["h_fast"].float().norm(dim=-1).cpu()
            if "u_slow" in core_out:
                traces["slow_membrane_norm"] = core_out["u_slow"].float().norm(dim=-1).cpu()
            elif "h_slow" in core_out:
                traces["slow_membrane_norm"] = core_out["h_slow"].float().norm(dim=-1).cpu()
        else:
            traces["hidden_norm"] = hidden.float().norm(dim=-1).cpu()

        return traces

    def parameter_summary(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        router_params = (
            sum(p.numel() for p in self.encoder.router.parameters() if p.requires_grad)
            if self.encoder.router is not None
            else 0
        )
        head_params = sum(p.numel() for p in self.task_head.parameters() if p.requires_grad)
        return {
            "total_params": int(total),
            "trainable_params": int(trainable),
            "frozen_params": int(total - trainable),
            "router_trainable_params": int(router_params),
            "head_trainable_params": int(head_params),
        }


def build_stage4_model(
    variant: str,
    task: str,
    num_labels: int = 42,
    ner_mode: str = "nested",
    model_name_or_path: str = "jhu-clsp/mmbert-base",
    attn_implementation: str = "sdpa",
    freeze_embeddings: bool = True,
    gradient_checkpointing: bool = True,
    split_layer: int = 11,
    router_hidden_dim: int = 128,
    snn_hidden_dim: int = 128,
    target_tau: float = 0.6,
    lambda_rate: float = 0.5,
    routing_mode: str = "packed",
    upper_local_mask_mode: str = "distance_based",
    dropout: float = 0.1,
    pos_weight: float = 2.0,
    no_ans_loss_weight: float = 1.0,
    no_ans_pos_weight: float = 1.0,
    tiny_dummy_model: bool = False,
    backbone: Optional[nn.Module] = None,
) -> MmBertAlifFullModel:
    """Build any of the 5 (+1 hybrid) Stage 4 ablation variants with T4 guardrails."""
    spec = get_variant_spec(variant)

    if backbone is None:
        if tiny_dummy_model:
            backbone = TinyModernBertBackbone(vocab_size=2048, hidden_size=128, num_hidden_layers=4)
            if freeze_embeddings:
                freeze_embedding_table(backbone)
            if gradient_checkpointing:
                enable_gradient_checkpointing_safe(backbone, embeddings_frozen=freeze_embeddings)
        else:
            backbone, _ = load_mmbert_backbone(
                model_name_or_path=model_name_or_path,
                attn_implementation=attn_implementation,
                freeze_embeddings=freeze_embeddings,
                gradient_checkpointing=gradient_checkpointing,
            )

    arch_info = inspect_mmbert_architecture(backbone)
    effective_split = min(split_layer, max(1, arch_info["num_layers"] // 2)) if tiny_dummy_model else split_layer
    effective_router_dim = min(router_hidden_dim, 32) if tiny_dummy_model else router_hidden_dim
    effective_snn_dim = min(snn_hidden_dim, 32) if tiny_dummy_model else snn_hidden_dim

    encoder = RoutedMmBertEncoder(
        backbone=backbone,
        router_type=spec.router_type,
        split_layer=effective_split,
        router_hidden_dim=effective_router_dim,
        target_tau=target_tau,
        lambda_rate=lambda_rate,
        routing_mode=routing_mode,
        upper_local_mask_mode=upper_local_mask_mode,
    )

    hidden_size = arch_info["hidden_size"]
    if task == "wojood_ner":
        if spec.head_type == "linear":
            task_head: nn.Module = _LinearNERHeadAdapter(
                hidden_size=hidden_size,
                num_labels=num_labels,
                ner_mode=ner_mode,
                dropout=dropout,
                pos_weight=pos_weight,
            )
        else:
            task_head, _ = build_stage2_ner_head(
                head_type=spec.head_type,
                input_dim=hidden_size,
                num_labels=num_labels,
                branch_hidden_dim=effective_snn_dim,
                fused_dim=effective_snn_dim * 2,
                ner_mode=ner_mode,
                dropout=dropout,
                pos_weight=pos_weight,
            )
    else:
        if spec.head_type == "linear":
            task_head = _LinearQAHeadAdapter(
                hidden_size=hidden_size,
                dropout=dropout,
                no_ans_loss_weight=no_ans_loss_weight,
                no_ans_pos_weight=no_ans_pos_weight,
            )
        else:
            task_head, _ = build_stage2_qa_head(
                head_type=spec.head_type,
                input_dim=hidden_size,
                branch_hidden_dim=effective_snn_dim,
                fused_dim=effective_snn_dim * 2,
                dropout=dropout,
                no_ans_loss_weight=no_ans_loss_weight,
                no_ans_pos_weight=no_ans_pos_weight,
            )

    return MmBertAlifFullModel(
        encoder=encoder,
        task_head=task_head,
        task=task,
        variant_spec=spec,
    )
