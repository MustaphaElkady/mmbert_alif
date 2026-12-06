"""Baseline mmBERT models and dynamic architecture utilities for Stage 1."""

from src.models.mmbert_baseline import (
    ALLOWED_T4_ATTN_IMPLS,
    TinyModernBertBackbone,
    MmBertForNestedNER,
    MmBertForExtractiveQA,
    inspect_mmbert_architecture,
    freeze_embedding_table,
    enable_gradient_checkpointing_safe,
    load_mmbert_backbone,
)

__all__ = [
    "ALLOWED_T4_ATTN_IMPLS",
    "TinyModernBertBackbone",
    "MmBertForNestedNER",
    "MmBertForExtractiveQA",
    "inspect_mmbert_architecture",
    "freeze_embedding_table",
    "enable_gradient_checkpointing_safe",
    "load_mmbert_backbone",
]
