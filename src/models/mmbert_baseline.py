"""Stage 1 mmBERT baseline models and T4-safe backbone loader.

Implements:
- Dynamic architecture inspection for `jhu-clsp/mmbert-base` (ModernBERT layout:
  `embeddings.tok_embeddings`, `layers`, `final_norm`) without hardcoding BERT names.
- Mandatory Kaggle T4 (`sm_75`) guardrails:
  - Enforces `attn_implementation` in `{"sdpa", "eager"}` (blocks Flash Attention 2).
  - Freezes the 256k embedding table dynamically (`--freeze_embeddings True`).
  - Enables gradient checkpointing while preserving gradient flow into encoder layers
    via `enable_input_require_grads()` / embedding output hook.
- Task heads:
  - `MmBertForNestedNER`: Multi-label Nested NER (BCE) & Flat NER (CE).
  - `MmBertForExtractiveQA`: Start/End span logits + explicit NoAns abstention logit.
- `TinyModernBertBackbone`: Pure-PyTorch ModernBERT-shaped tiny model for offline tests.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

logger = logging.getLogger(__name__)

ALLOWED_T4_ATTN_IMPLS = ("sdpa", "eager")


def inspect_mmbert_architecture(model: nn.Module) -> Dict[str, Any]:
    """Dynamically inspect module names, layer layout, and parameter counts of a backbone."""
    named_mods = dict(model.named_modules())

    # Discover embedding module dynamically (ModernBERT uses embeddings.tok_embeddings)
    embedding_module_name = None
    for candidate in (
        "embeddings.tok_embeddings",
        "embeddings.word_embeddings",
        "embed_tokens",
        "embeddings",
    ):
        if candidate in named_mods:
            embedding_module_name = candidate
            break
    if embedding_module_name is None and hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        for name, mod in named_mods.items():
            if mod is emb:
                embedding_module_name = name
                break

    # Discover encoder layer stack dynamically (ModernBERT uses `layers`, BERT uses `encoder.layer`)
    encoder_layers_name = None
    num_layers = 0
    for candidate in ("layers", "encoder.layer", "encoder.layers", "transformer.layer"):
        if candidate in named_mods and isinstance(named_mods[candidate], nn.ModuleList):
            encoder_layers_name = candidate
            num_layers = len(named_mods[candidate])
            break

    # Discover final normalization layer
    final_norm_name = None
    for candidate in ("final_norm", "norm", "encoder.final_norm", "layernorm"):
        if candidate in named_mods:
            final_norm_name = candidate
            break

    # Discover Rotary Position Embedding (RoPE) modules dynamically
    rotary_emb_modules = [
        name for name in named_mods.keys() if "rotary" in name.lower() or "rope" in name.lower()
    ]

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    embedding_params = 0
    if embedding_module_name and embedding_module_name in named_mods:
        embedding_params = sum(p.numel() for p in named_mods[embedding_module_name].parameters())

    config = getattr(model, "config", None)
    hidden_size = getattr(config, "hidden_size", None)
    vocab_size = getattr(config, "vocab_size", None)
    attn_impl = getattr(config, "_attn_implementation", None) or getattr(
        config, "attn_implementation", "unknown"
    )

    # AdamW FP32 states (m + v) + FP32 grad ~= 12 bytes per parameter when unfrozen
    est_adamw_saved_gb = (embedding_params * 12) / (1024**3)

    summary = {
        "model_class": model.__class__.__name__,
        "model_type": getattr(config, "model_type", "unknown"),
        "embedding_module_name": embedding_module_name,
        "encoder_layers_name": encoder_layers_name,
        "final_norm_name": final_norm_name,
        "rotary_emb_modules": rotary_emb_modules[:6],
        "global_rope_theta": getattr(config, "global_rope_theta", None),
        "local_rope_theta": getattr(config, "local_rope_theta", None),
        "local_attention_window": getattr(config, "local_attention", None),
        "global_attn_every_n_layers": getattr(config, "global_attn_every_n_layers", None),
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "attn_implementation": attn_impl,
        "total_params": total_params,
        "embedding_params": embedding_params,
        "trainable_params": trainable_params,
        "frozen_params": frozen_params,
        "estimated_adamw_vram_saved_gb": round(est_adamw_saved_gb, 3),
        "top_level_children": [name for name, _ in model.named_children()],
    }
    return summary


def freeze_embedding_table(backbone: nn.Module) -> Dict[str, Any]:
    """Dynamically freeze the token embedding table (e.g., `embeddings` / `tok_embeddings`).

    Avoids ~2.5-3.0 GB of AdamW optimizer state overhead for mmBERT's 256k Gemma-2 vocabulary.
    """
    frozen_param_names: List[str] = []
    frozen_param_count = 0

    # 1. Freeze `backbone.embeddings` if present (covers ModernBertEmbeddings & BertEmbeddings)
    if hasattr(backbone, "embeddings") and isinstance(backbone.embeddings, nn.Module):
        for pname, param in backbone.embeddings.named_parameters():
            param.requires_grad_(False)
            frozen_param_names.append(f"embeddings.{pname}")
            frozen_param_count += param.numel()

    # 2. Also explicitly check `get_input_embeddings()` in case of non-standard attribute names
    if hasattr(backbone, "get_input_embeddings"):
        input_emb = backbone.get_input_embeddings()
        if isinstance(input_emb, nn.Module):
            for pname, param in input_emb.named_parameters():
                if param.requires_grad:
                    param.requires_grad_(False)
                    frozen_param_names.append(f"input_embeddings.{pname}")
                    frozen_param_count += param.numel()

    if frozen_param_count == 0:
        logger.warning(
            "freeze_embedding_table() found no embedding parameters to freeze on %s.",
            backbone.__class__.__name__,
        )
    else:
        logger.info(
            "Frozen %d embedding parameters (%s) — estimated AdamW VRAM saved: %.2f GB",
            frozen_param_count,
            ", ".join(frozen_param_names),
            (frozen_param_count * 12) / (1024**3),
        )

    return {
        "frozen_param_names": frozen_param_names,
        "frozen_param_count": frozen_param_count,
    }


def enable_gradient_checkpointing_safe(
    backbone: nn.Module,
    embeddings_frozen: bool = True,
) -> None:
    """Enable gradient checkpointing safely, preserving gradients when embeddings are frozen."""
    if hasattr(backbone, "gradient_checkpointing_enable"):
        try:
            backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            backbone.gradient_checkpointing_enable()
        logger.info("Gradient checkpointing enabled on %s.", backbone.__class__.__name__)
    else:
        logger.warning(
            "%s does not expose `gradient_checkpointing_enable()`.",
            backbone.__class__.__name__,
        )

    # CRITICAL: When input embeddings are frozen AND gradient checkpointing is active,
    # PyTorch requires the tensor entering the first checkpointed block to have
    # `requires_grad=True`; otherwise backward skips all encoder layers!
    if embeddings_frozen:
        if hasattr(backbone, "enable_input_require_grads"):
            backbone.enable_input_require_grads()
            logger.info("Called backbone.enable_input_require_grads() for frozen embeddings.")
        else:
            target_mod = getattr(backbone, "embeddings", None)
            if target_mod is None and hasattr(backbone, "get_input_embeddings"):
                target_mod = backbone.get_input_embeddings()
            if isinstance(target_mod, nn.Module):
                def _make_inputs_require_grad(module: nn.Module, inp: Any, output: Any) -> Any:
                    if module.training and isinstance(output, torch.Tensor) and not output.requires_grad:
                        return output.requires_grad_(True)
                    return output

                target_mod.register_forward_hook(_make_inputs_require_grad)
                logger.info("Registered input-requires-grad hook on embedding module.")


def load_mmbert_backbone(
    model_name_or_path: str = "jhu-clsp/mmbert-base",
    attn_implementation: str = "sdpa",
    freeze_embeddings: bool = True,
    gradient_checkpointing: bool = True,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load `jhu-clsp/mmbert-base` with mandatory Kaggle T4 (`sm_75`) compatibility rules."""
    if attn_implementation not in ALLOWED_T4_ATTN_IMPLS:
        raise ValueError(
            f"Unsupported attn_implementation='{attn_implementation}' for NVIDIA T4 (sm_75). "
            f"Must be one of {ALLOWED_T4_ATTN_IMPLS}. Flash Attention 2 is unsupported on Turing."
        )

    from transformers import AutoModel

    logger.info(
        "Loading backbone '%s' (attn_implementation=%s, freeze_embeddings=%s, grad_ckpt=%s)...",
        model_name_or_path,
        attn_implementation,
        freeze_embeddings,
        gradient_checkpointing,
    )
    backbone = AutoModel.from_pretrained(
        model_name_or_path,
        attn_implementation=attn_implementation,
    )

    if freeze_embeddings:
        freeze_embedding_table(backbone)

    if gradient_checkpointing:
        enable_gradient_checkpointing_safe(backbone, embeddings_frozen=freeze_embeddings)

    arch_info = inspect_mmbert_architecture(backbone)
    return backbone, arch_info


class _TinyModernBertEmbeddings(nn.Module):
    """Mirrors `ModernBertEmbeddings` (`tok_embeddings` + `norm` + `drop`)."""

    def __init__(self, vocab_size: int, hidden_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.tok_embeddings = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
        self.norm = nn.LayerNorm(hidden_size)
        self.drop = nn.Dropout(dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.drop(self.norm(self.tok_embeddings(input_ids)))


class _TinyModernBertLayer(nn.Module):
    """Lightweight pre-norm Transformer encoder layer using PyTorch SDPA."""

    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(hidden_size)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.mlp_norm = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, intermediate_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(intermediate_size, hidden_size),
            nn.Dropout(dropout),
        )

    def forward(self, hidden_states: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        normed = self.attn_norm(hidden_states)
        attn_out, _ = self.attn(
            normed, normed, normed, key_padding_mask=key_padding_mask, need_weights=False
        )
        hidden_states = hidden_states + attn_out
        hidden_states = hidden_states + self.mlp(self.mlp_norm(hidden_states))
        return hidden_states


class TinyModernBertBackbone(nn.Module):
    """Pure-PyTorch ModernBERT-shaped tiny backbone for offline tests & fast local dry-runs.

    Exposes the exact same structural attributes as `jhu-clsp/mmbert-base`:
    - `self.embeddings.tok_embeddings`
    - `self.layers` (nn.ModuleList)
    - `self.final_norm`
    - `gradient_checkpointing_enable()` & `get_input_embeddings()`
    """

    def __init__(
        self,
        vocab_size: int = 2048,
        hidden_size: int = 128,
        num_hidden_layers: int = 2,
        num_attention_heads: int = 4,
        intermediate_size: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="modernbert",
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            intermediate_size=intermediate_size,
            _attn_implementation="sdpa",
        )
        self.embeddings = _TinyModernBertEmbeddings(vocab_size, hidden_size, dropout)
        self.layers = nn.ModuleList(
            [
                _TinyModernBertLayer(hidden_size, num_attention_heads, intermediate_size, dropout)
                for _ in range(num_hidden_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_size)
        self.gradient_checkpointing = False

    def get_input_embeddings(self) -> nn.Module:
        return self.embeddings.tok_embeddings

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: Optional[Dict[str, Any]] = None) -> None:
        self.gradient_checkpointing = True

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_hidden_states: bool = False,
    ) -> SimpleNamespace:
        hidden_states = self.embeddings(input_ids)
        key_padding_mask = (attention_mask == 0) if attention_mask is not None else None

        all_hidden = (hidden_states,) if output_hidden_states else None
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                hidden_states = torch_checkpoint(
                    layer, hidden_states, key_padding_mask, use_reentrant=False
                )
            else:
                hidden_states = layer(hidden_states, key_padding_mask=key_padding_mask)
            if output_hidden_states:
                all_hidden = all_hidden + (hidden_states,)

        hidden_states = self.final_norm(hidden_states)
        return SimpleNamespace(last_hidden_state=hidden_states, hidden_states=all_hidden)


class MmBertForNestedNER(nn.Module):
    """mmBERT baseline wrapper for Arabic Flat & Nested NER (SinaLab/Wojood).

    - In `nested` mode: predicts multi-label BIO logits per token `[B, L, num_labels]`
      with masked `BCEWithLogitsLoss`.
    - In `flat` mode: predicts single-label BIO logits per token `[B, L, num_labels]`
      with `CrossEntropyLoss(ignore_index=-100)`.
    """

    def __init__(
        self,
        backbone: nn.Module,
        num_labels: int,
        ner_mode: str = "nested",
        dropout: float = 0.1,
        pos_weight: float = 1.0,
    ) -> None:
        super().__init__()
        if ner_mode not in ("nested", "flat"):
            raise ValueError(f"Invalid ner_mode '{ner_mode}'. Expected 'nested' or 'flat'.")
        self.backbone = backbone
        self.num_labels = num_labels
        self.ner_mode = ner_mode
        hidden_size = backbone.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.register_buffer(
            "pos_weight_tensor",
            torch.full((num_labels,), float(pos_weight), dtype=torch.float32),
            persistent=False,
        )

    def get_backbone_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        sequence_output = self.get_backbone_features(input_ids=input_ids, attention_mask=attention_mask)
        logits = self.classifier(self.dropout(sequence_output))  # [B, L, C]

        loss = None
        if labels is not None:
            if self.ner_mode == "nested":
                # Compute BCE loss in FP32 for numerical stability under FP16 AMP
                bce = F.binary_cross_entropy_with_logits(
                    logits.float(),
                    labels.float(),
                    pos_weight=self.pos_weight_tensor.to(device=logits.device, dtype=torch.float32),
                    reduction="none",
                )  # [B, L, C]
                if loss_mask is not None:
                    mask = loss_mask.float().unsqueeze(-1)  # [B, L, 1]
                    denom = mask.sum().clamp_min(1.0) * self.num_labels
                    loss = (bce * mask).sum() / denom
                else:
                    loss = bce.mean()
            else:
                loss = F.cross_entropy(
                    logits.float().view(-1, self.num_labels),
                    labels.long().view(-1),
                    ignore_index=-100,
                )

        return {
            "loss": loss,
            "logits": logits,
            "last_hidden_state": sequence_output,
        }


class MmBertForExtractiveQA(nn.Module):
    """mmBERT baseline wrapper for Arabic Extractive QA (TyDi QA & ArabicaQA).

    Produces:
    - `start_logits`: `[B, L]` token start scores
    - `end_logits`: `[B, L]` token end scores
    - `no_ans_logit`: `[B]` explicit unanswerable (abstention) logit from CLS representation
    """

    def __init__(
        self,
        backbone: nn.Module,
        dropout: float = 0.1,
        no_ans_loss_weight: float = 1.0,
        no_ans_pos_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.no_ans_loss_weight = float(no_ans_loss_weight)
        hidden_size = backbone.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.qa_outputs = nn.Linear(hidden_size, 2)
        self.no_ans_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )
        self.register_buffer(
            "no_ans_pos_weight_tensor",
            torch.tensor([float(no_ans_pos_weight)], dtype=torch.float32),
            persistent=False,
        )

    def get_backbone_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        start_positions: Optional[torch.Tensor] = None,
        end_positions: Optional[torch.Tensor] = None,
        is_impossible: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        sequence_output = self.get_backbone_features(input_ids=input_ids, attention_mask=attention_mask)
        span_logits = self.qa_outputs(self.dropout(sequence_output))  # [B, L, 2]
        start_logits, end_logits = span_logits.split(1, dim=-1)
        start_logits = start_logits.squeeze(-1)  # [B, L]
        end_logits = end_logits.squeeze(-1)      # [B, L]

        cls_repr = sequence_output[:, 0, :]      # [B, D]
        no_ans_logit = self.no_ans_head(cls_repr).squeeze(-1)  # [B]

        loss = None
        span_loss = None
        no_ans_loss = None

        if start_positions is not None and end_positions is not None:
            seq_len = start_logits.size(1)
            start_pos = start_positions.clamp(0, seq_len - 1)
            end_pos = end_positions.clamp(0, seq_len - 1)

            # Mask padding positions before softmax (always keep CLS index 0 valid for NoAns)
            s_for_loss = start_logits.float()
            e_for_loss = end_logits.float()
            if attention_mask is not None:
                valid_ce = attention_mask.bool().clone()
                valid_ce[:, 0] = True
                s_for_loss = s_for_loss.masked_fill(~valid_ce, -1e4)
                e_for_loss = e_for_loss.masked_fill(~valid_ce, -1e4)

            # Compute losses in FP32 for stability under FP16 AMP
            start_loss = F.cross_entropy(s_for_loss, start_pos)
            end_loss = F.cross_entropy(e_for_loss, end_pos)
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
            "last_hidden_state": sequence_output,
        }
