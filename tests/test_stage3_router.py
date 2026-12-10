"""Stage 3 Unit & Verification Tests for Mid-Network Bi-ALIF Token Router.

Verifies:
1. Exact preservation of original `position_ids[:, idx]` under RoPE when packing tokens,
   plus RoPE-consistent distance-based 4D sliding-window mask construction.
2. Exact output sequence length `[B, N, D]` preservation after Residual Bypass scatter-merge.
3. `protected_mask` (QA question tokens + [CLS]/[SEP]) are kept 100% of the time across all `tau`.
4. Real upper-layer tensor packing (`M = ceil(tau * N) < N`) and FLOPs reduction at `L = 2048, tau = 0.5`.
5. Strict +/-2% parameter parity between `BiALIFTokenRouter` and `TopKMLPRouter` at `D = 768`,
   plus frozen `gamma = 0` on `Bi-LIF` ablation.
6. Non-zero gradients flow into router parameters and lower/upper layers in both `packed` (STE)
   and `soft_mask` modes, plus end-to-end Stage 3 `--dry_run`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
import torch

from src.metrics.efficiency_profiler import estimate_upper_layer_flops_reduction, profile_routed_encoder
from src.models.mmbert_baseline import (
    TinyModernBertBackbone,
    enable_gradient_checkpointing_safe,
    freeze_embedding_table,
)
from src.models.snn.bialif_router import BiALIFTokenRouter
from src.models.snn.continuous_router import TopKMLPRouter, assert_router_param_parity
from src.models.snn.routed_mmbert import (
    RoutedMmBertEncoder,
    RoutedMmBertTaskModel,
    build_position_aware_4d_masks,
)
from src.train_stage3 import _LinearQAHeadAdapter, run_stage3_training


def test_rope_position_ids_preserved_and_sliding_window_distance_mask() -> None:
    torch.manual_seed(42)
    backbone = TinyModernBertBackbone(vocab_size=2048, hidden_size=64, num_hidden_layers=4)
    routed = RoutedMmBertEncoder(
        backbone=backbone,
        router_type="bi_alif",
        split_layer=2,
        router_hidden_dim=16,
        target_tau=0.5,
        routing_mode="packed",
    )

    bsz, seq_len = 2, 64
    input_ids = torch.randint(4, 300, (bsz, seq_len))
    attention_mask = torch.ones((bsz, seq_len), dtype=torch.long)
    protected_mask = torch.zeros((bsz, seq_len), dtype=torch.long)
    protected_mask[:, :10] = 1  # Question tokens 0..9

    out = routed(input_ids=input_ids, attention_mask=attention_mask, protected_mask=protected_mask)

    # 1. Output sequence length [B, N, D] matches input exactly after Residual Bypass scatter-merge
    assert out.last_hidden_state.shape == (bsz, seq_len, 64)

    # 2. Upper layers processed ONLY packed M = 10 protected + ceil(0.5 * 54) = 37 tokens
    assert routed.last_upper_seq_len == 37
    packed_pos = routed.last_upper_position_ids
    assert packed_pos is not None
    assert packed_pos.shape == (bsz, 37)

    # 3. Packed position_ids equal exact original indices sorted ascending (preserving RoPE relative distances)
    sel_idx = out.router_outputs["selected_indices"]
    assert torch.equal(packed_pos, sel_idx)
    assert torch.all(packed_pos[:, 1:] > packed_pos[:, :-1])

    # 4. Verify 4D sliding-window mask respects exact original distance |pos_i - pos_j| <= window // 2
    _, sliding_4d = build_position_aware_4d_masks(
        attention_mask=torch.ones_like(packed_pos),
        position_ids=packed_pos,
        local_window=16,  # half_win = 8
        dtype=torch.float32,
        upper_local_mask_mode="distance_based",
    )
    # Token at pos 0 and token at pos >= 20 must be masked out in sliding window of radius 8
    far_cols = (packed_pos[0] - packed_pos[0, 0]).abs() > 8
    if far_cols.any():
        assert torch.all(sliding_4d[0, 0, 0, far_cols] < -1e10)
    # Diagonal must ALWAYS be unmasked (0.0)
    diag = torch.diagonal(sliding_4d[0, 0])
    assert torch.all(diag == 0.0)


@pytest.mark.parametrize("router_type", ["bi_alif", "bi_lif", "topk_mlp"])
@pytest.mark.parametrize("tau", [0.4, 0.6, 0.8])
def test_protected_mask_kept_100_percent(router_type: str, tau: float) -> None:
    torch.manual_seed(0)
    backbone = TinyModernBertBackbone(vocab_size=2048, hidden_size=128, num_hidden_layers=4)
    routed = RoutedMmBertEncoder(
        backbone=backbone,
        router_type=router_type,
        split_layer=2,
        router_hidden_dim=32,
        target_tau=tau,
        routing_mode="packed",
    )

    bsz, seq_len = 2, 80
    input_ids = torch.randint(4, 300, (bsz, seq_len))
    attention_mask = torch.ones((bsz, seq_len), dtype=torch.long)
    protected_mask = torch.zeros((bsz, seq_len), dtype=torch.long)
    protected_mask[:, :16] = 1  # Question + [CLS] + [SEP]
    protected_mask[:, -1] = 1   # Trailing [SEP]

    out = routed(input_ids=input_ids, attention_mask=attention_mask, protected_mask=protected_mask)
    keep_mask = out.router_outputs["keep_mask"]

    # Every single protected token must have keep_mask == 1.0 (100% preserved)
    assert torch.all(keep_mask[protected_mask == 1] == 1.0)
    assert out.last_hidden_state.shape == (bsz, seq_len, 128)


def test_router_param_parity_and_bilif_frozen_gamma() -> None:
    # Full mmbert-base hidden size D = 768
    alif_r = BiALIFTokenRouter(hidden_size=768, router_hidden_dim=128, static_threshold=False, use_jit=False)
    mlp_r = TopKMLPRouter(hidden_size=768, ref_router_hidden_dim=128)
    parity = assert_router_param_parity(alif_r, mlp_r, tol=0.02)
    assert parity["within_tolerance"] is True

    lif_r = BiALIFTokenRouter(hidden_size=768, router_hidden_dim=128, static_threshold=True, use_jit=False)
    assert lif_r.bi_alif.fwd_alif.gamma.requires_grad is False
    assert torch.all(lif_r.bi_alif.fwd_alif.gamma == 0.0)


@pytest.mark.parametrize("routing_mode", ["packed", "soft_mask"])
def test_router_gradients_and_residual_bypass_flow(routing_mode: str) -> None:
    torch.manual_seed(123)
    backbone = TinyModernBertBackbone(vocab_size=2048, hidden_size=64, num_hidden_layers=4)
    freeze_embedding_table(backbone)
    enable_gradient_checkpointing_safe(backbone, embeddings_frozen=True)

    routed = RoutedMmBertEncoder(
        backbone=backbone,
        router_type="bi_alif",
        split_layer=2,
        router_hidden_dim=16,
        target_tau=0.5,
        lambda_rate=0.5,
        routing_mode=routing_mode,
    )
    head = _LinearQAHeadAdapter(hidden_size=64)
    model = RoutedMmBertTaskModel(routed, head, task_type="qa")
    model.train()

    input_ids = torch.randint(4, 300, (2, 48))
    attention_mask = torch.ones((2, 48), dtype=torch.long)
    protected_mask = torch.zeros((2, 48), dtype=torch.long)
    protected_mask[:, :8] = 1

    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        protected_mask=protected_mask,
        start_positions=torch.tensor([12, 0]),
        end_positions=torch.tensor([16, 0]),
        is_impossible=torch.tensor([0.0, 1.0]),
    )
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    # Frozen embeddings remain None
    assert backbone.embeddings.tok_embeddings.weight.grad is None
    # Router parameters receive non-zero gradients
    assert routed.router.score_proj.weight.grad is not None
    assert routed.router.score_proj.weight.grad.abs().sum().item() > 0
    assert routed.router.bi_alif.fwd_alif.raw_beta.grad is not None
    assert routed.router.bi_alif.fwd_alif.theta_0.grad is not None
    assert routed.router.bi_alif.fwd_alif.gamma.grad is not None
    # Upper and lower backbone layers receive non-zero gradients
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in backbone.layers[0].parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in backbone.layers[3].parameters())


def test_long_context_2048_packing_and_flops_reduction() -> None:
    # Verify real upper-layer tensor packing at L = 2048, tau = 0.5
    backbone = TinyModernBertBackbone(vocab_size=2048, hidden_size=64, num_hidden_layers=4)
    routed = RoutedMmBertEncoder(
        backbone=backbone,
        router_type="bi_alif",
        split_layer=2,
        router_hidden_dim=16,
        target_tau=0.5,
        chunk_size=256,
        routing_mode="packed",
    )
    res = profile_routed_encoder(
        routed_encoder=routed,
        seq_len=2048,
        target_tau=0.5,
        device=torch.device("cpu"),
        use_fp16=False,
        warmup_iters=1,
        measure_iters=1,
    )
    # 32 protected question tokens + ceil(0.5 * 2016) = 1040 tokens (context_keep_rate == 0.50)
    assert res["upper_seq_len"] == 1040
    assert res["context_keep_rate"] == pytest.approx(0.5, abs=0.01)

    # Analytical FLOPs check at full mmbert-base dimensions (L = 2048 -> M = 1024)
    flops_2048 = estimate_upper_layer_flops_reduction(seq_len=2048, kept_len=1024)
    assert flops_2048["upper_flops_reduction_pct"] > 50.0


def test_stage3_dry_run_end_to_end(tmp_path: Path) -> None:
    for router_type in ("bi_alif", "topk_mlp"):
        out_dir = tmp_path / f"stage3_{router_type}"
        args = argparse.Namespace(
            task="tydiqa_ar",
            router_type=router_type,
            head_type="linear",
            config=None,
            router_config="configs/stage3_router.yaml",
            hardware_config="configs/kaggle_t4x2.yaml",
            model_name_or_path="jhu-clsp/mmbert-base",
            attn_implementation="sdpa",
            freeze_embeddings=True,
            gradient_checkpointing=True,
            fp16=True,
            split_layer=2,
            router_hidden_dim=16,
            target_tau=0.5,
            lambda_rate=0.5,
            routing_mode="packed",
            upper_local_mask_mode="distance_based",
            max_length=128,
            epochs=1,
            batch_size=2,
            grad_accum=1,
            lr=1e-4,
            head_lr=3e-4,
            seed=42,
            output_dir=str(out_dir),
            resume_from=None,
            dry_run=True,
            tiny_dummy_model=True,
        )
        metrics = run_stage3_training(args)
        assert metrics["router_type"] == router_type
        assert (out_dir / "latest_checkpoint.pt").exists()
        with open(out_dir / "metrics_history.json", "r", encoding="utf-8") as f:
            hist = json.load(f)
        assert "empirical_keep_rate" in hist[0]
        assert "token_adjacency_rate" in hist[0]
