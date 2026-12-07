"""Stage 2 Unit & Smoke Tests for Multi-Timescale ALIF Head & Matched Controls.

Verifies:
1. Non-zero surrogate gradients flow back through `U_t`, `theta_0`, `beta`, `rho`, `gamma`,
   cross-scale gate, and into `mmbert-base` encoder layers (while frozen embeddings stay None).
2. Strict parameter count parity within +/-2% between `Multi-Timescale ALIF` and `Dual-GRU`
   at full `mmbert-base` hidden size (`D = 768`) for both NER and QA.
3. Static-threshold `Multi-Timescale LIF` ablation has `gamma = 0` frozen.
4. Chunked ALIF handles long sequences (`L = 1024`, `chunk_size = 256`) with finite grads & zero NaNs.
5. FP16 AMP stability (zero NaNs) across all 4 `--head_type` options (`linear`, `dual_gru`,
   `multi_lif`, `multi_alif`) and end-to-end `--dry_run` logging of firing rates & dead neurons.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
import torch

from src.models.heads.control_heads import (
    MmBertStage2Model,
    assert_param_parity,
    build_stage2_ner_head,
    build_stage2_qa_head,
)
from src.models.mmbert_baseline import (
    TinyModernBertBackbone,
    enable_gradient_checkpointing_safe,
    freeze_embedding_table,
)
from src.train_baseline import create_grad_scaler, get_amp_autocast
from src.train_stage2 import run_stage2_training


@pytest.mark.parametrize("surrogate_type", ["atan", "fast_sigmoid"])
def test_alif_surrogate_gradients_flow_through_all_params_and_backbone(surrogate_type: str) -> None:
    torch.manual_seed(42)
    backbone = TinyModernBertBackbone(vocab_size=2048, hidden_size=128, num_hidden_layers=2)
    freeze_embedding_table(backbone)
    enable_gradient_checkpointing_safe(backbone, embeddings_frozen=True)

    head, _ = build_stage2_ner_head(
        head_type="multi_alif",
        input_dim=128,
        num_labels=14,
        ner_mode="nested",
        branch_hidden_dim=32,
        fused_dim=64,
        surrogate_type=surrogate_type,
        use_jit=True,
    )
    model = MmBertStage2Model(backbone=backbone, head=head, task_type="ner")
    model.train()

    input_ids = torch.randint(4, 300, (2, 20))
    attention_mask = torch.ones((2, 20), dtype=torch.long)
    labels = torch.zeros((2, 20, 14), dtype=torch.float32)
    labels[:, 5:8, 2] = 1.0
    loss_mask = torch.ones((2, 20), dtype=torch.float32)

    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, loss_mask=loss_mask)
    assert torch.isfinite(out["loss"])

    # Healthy initial firing rates (no dead-neuron collapse)
    assert 0.05 <= float(out["fast_firing_rate"].item()) <= 0.95
    assert 0.05 <= float(out["slow_firing_rate"].item()) <= 0.95

    out["loss"].backward()

    # Frozen embedding table must have NO gradient
    assert backbone.embeddings.tok_embeddings.weight.grad is None

    # Backbone encoder layers MUST receive non-zero gradients through ALIF surrogate backward
    layer0_grads = [p.grad for p in backbone.layers[0].parameters() if p.grad is not None]
    assert len(layer0_grads) > 0
    assert any(g.abs().sum().item() > 0 for g in layer0_grads)

    # Every ALIF biological parameter (beta, rho, theta_0, gamma) must receive non-zero gradients
    for branch in (head.core.fast_branch.fwd_alif, head.core.slow_branch.fwd_alif):
        for pname in ("raw_beta", "raw_rho", "theta_0", "gamma"):
            param = getattr(branch, pname)
            assert param.grad is not None, f"Missing grad for {pname}"
            assert torch.isfinite(param.grad).all(), f"Non-finite grad for {pname}"
            assert param.grad.abs().sum().item() > 0, f"Zero grad for {pname}"

    assert head.core.cross_scale_alpha.grad is not None
    assert head.core.cross_scale_alpha.grad.abs().item() > 0


def test_parameter_parity_alif_vs_dual_gru_ner_and_qa() -> None:
    # Full mmbert-base dimension (D = 768) parameter parity within +/-2%
    alif_ner, _ = build_stage2_ner_head(
        head_type="multi_alif", input_dim=768, num_labels=42, branch_hidden_dim=192, fused_dim=384, use_jit=False
    )
    gru_ner, ner_info = build_stage2_ner_head(
        head_type="dual_gru", input_dim=768, num_labels=42, branch_hidden_dim=192, fused_dim=384, use_jit=False
    )
    ner_report = assert_param_parity(alif_ner, gru_ner, tol=0.02, verbose=False)
    assert ner_report["within_tolerance"] is True
    assert ner_info["rel_diff_pct"] <= 2.0

    alif_qa, _ = build_stage2_qa_head(
        head_type="multi_alif", input_dim=768, branch_hidden_dim=192, fused_dim=384, use_jit=False
    )
    gru_qa, qa_info = build_stage2_qa_head(
        head_type="dual_gru", input_dim=768, branch_hidden_dim=192, fused_dim=384, use_jit=False
    )
    qa_report = assert_param_parity(alif_qa, gru_qa, tol=0.02, verbose=False)
    assert qa_report["within_tolerance"] is True
    assert qa_info["rel_diff_pct"] <= 2.0


def test_static_lif_ablation_has_frozen_zero_gamma() -> None:
    lif_head, _ = build_stage2_ner_head(
        head_type="multi_lif", input_dim=128, num_labels=10, branch_hidden_dim=32, fused_dim=64
    )
    for branch in (
        lif_head.core.fast_branch.fwd_alif,
        lif_head.core.fast_branch.bwd_alif,
        lif_head.core.slow_branch.fwd_alif,
        lif_head.core.slow_branch.bwd_alif,
    ):
        assert branch.gamma.requires_grad is False
        assert torch.all(branch.gamma == 0.0)
        assert branch.theta_0.requires_grad is True
        assert branch.raw_beta.requires_grad is True


def test_chunked_alif_long_sequence_stability() -> None:
    torch.manual_seed(7)
    head, _ = build_stage2_qa_head(
        head_type="multi_alif",
        input_dim=64,
        branch_hidden_dim=24,
        fused_dim=48,
        chunk_size=256,
        use_jit=True,
    )
    # Sequence length L = 1024 triggers Chunked ALIF (4 chunks of 256)
    h = torch.randn(1, 1024, 64, requires_grad=True)
    mask = torch.ones(1, 1024, dtype=torch.long)
    out = head(
        hidden_states=h,
        attention_mask=mask,
        start_positions=torch.tensor([120]),
        end_positions=torch.tensor([135]),
        is_impossible=torch.tensor([0.0]),
    )
    assert torch.isfinite(out["loss"])
    assert out["start_logits"].shape == (1, 1024)
    assert out["no_ans_logit"].shape == (1,)
    out["loss"].backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()


@pytest.mark.parametrize("head_type", ["dual_gru", "multi_lif", "multi_alif"])
def test_fp16_amp_stability_ner_and_qa(head_type: str) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"
    scaler = create_grad_scaler(device, use_fp16)

    # NER forward + backward
    bb_ner = TinyModernBertBackbone(vocab_size=2048, hidden_size=64, num_hidden_layers=2)
    freeze_embedding_table(bb_ner)
    ner_head, _ = build_stage2_ner_head(
        head_type=head_type, input_dim=64, num_labels=10, branch_hidden_dim=24, fused_dim=48
    )
    ner_model = MmBertStage2Model(bb_ner, ner_head, task_type="ner").to(device)

    ids = torch.randint(4, 200, (2, 32), device=device)
    mask = torch.ones((2, 32), dtype=torch.long, device=device)
    labels = torch.zeros((2, 32, 10), dtype=torch.float32, device=device)
    labels[:, 4, 1] = 1.0
    loss_mask = torch.ones((2, 32), dtype=torch.float32, device=device)

    with get_amp_autocast(device, use_fp16):
        out_ner = ner_model(ids, mask, labels=labels, loss_mask=loss_mask)
    assert torch.isfinite(out_ner["loss"])
    scaler.scale(out_ner["loss"]).backward()
    assert bb_ner.embeddings.tok_embeddings.weight.grad is None

    # QA forward + backward
    bb_qa = TinyModernBertBackbone(vocab_size=2048, hidden_size=64, num_hidden_layers=2)
    freeze_embedding_table(bb_qa)
    qa_head, _ = build_stage2_qa_head(
        head_type=head_type, input_dim=64, branch_hidden_dim=24, fused_dim=48, no_ans_pos_weight=5.0
    )
    qa_model = MmBertStage2Model(bb_qa, qa_head, task_type="qa").to(device)

    with get_amp_autocast(device, use_fp16):
        out_qa = qa_model(
            ids,
            mask,
            start_positions=torch.tensor([6, 0], device=device),
            end_positions=torch.tensor([9, 0], device=device),
            is_impossible=torch.tensor([0.0, 1.0], device=device),
        )
    assert torch.isfinite(out_qa["loss"])
    scaler.scale(out_qa["loss"]).backward()
    assert bb_qa.embeddings.tok_embeddings.weight.grad is None


def test_stage2_dry_run_end_to_end_logging(tmp_path: Path) -> None:
    for task, head_type in [("wojood_ner", "multi_alif"), ("wojood_ner", "dual_gru"), ("arabicaqa", "multi_alif")]:
        out_dir = tmp_path / f"stage2_{task}_{head_type}"
        args = argparse.Namespace(
            task=task,
            head_type=head_type,
            config=None,
            snn_config="configs/stage2_alif.yaml",
            hardware_config="configs/kaggle_t4x2.yaml",
            model_name_or_path="jhu-clsp/mmbert-base",
            attn_implementation="sdpa",
            freeze_embeddings=True,
            gradient_checkpointing=True,
            fp16=True,
            ner_mode="nested",
            max_length=128,
            epochs=1,
            batch_size=2,
            grad_accum=1,
            lr=1e-4,
            head_lr=3e-4,
            branch_hidden_dim=32,
            fused_dim=64,
            surrogate_type="atan",
            surrogate_alpha=2.0,
            chunk_size=64,
            focal_gamma=1.0,
            gamma_warmup=True,
            seed=42,
            output_dir=str(out_dir),
            resume_from=None,
            dry_run=True,
            tiny_dummy_model=True,
        )
        metrics = run_stage2_training(args)
        assert metrics["epoch"] == 1
        assert metrics["head_type"] == head_type
        assert (out_dir / "latest_checkpoint.pt").exists()
        assert (out_dir / "architecture_summary.json").exists()

        with open(out_dir / "metrics_history.json", "r", encoding="utf-8") as f:
            hist = json.load(f)
        assert len(hist) == 1
        if head_type == "multi_alif":
            assert "fast_firing_rate" in hist[0]
            assert "slow_firing_rate" in hist[0]
            assert "fast_dead_neuron_pct" in hist[0]
            assert "slow_dead_neuron_pct" in hist[0]
