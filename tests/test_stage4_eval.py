"""Stage 4 Unit Tests: Unified 5-Variant Model, Stat Tests, Arabic Robustness & Thesis Artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.wojood_loader import create_synthetic_wojood_examples
from src.eval.arabic_robustness import (
    compute_calibration_curve,
    perturb_arabic_text,
    perturb_wojood_examples,
)
from src.eval.stat_tests import (
    compare_prediction_files,
    paired_bootstrap_test,
    summarize_seeds,
    wilcoxon_signed_rank_test,
)
from src.models.mmbert_alif_full import STAGE4_VARIANTS, build_stage4_model
from src.viz.thesis_plots import generate_all_thesis_artifacts


@pytest.mark.parametrize("variant", list(STAGE4_VARIANTS.keys()))
def test_stage4_all_variants_forward_backward_qa_and_ner(variant: str) -> None:
    torch.manual_seed(42)
    B, L = 2, 24
    input_ids = torch.randint(5, 200, (B, L))
    attention_mask = torch.ones((B, L), dtype=torch.long)
    protected_mask = torch.zeros((B, L), dtype=torch.long)
    protected_mask[:, :4] = 1

    # Extractive QA forward + backward
    qa_model = build_stage4_model(variant=variant, task="tydiqa_ar", tiny_dummy_model=True, target_tau=0.6)
    out_qa = qa_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        protected_mask=protected_mask,
        start_positions=torch.tensor([6, 8]),
        end_positions=torch.tensor([10, 12]),
        is_impossible=torch.tensor([0.0, 1.0]),
    )
    assert torch.isfinite(out_qa["loss"]).all()
    out_qa["loss"].backward()

    # Nested NER forward + backward
    ner_model = build_stage4_model(variant=variant, task="wojood_ner", num_labels=10, tiny_dummy_model=True, target_tau=0.6)
    labels = torch.zeros((B, L, 10), dtype=torch.float32)
    labels[:, 5, 0] = 1.0
    loss_mask = torch.ones((B, L), dtype=torch.long)
    out_ner = ner_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        protected_mask=protected_mask,
        labels=labels,
        loss_mask=loss_mask,
    )
    assert torch.isfinite(out_ner["loss"]).all()
    out_ner["loss"].backward()


def test_stage4_interpretability_traces() -> None:
    model = build_stage4_model(variant="alif_full", task="wojood_ner", num_labels=10, tiny_dummy_model=True)
    input_ids = torch.randint(5, 200, (1, 16))
    attention_mask = torch.ones((1, 16), dtype=torch.long)
    traces = model.extract_interpretability_traces(input_ids=input_ids, attention_mask=attention_mask)
    assert traces["variant"] == "alif_full"
    assert traces["keep_mask"] is not None and traces["keep_mask"].shape == (1, 16)
    assert "fast_membrane_norm" in traces and traces["fast_membrane_norm"].shape == (1, 16)
    assert "slow_membrane_norm" in traces and traces["slow_membrane_norm"].shape == (1, 16)


def test_paired_bootstrap_and_wilcoxon_significance(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    base = rng.uniform(0.55, 0.75, size=200)
    better = np.clip(base + 0.08 + rng.normal(0.0, 0.02, size=200), 0.0, 1.0)

    boot = paired_bootstrap_test(better, base, n_resamples=2000, seed=42)
    wilc = wilcoxon_signed_rank_test(better, base)
    assert boot["observed_delta"] > 0.05
    assert boot["ci_low"] > 0.0
    assert boot["significant_0p01"] is True
    assert wilc["significant_0p01"] is True

    # Identical scores should not be significant
    boot_same = paired_bootstrap_test(base, base, n_resamples=500, seed=42)
    wilc_same = wilcoxon_signed_rank_test(base, base)
    assert boot_same["significant_0p05"] is False
    assert wilc_same["p_value"] == 1.0

    # End-to-end JSONL comparison
    p_a = tmp_path / "alif.jsonl"
    p_b = tmp_path / "dense.jsonl"
    with open(p_a, "w", encoding="utf-8") as fa, open(p_b, "w", encoding="utf-8") as fb:
        for i in range(len(base)):
            fa.write(json.dumps({"id": f"ex_{i}", "f1": float(better[i])}) + "\n")
            fb.write(json.dumps({"id": f"ex_{i}", "f1": float(base[i])}) + "\n")

    rep = compare_prediction_files("alif_full", p_a, {"dense_linear": p_b}, n_resamples=1000, output_json=tmp_path / "sig.json")
    assert "alif_full_vs_dense_linear" in rep["comparisons"]
    assert (tmp_path / "sig.json").exists()

    s = summarize_seeds([0.91, 0.92, 0.93])
    assert s["n"] == 3 and abs(s["mean"] - 0.92) < 1e-6 and s["std"] > 0.0


def test_calibration_and_arabic_orthographic_noise() -> None:
    # Perfectly calibrated (confidence == accuracy in every bin)
    cal_perf = compute_calibration_curve([0.9, 0.9, 0.9, 0.9], [1.0, 1.0, 1.0, 0.6], n_bins=10)
    assert cal_perf["ece"] < 1e-6

    # Overconfident miscalibrated
    cal_bad = compute_calibration_curve([0.95] * 20, [0.0] * 20, n_bins=10)
    assert cal_bad["ece"] > 0.9

    text = "أعلنت جامعة القاهرة في جمهورية مصر العربية عن المؤتمر الدولي للذكاء الاصطناعي"
    assert perturb_arabic_text(text, noise_prob=0.0, seed=42) == text
    noisy = perturb_arabic_text(text, noise_prob=0.25, seed=42)
    assert noisy != text

    ex, _ = create_synthetic_wojood_examples(6)
    p_ex = perturb_wojood_examples(ex, noise_prob=0.20, seed=42)
    assert len(p_ex) == len(ex)
    for orig, pert in zip(ex, p_ex):
        assert len(pert.tokens) == len(orig.tokens)
        assert pert.gold_spans == orig.gold_spans


def test_thesis_plots_and_latex_generation(tmp_path: Path) -> None:
    out = generate_all_thesis_artifacts(results_dir=Path("results"), output_dir=tmp_path)
    for p in out["plots"] + out["tables"]:
        fpath = Path(p)
        assert fpath.exists() and fpath.stat().st_size > 100


def test_review_fixes_tydiqa_yesno_context_budget_bigru_and_carryover() -> None:
    from src.data.qa_loader import parse_tydiqa_record
    from src.models.mmbert_baseline import TinyModernBertBackbone
    from src.models.snn.bialif_router import BiALIFTokenRouter, select_and_pack_tokens
    from src.models.snn.continuous_router import BiGRURouter, assert_router_param_parity
    from src.models.snn.routed_mmbert import RoutedMmBertEncoder

    # 1. TyDi QA YES/NO must NOT be misclassified as is_impossible=True
    yn_row = {
        "id": "yn_1",
        "document_plaintext": "تقع القاهرة في مصر.",
        "question_text": "هل تقع القاهرة في مصر؟",
        "annotations": {
            "minimal_answers_start_byte": [-1],
            "minimal_answers_end_byte": [-1],
            "yes_no_answer": ["YES"],
        },
    }
    ex_yn = parse_tydiqa_record(yn_row)
    assert ex_yn.yes_no_answer == "YES"
    assert ex_yn.is_impossible is False

    # 2. Context-aware budget excludes padding & protected tokens and logs 3 separate rates
    scores = torch.randn(2, 40)
    attn = torch.ones(2, 40, dtype=torch.long)
    attn[:, 30:] = 0  # 10 padding tokens
    prot = torch.zeros(2, 40, dtype=torch.long)
    prot[:, :10] = 1  # 10 protected tokens -> 20 valid unprotected context tokens
    sel = select_and_pack_tokens(scores, attn, prot, target_tau=0.5, routing_mode="packed")
    assert "context_keep_rate" in sel and "protected_token_rate" in sel and "total_valid_keep_rate" in sel
    # 50% of 20 unprotected tokens = 10 -> context_keep_rate == 0.50 exactly!
    assert abs(float(sel["context_keep_rate"].item()) - 0.50) < 1e-4

    # 3. BiALIFTokenRouter defaults to overlapping parallel chunks (C=64, W=16) for fast GPU speed + state continuity
    ref_alif = BiALIFTokenRouter(hidden_size=128, router_hidden_dim=32, use_jit=False)
    assert ref_alif.bi_alif.fwd_alif.parallel_chunks is True
    assert ref_alif.bi_alif.fwd_alif.chunk_overlap == 16
    # Verify overlapping parallel chunks preserves non-zero boundary continuity across L=160 > C=64
    x_long = torch.randn(2, 160, 128)
    out_ov = ref_alif(x_long, attention_mask=torch.ones(2, 160, dtype=torch.long))
    assert out_ov["scores"].shape == (2, 160) and torch.isfinite(out_ov["scores"]).all()

    # 4. BiGRURouter parameter parity (+/-2%) and RoutedMmBertEncoder(router_type='bi_gru')
    bigru = BiGRURouter(hidden_size=768, ref_router_hidden_dim=128)
    ref_alif_768 = BiALIFTokenRouter(hidden_size=768, router_hidden_dim=128, use_jit=False)
    parity = assert_router_param_parity(ref_alif_768, bigru, tol=0.02)
    assert parity["within_tolerance"] is True

    bb = TinyModernBertBackbone(vocab_size=512, hidden_size=128, num_hidden_layers=4)
    enc = RoutedMmBertEncoder(bb, router_type="bi_gru", split_layer=2, router_hidden_dim=32, target_tau=0.6)
    out = enc(input_ids=torch.randint(4, 200, (2, 24)), attention_mask=torch.ones(2, 24, dtype=torch.long))
    assert out.last_hidden_state.shape == (2, 24, 128)


def test_zero_disk_compact_hf_checkpoint(tmp_path: Path):
    """Verify compact trainable-only FP16 checkpointing skips frozen embeddings, reloads cleanly,
    and deletes all temporary .pt files immediately after HF upload."""
    from src.models.mmbert_baseline import TinyModernBertBackbone, freeze_embedding_table
    from src.models.snn.routed_mmbert import RoutedMmBertEncoder
    from src.utils.hf_checkpoint import (
        extract_compact_trainable_state,
        load_compact_trainable_state,
        upload_compact_checkpoint_to_hf,
    )

    torch.manual_seed(0)
    bb1 = TinyModernBertBackbone(vocab_size=512, hidden_size=64, num_hidden_layers=4)
    freeze_embedding_table(bb1)
    model1 = RoutedMmBertEncoder(bb1, router_type="bi_alif", split_layer=2, router_hidden_dim=16, target_tau=0.6)
    model1.eval()

    payload = extract_compact_trainable_state(model1, epoch=2, global_step=100, best_metric=0.77, metrics={"f1": 0.77})
    sd = payload["model_state_dict"]
    assert payload["num_skipped_frozen_params"] > 0
    assert not any("tok_embeddings" in k for k in sd)
    # 2D weights saved in FP16, 1D/0D params preserved in FP32
    assert any(t.dtype == torch.float16 for t in sd.values() if t.ndim >= 2 and t.is_floating_point())
    assert all(t.dtype == torch.float32 for k, t in sd.items() if t.ndim <= 1 and t.is_floating_point())

    # Reload onto a second model sharing the same frozen embeddings
    bb2 = TinyModernBertBackbone(vocab_size=512, hidden_size=64, num_hidden_layers=4)
    bb2.embeddings.load_state_dict(bb1.embeddings.state_dict())
    freeze_embedding_table(bb2)
    model2 = RoutedMmBertEncoder(bb2, router_type="bi_alif", split_layer=2, router_hidden_dim=16, target_tau=0.6)
    model2.eval()

    missing, unexpected, meta = load_compact_trainable_state(model2, payload, strict_trainable=True)
    assert len(unexpected) == 0
    assert meta["epoch"] == 2
    assert all(not dict(model2.named_parameters())[k].requires_grad for k in missing)

    x_ids = torch.randint(4, 200, (1, 16))
    attn = torch.ones(1, 16, dtype=torch.long)
    with torch.no_grad():
        y1 = model1(input_ids=x_ids, attention_mask=attn).last_hidden_state
        y2 = model2(input_ids=x_ids, attention_mask=attn).last_hidden_state
    assert torch.allclose(y1, y2, atol=2e-2, rtol=2e-2)

    # Mock HfApi to confirm upload + public visibility + 0 temporary files left behind
    uploaded: list[tuple[str, str, int]] = []
    created_repos: list[tuple[str, bool]] = []

    class _FakeHfApi:
        def create_repo(self, repo_id: str, repo_type: str = "model", private: bool = True, exist_ok: bool = True):
            created_repos.append((repo_id, private))

        def upload_file(self, path_or_fileobj: str, path_in_repo: str, repo_id: str, repo_type: str = "model", commit_message: str = ""):
            p = Path(path_or_fileobj)
            assert p.exists() and p.stat().st_size > 0
            uploaded.append((repo_id, path_in_repo, p.stat().st_size))

    metric_json = tmp_path / "metrics_epoch_2.json"
    metric_json.write_text('{"f1": 0.77}', encoding="utf-8")
    scratch_tmp = tmp_path / "scratch_tmp"
    scratch_tmp.mkdir()

    ok = upload_compact_checkpoint_to_hf(
        model1,
        repo_id="mustaphaelkady/mmbert-alif-checkpoints-public",
        stage_prefix="stage3",
        run_subdir="hpc_tydiqa_bi_alif_seed42",
        epoch=2,
        global_step=100,
        best_metric=0.77,
        metrics={"f1": 0.77},
        is_best=True,
        extra_files=[metric_json],
        tmp_root=str(scratch_tmp),
        api_override=_FakeHfApi(),
    )
    assert ok is True
    assert created_repos == [("mustaphaelkady/mmbert-alif-checkpoints-public", False)]
    paths = [p for _, p, _ in uploaded]
    assert "stage3/hpc_tydiqa_bi_alif_seed42/metrics_epoch_2.json" in paths
    assert "stage3/hpc_tydiqa_bi_alif_seed42/best_trainable_fp16.pt" in paths
    # Zero leftover temp directories/files on disk!
    assert list(scratch_tmp.iterdir()) == []


def test_stage3_dense_warmstart_and_kd_end_to_end(tmp_path: Path):
    """Verify Dense Teacher warm-start, masked QA logit+NoAns KD, hidden cosine alignment,
    and end-to-end Stage 3 dry-run training with tau annealing."""
    import argparse
    from src.models.mmbert_baseline import TinyModernBertBackbone, freeze_embedding_table
    from src.models.snn.routed_mmbert import RoutedMmBertEncoder, RoutedMmBertTaskModel
    from src.train_stage3 import (
        _LinearQAHeadAdapter,
        compute_qa_distillation_loss,
        run_stage3_training,
    )
    from src.utils.hf_checkpoint import extract_compact_trainable_state, load_dense_teacher_weights

    torch.manual_seed(7)
    bb_t = TinyModernBertBackbone(vocab_size=2048, hidden_size=128, num_hidden_layers=4)
    freeze_embedding_table(bb_t)
    teacher = RoutedMmBertTaskModel(
        RoutedMmBertEncoder(bb_t, router_type="none", split_layer=2),
        _LinearQAHeadAdapter(128, dropout=0.0),
        task_type="qa",
    )
    teacher_ckpt = tmp_path / "dense_teacher_fp16.pt"
    torch.save(
        extract_compact_trainable_state(teacher, epoch=2, global_step=50, best_metric=0.7992),
        str(teacher_ckpt),
    )

    # 1. Verify load_dense_teacher_weights loads all backbone+head trainable params into routed student
    bb_s = TinyModernBertBackbone(vocab_size=2048, hidden_size=128, num_hidden_layers=4)
    freeze_embedding_table(bb_s)
    student = RoutedMmBertTaskModel(
        RoutedMmBertEncoder(bb_s, router_type="bi_alif", split_layer=2, router_hidden_dim=32, target_tau=0.6),
        _LinearQAHeadAdapter(128, dropout=0.0),
        task_type="qa",
    )
    info = load_dense_teacher_weights(student, teacher_ckpt)
    assert info["loaded_params"] > 0
    assert info["missing_non_router"] == []
    assert info["unexpected"] == []

    # 2. Verify KD loss has exact 0.0 minimum when student == teacher, and flows finite grads to router & bypass
    ids = torch.randint(4, 200, (2, 32))
    attn = torch.ones(2, 32, dtype=torch.long)
    attn[:, 26:] = 0  # padding
    prot = torch.zeros(2, 32, dtype=torch.long)
    prot[:, :6] = 1
    with torch.no_grad():
        t_out = teacher(input_ids=ids, attention_mask=attn)
    zero_kd, zero_hid = compute_qa_distillation_loss(t_out, t_out, attn, temperature=2.0, hidden_beta=0.1)
    assert float(zero_kd.item()) < 1e-5
    assert float(zero_hid.item()) < 1e-5

    s_out = student(
        input_ids=ids,
        attention_mask=attn,
        protected_mask=prot,
        start_positions=torch.tensor([8, 0]),
        end_positions=torch.tensor([12, 0]),
        is_impossible=torch.tensor([0.0, 1.0]),
    )
    logit_kd, hid_loss = compute_qa_distillation_loss(s_out, t_out, attn, temperature=2.0, hidden_beta=0.1)
    assert torch.isfinite(logit_kd) and float(logit_kd.item()) >= 0.0
    assert torch.isfinite(hid_loss) and float(hid_loss.item()) >= 0.0
    total = 0.5 * s_out["task_loss"] + 0.5 * logit_kd + 0.1 * hid_loss + s_out["rate_loss"]
    total.backward()
    router_grads = [p.grad for n, p in student.named_parameters() if ".router." in n and p.grad is not None]
    bypass_grads = [p.grad for n, p in student.named_parameters() if ".residual_bypass." in n and p.grad is not None]
    assert len(router_grads) > 0 and all(torch.isfinite(g).all() for g in router_grads)
    assert len(bypass_grads) > 0 and all(torch.isfinite(g).all() for g in bypass_grads)

    # 3. End-to-end Stage 3 Plug-and-Play Frozen-Backbone dry-run with Warm-Start + KD + Tau Annealing + Epoch-0 Eval
    out_dir = tmp_path / "stage3_pnp_dry"
    args = argparse.Namespace(
        task="tydiqa_ar",
        router_type="bi_lif",
        head_type="linear",
        config=None,
        router_config="configs/stage3_router.yaml",
        hardware_config="configs/kaggle_t4x2.yaml",
        model_name_or_path=None,
        attn_implementation="sdpa",
        freeze_embeddings=True,
        gradient_checkpointing=False,
        fp16=False,
        split_layer=2,
        router_hidden_dim=32,
        target_tau=0.6,
        lambda_rate=0.05,
        routing_mode="packed",
        upper_local_mask_mode="distance_based",
        max_length=64,
        epochs=1,
        batch_size=2,
        grad_accum=1,
        lr=3e-4,
        head_lr=3e-4,
        seed=42,
        output_dir=str(out_dir),
        resume_from=None,
        save_steps=0,
        save_checkpoints=False,
        hf_backup_repo=None,
        init_from_dense=str(teacher_ckpt),
        freeze_backbone_for_router=True,
        eval_before_train=True,
        distill_alpha=0.7,
        distill_temp=2.0,
        distill_hidden_beta=0.5,
        tau_anneal_epochs=0.25,
        dry_run=True,
        tiny_dummy_model=True,
    )
    metrics = run_stage3_training(args)
    assert metrics["init_from_dense"] is True
    assert metrics["distill_alpha"] == 0.7
    assert (out_dir / "metrics_epoch_0_zeroshot.json").exists()
    assert (out_dir / "metrics_epoch_1.json").exists()


def test_hpc_robustness_runner_dummy(tmp_path: Path):
    """Verify zero-disk Arabic Orthographic Noise robustness runner end-to-end on synthetic QA & NER."""
    import argparse
    from src.eval.run_hpc_robustness import main as run_robustness_main

    args = argparse.Namespace(
        hf_repo="dummy/repo",
        model_name_or_path="dummy",
        tasks=["wojood", "tydiqa"],
        noise_levels=[0.0, 0.10],
        qa_max_length=128,
        qa_batch_size=4,
        ner_batch_size=4,
        seed=42,
        output_dir=str(tmp_path),
        tiny_dummy_model=True,
    )
    res = run_robustness_main(args)
    assert "wojood" in res and "tydiqa" in res
    assert (tmp_path / "hpc_robustness_wojood.json").exists()
    assert (tmp_path / "hpc_robustness_tydiqa.json").exists()
    assert len(res["tydiqa"]["models"]["dense_none"]["curve"]) == 2
    assert len(res["wojood"]["models"]["wojood_multi_alif"]["curve"]) == 2


def test_decisive_snn_falsification_controls_and_math_audit(tmp_path: Path):
    """Verify the 3 decisive SNN falsification modes + 3 math audit fixes."""
    import argparse
    import torch
    from src.models.snn.alif_layers import (
        BidirectionalALIFLayer,
        FastSigmoidSurrogate,
        UnidirectionalALIFLayer,
    )
    from src.models.snn.bialif_router import BiALIFTokenRouter
    from src.models.heads.control_heads import build_stage2_ner_head, count_trainable_params
    from src.train_stage2 import run_stage2_training

    torch.manual_seed(0)
    x = torch.randn(2, 12, 32, requires_grad=True)
    attn = torch.ones(2, 12, dtype=torch.long)
    attn[0, 8:] = 0  # trailing padding

    # 1. FastSigmoid 0.5 derivative parity
    z = torch.zeros(4, requires_grad=True)
    FastSigmoidSurrogate.apply(z, 2.0).sum().backward()
    assert torch.allclose(z.grad, torch.full_like(z, 0.5), atol=1e-6)

    # 2. Strictly positive theta_0 clamp even if parameter pushed negative
    layer_hard = UnidirectionalALIFLayer(32, 16, spike_mode="hard", use_jit=False)
    with torch.no_grad():
        layer_hard.theta_0.fill_(-5.0)
    _, _, theta_eff, _ = layer_hard.get_effective_params()
    assert float(theta_eff.min().item()) >= 1e-3 - 1e-6

    # 3. Continuous-Soft-ALIF emits smooth non-binary activations in (0, 1) & backward padding is strictly zeroed
    bi_soft = BidirectionalALIFLayer(32, 16, spike_mode="continuous_soft", use_jit=True)
    out_soft = bi_soft(x, attention_mask=attn)
    s_soft, u_soft, m_soft = out_soft["spikes"], out_soft["membranes"], out_soft["margins"]
    s_valid = s_soft[0, :8]
    assert ((s_valid > 0.0) & (s_valid < 1.0)).any(), "continuous_soft must emit non-binary values in (0, 1)"
    assert torch.allclose(s_soft[0, 8:], torch.zeros_like(s_soft[0, 8:]), atol=1e-6)
    assert torch.allclose(u_soft[0, 8:], torch.zeros_like(u_soft[0, 8:]), atol=1e-6)
    assert torch.allclose(m_soft[0, 8:], torch.zeros_like(m_soft[0, 8:]), atol=1e-6)

    # 4. State-Reset-ALIF has zero cross-token state carry-over
    uni_reset = UnidirectionalALIFLayer(32, 16, spike_mode="state_reset", use_jit=False)
    x1 = torch.randn(1, 10, 32)
    x2 = x1.clone()
    x2[0, 0, :] += 50.0  # massive perturbation at t=0
    s1, u1, _ = uni_reset(x1)
    s2, u2, _ = uni_reset(x2)
    assert torch.allclose(u1[0, 5], u2[0, 5], atol=1e-6), "state_reset must have zero temporal carry-over"
    assert torch.allclose(s1[0, 5], s2[0, 5], atol=1e-6)

    # 5. Exact parameter parity across all 4 falsification variants on NER head & BiALIF router
    ner_hard, _ = build_stage2_ner_head("multi_alif", 64, 10, branch_hidden_dim=16, fused_dim=32, spike_mode="hard", readout_mode="both")
    ner_soft, _ = build_stage2_ner_head("multi_alif", 64, 10, branch_hidden_dim=16, fused_dim=32, spike_mode="continuous_soft", readout_mode="both")
    ner_spk, _ = build_stage2_ner_head("multi_alif", 64, 10, branch_hidden_dim=16, fused_dim=32, spike_mode="hard", readout_mode="spikes_only")
    ner_rst, _ = build_stage2_ner_head("multi_alif", 64, 10, branch_hidden_dim=16, fused_dim=32, spike_mode="state_reset", readout_mode="both")
    p_ref = count_trainable_params(ner_hard)
    assert count_trainable_params(ner_soft) == p_ref
    assert count_trainable_params(ner_spk) == p_ref
    assert count_trainable_params(ner_rst) == p_ref

    rt_hard = BiALIFTokenRouter(64, 16, spike_mode="hard", readout_mode="both")
    rt_soft = BiALIFTokenRouter(64, 16, spike_mode="continuous_soft", readout_mode="both")
    rt_spk = BiALIFTokenRouter(64, 16, spike_mode="hard", readout_mode="spikes_only")
    rt_rst = BiALIFTokenRouter(64, 16, spike_mode="state_reset", readout_mode="both")
    pr_ref = sum(p.numel() for p in rt_hard.parameters())
    assert sum(p.numel() for p in rt_soft.parameters()) == pr_ref
    assert sum(p.numel() for p in rt_spk.parameters()) == pr_ref
    assert sum(p.numel() for p in rt_rst.parameters()) == pr_ref

    # Verify gradients flow cleanly in spikes_only router mode
    h_in = torch.randn(2, 12, 64, requires_grad=True)
    prot = torch.zeros(2, 12, dtype=torch.long)
    prot[:, 0] = 1
    r_out = rt_spk(h_in, attn, protected_mask=prot)
    (r_out["scores"].sum() + r_out["rate_loss"]).backward()
    assert h_in.grad is not None and torch.isfinite(h_in.grad).all()

    # 6. End-to-end Stage 2 dry-run with continuous_soft + eval_arabic_noise=True writes robustness_noise.json
    out_dir = tmp_path / "stage2_falsify_dry"
    args = argparse.Namespace(
        task="wojood_ner",
        head_type="multi_alif",
        config=None,
        snn_config="configs/stage2_alif.yaml",
        hardware_config="configs/kaggle_t4x2.yaml",
        model_name_or_path=None,
        attn_implementation="sdpa",
        freeze_embeddings=True,
        gradient_checkpointing=False,
        fp16=False,
        ner_mode="nested",
        max_length=64,
        epochs=1,
        batch_size=2,
        grad_accum=1,
        lr=2e-5,
        head_lr=2e-4,
        branch_hidden_dim=16,
        fused_dim=32,
        surrogate_type="atan",
        surrogate_alpha=2.0,
        chunk_size=32,
        focal_gamma=1.0,
        gamma_warmup=True,
        alif_spike_mode="continuous_soft",
        alif_readout_mode="both",
        eval_arabic_noise=True,
        seed=42,
        output_dir=str(out_dir),
        resume_from=None,
        save_checkpoints=False,
        hf_backup_repo=None,
        dry_run=True,
        tiny_dummy_model=True,
    )
    run_stage2_training(args)
    assert (out_dir / "robustness_noise.json").exists()
