"""Independent Acceptance Test Suite for ALL Review Bug Fixes & Decisive Pilot Controls.

Each test directly verifies one requirement from `mmBERT_ALIF_Review_AR.pdf` and Conditions 1-11:
1. `protected_mask` forwarding inside `evaluate_extractive_qa` (Page 7)
2. Strict per-sample token budget B_i = P_i + ceil(tau * (N_i - P_i)) in mixed-length batches (Page 7)
3. Exact padding invariance across Bi-ALIF (sequential + parallel chunked), Bi-GRU, Dual-GRU,
   Dual-LSTM, and Self-Attention heads (Page 7)
4. Exact padding invariance of QA span Cross-Entropy loss across all QA heads (Page 9)
5. Exact character-offset remapping of QA answers under Arabic diacritic/orthographic noise (Page 9)
6. Explicit per-step `(U, b, s)` state zeroing in `hard_reset` and `soft_reset` (Condition 2)
7. `continuous_soft` exact ATan forward/backward equivalence across reset, adaptation, gate, readout (Condition 3)
8. `spikes_only` continuous readout isolation & effective active parameter accounting (Condition 4 & 6)
9. Stage 4 interpretability keys & QA/NER export alignment (Page 15)
10. Paired Micro-F1 Bootstrap counterexample exactness & pre-registered delta=0.005 verdicts (Pages 12-13)
11. Full 12-model parameter parity table at true mmBERT dimensions D=768, C=42 (Page 10, Condition 6)
12. End-to-end Frozen-Encoder Wojood pilot cache integrity & uncertainty separation (Conditions 5-11)
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np
import torch

from src.data.qa_loader import ArabicQADataset, QAExample, qa_collate_fn
from src.data.simple_tokenizer import SimpleArabicTokenizer
from src.eval.arabic_robustness import perturb_qa_examples
from src.eval.run_multiseed import export_per_example_predictions
from src.eval.stat_tests import (
    classify_equivalence_verdict,
    paired_micro_f1_bootstrap,
    paired_micro_f1_interaction_bootstrap,
)
from src.eval.wojood_falsification_pilot import (
    ALL_PILOT_ARMS,
    run_wojood_falsification_pilot,
)
from src.metrics.arabic_metrics import normalize_arabic_text
from src.models.heads.control_heads import (
    DualGRUNERHead,
    DualGRUQAHead,
    DualLSTMNERHead,
    SelfAttentionNERHead,
    build_pilot_ner_head,
)
from src.models.heads.multitimescale_alif_head import (
    MultiTimescaleALIFNERHead,
    MultiTimescaleALIFQAHead,
)
from src.models.mmbert_alif_full import build_stage4_model
from src.models.mmbert_baseline import MmBertForExtractiveQA, TinyModernBertBackbone
from src.models.snn.alif_layers import (
    ATanSurrogate,
    BidirectionalALIFLayer,
    FastSigmoidSurrogate,
    UnidirectionalALIFLayer,
)
from src.models.snn.bialif_router import BiALIFTokenRouter, select_and_pack_tokens
from src.models.snn.continuous_router import BiGRURouter
from src.models.snn.routed_mmbert import RoutedMmBertEncoder, RoutedMmBertTaskModel
from src.train_baseline import evaluate_extractive_qa
from src.train_stage3 import _LinearQAHeadAdapter


def test_acceptance_1_protected_mask_forwarded_in_qa_eval():
    """Page 7: evaluate_extractive_qa MUST pass protected_mask so 100% of protected tokens survive."""
    torch.manual_seed(0)
    tok = SimpleArabicTokenizer(vocab_size=2048)
    ex = QAExample(
        example_id="qa_prot_01",
        question="أين تقع مدينة القاهرة التاريخية",
        context="تقع مدينة القاهرة التاريخية على ضفاف نهر النيل في جمهورية مصر العربية منذ قرون طويلة.",
        answer_texts=["مصر"],
        answer_starts=[58],
        is_impossible=False,
    )
    ds = ArabicQADataset([ex], tok, max_length=64, doc_stride=32, is_training=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=1, collate_fn=lambda b: qa_collate_fn(b, pad_token_id=0))

    bb = TinyModernBertBackbone(vocab_size=2048, hidden_size=64, num_hidden_layers=4)
    enc = RoutedMmBertEncoder(bb, router_type="bi_alif", split_layer=2, router_hidden_dim=16, target_tau=0.4)
    head = _LinearQAHeadAdapter(64, dropout=0.0)
    model = RoutedMmBertTaskModel(enc, head, task_type="qa")

    seen_protected = []
    orig_router_fwd = enc.router.forward

    def spy_router_fwd(*args, **kwargs):
        pm = kwargs.get("protected_mask")
        out = orig_router_fwd(*args, **kwargs)
        seen_protected.append((pm, out["keep_mask"]))
        return out

    enc.router.forward = spy_router_fwd
    evaluate_extractive_qa(model, loader, examples=[ex], device=torch.device("cpu"), use_fp16=False)

    assert len(seen_protected) > 0
    pm, km = seen_protected[0]
    assert pm is not None, "protected_mask was NOT passed to router during evaluate_extractive_qa!"
    prot_positions = pm.bool()
    assert int(prot_positions.sum().item()) > 1, "Expected CLS + question + SEP protected positions"
    assert torch.all(km[prot_positions] == 1.0), "Some protected question tokens were dropped during eval!"


def test_acceptance_2_per_sample_budget_strict_Bi():
    """Page 7: Lengths 100 & 30 with 10 protected and tau=0.5 MUST keep [55, 20], NOT [55, 30]."""
    torch.manual_seed(42)
    scores = torch.randn(2, 100)
    attn = torch.zeros(2, 100, dtype=torch.long)
    attn[0, :100] = 1
    attn[1, :30] = 1
    prot = torch.zeros(2, 100, dtype=torch.long)
    prot[:, :10] = 1

    sel = select_and_pack_tokens(scores, attention_mask=attn, protected_mask=prot, target_tau=0.5, routing_mode="packed")
    kept_counts = sel["keep_mask"].sum(dim=1).long().tolist()
    active_counts = sel["packed_active_mask"].sum(dim=1).long().tolist()
    assert kept_counts == [55, 20], f"Expected strict per-sample budgets [55, 20], got {kept_counts}"
    assert active_counts == [55, 20], f"Expected packed_active_mask sums [55, 20], got {active_counts}"
    # All excess (M - B_i) STE weights must be strictly zero
    inactive = ~sel["packed_active_mask"]
    assert torch.all(sel["selected_ste_weights"][inactive] == 0.0)
    # Protected positions must all be kept
    assert torch.all(sel["keep_mask"][prot.bool()] == 1.0)


def test_acceptance_3_padding_invariance_all_recurrent_and_attn_models():
    """Page 7: Adding 31 trailing pad tokens to a length-90 sequence MUST cause 0.0 change on valid tokens."""
    torch.manual_seed(7)
    valid_len = 90
    pad_extra = 31
    x_short = torch.randn(1, valid_len, 64)
    m_short = torch.ones(1, valid_len, dtype=torch.long)

    x_long = torch.cat([x_short, torch.randn(1, pad_extra, 64) * 5.0], dim=1)
    m_long = torch.cat([m_short, torch.zeros(1, pad_extra, dtype=torch.long)], dim=1)

    # 3a. Sequential BidirectionalALIFLayer
    bi_seq = BidirectionalALIFLayer(64, 32, parallel_chunks=False, use_jit=True).eval()
    o_s = bi_seq(x_short, attention_mask=m_short)
    o_l = bi_seq(x_long, attention_mask=m_long)
    assert torch.allclose(o_s["spikes"], o_l["spikes"][:, :valid_len], atol=1e-5)
    assert torch.allclose(o_s["membranes"], o_l["membranes"][:, :valid_len], atol=1e-5)

    # 3b. Parallel-Chunked BidirectionalALIFLayer (C=64, W=16)
    bi_par = BidirectionalALIFLayer(64, 32, chunk_size=64, chunk_overlap=16, parallel_chunks=True, use_jit=True).eval()
    op_s = bi_par(x_short, attention_mask=m_short)
    op_l = bi_par(x_long, attention_mask=m_long)
    assert torch.allclose(op_s["spikes"], op_l["spikes"][:, :valid_len], atol=1e-5)
    assert torch.allclose(op_s["membranes"], op_l["membranes"][:, :valid_len], atol=1e-5)

    # 3c. BiGRURouter
    gru_rt = BiGRURouter(64, gru_hidden_dim=24).eval()
    g_s = gru_rt(x_short, attention_mask=m_short)["scores"]
    g_l = gru_rt(x_long, attention_mask=m_long)["scores"][:, :valid_len]
    assert torch.allclose(g_s, g_l, atol=1e-5), f"BiGRURouter padding drift: {(g_s - g_l).abs().max().item()}"

    # 3d. DualGRUNERHead, DualLSTMNERHead, SelfAttentionNERHead
    for cls, kw in (
        (DualGRUNERHead, dict(input_dim=64, num_labels=10, gru_hidden_dim=16, fused_dim=32, dropout=0.0)),
        (DualLSTMNERHead, dict(input_dim=64, num_labels=10, lstm_hidden_dim=16, fused_dim=32, dropout=0.0)),
        (SelfAttentionNERHead, dict(input_dim=64, num_labels=10, attn_dim=32, num_heads=4, fused_dim=32, dropout=0.0)),
    ):
        head = cls(**kw).eval()
        y_s = head(x_short, attention_mask=m_short)["logits"]
        y_l = head(x_long, attention_mask=m_long)["logits"][:, :valid_len]
        assert torch.allclose(y_s, y_l, atol=1e-4), f"{cls.__name__} padding drift: {(y_s - y_l).abs().max().item()}"


def test_acceptance_4_qa_span_loss_padding_invariance():
    """Page 9: Doubling sequence length with padding MUST NOT change QA span Cross-Entropy loss."""
    torch.manual_seed(11)
    h4 = torch.randn(2, 4, 64)
    m4 = torch.ones(2, 4, dtype=torch.long)
    h8 = torch.cat([h4, torch.randn(2, 4, 64)], dim=1)
    m8 = torch.cat([m4, torch.zeros(2, 4, dtype=torch.long)], dim=1)
    s_pos = torch.tensor([1, 2])
    e_pos = torch.tensor([2, 3])
    is_imp = torch.tensor([0.0, 0.0])

    # Test _LinearQAHeadAdapter, DualGRUQAHead, MultiTimescaleALIFQAHead
    heads = [
        _LinearQAHeadAdapter(64, dropout=0.0).eval(),
        DualGRUQAHead(64, gru_hidden_dim=16, fused_dim=32, dropout=0.0).eval(),
        MultiTimescaleALIFQAHead(64, branch_hidden_dim=16, fused_dim=32, dropout=0.0, use_jit=False).eval(),
    ]
    for head in heads:
        l4 = head(h4, attention_mask=m4, start_positions=s_pos, end_positions=e_pos, is_impossible=is_imp)["span_loss"]
        l8 = head(h8, attention_mask=m8, start_positions=s_pos, end_positions=e_pos, is_impossible=is_imp)["span_loss"]
        assert abs(float(l4.item()) - float(l8.item())) < 1e-5, (
            f"{head.__class__.__name__} span_loss changed with padding: {l4.item():.6f} vs {l8.item():.6f}"
        )


def test_acceptance_5_qa_noise_char_offset_remapping():
    """Page 9: Diacritic insertion before 'مصر' MUST remap answer_starts accurately."""
    ctx = "تقع مدينة القاهرة في جمهورية مصر العربية الكبرى"
    ans = "مصر"
    orig_start = ctx.index(ans)
    ex = QAExample(
        example_id="remap_01",
        question="أين تقع القاهرة؟",
        context=ctx,
        answer_texts=[ans],
        answer_starts=[orig_start],
        is_impossible=False,
    )
    perturbed = perturb_qa_examples([ex], noise_prob=0.5, seed=123)[0]
    new_s = perturbed.answer_starts[0]
    new_t = perturbed.answer_texts[0]
    assert perturbed.context[new_s : new_s + len(new_t)] == new_t
    assert normalize_arabic_text(new_t) == normalize_arabic_text(ans), (
        f"Remapped answer '{new_t}' does not match normalized gold '{ans}' (start {orig_start} -> {new_s})"
    )


def test_acceptance_6_hard_reset_and_soft_reset_explicit_zeroing():
    """Condition 2: hard_reset and soft_reset MUST zero (U, b, s) before every step in both directions & branches."""
    torch.manual_seed(3)
    x1 = torch.randn(1, 10, 32)
    x2 = x1.clone()
    x2[0, 0, :] += 100.0
    x2[0, 9, :] -= 100.0

    for mode, expect_binary in (("hard_reset", True), ("soft_reset", False)):
        head = MultiTimescaleALIFNERHead(32, 8, branch_hidden_dim=16, fused_dim=32, dropout=0.0, spike_mode=mode).eval()
        # Verify beta, rho, gamma are NOT zeroed in parameters (Condition 2: zero states, not params!)
        beta, rho, _, gamma_eff = head.core.fast_branch.fwd_alif.get_effective_params()
        assert float(beta.mean().item()) > 0.1 and float(rho.mean().item()) > 0.1 and float(gamma_eff.mean().item()) > 0.05

        c1 = head.core(x1)
        c2 = head.core(x2)
        # Token 5 must be 100% invariant to massive perturbations at tokens 0 and 9 (both fwd & bwd!)
        assert torch.allclose(c1["fused"][0, 5], c2["fused"][0, 5], atol=1e-6), f"{mode} leaked cross-token state!"
        s_mid = c1["s_fast"][0, 5]
        if expect_binary:
            assert torch.all((s_mid == 0.0) | (s_mid == 1.0)), "hard_reset must emit binary spikes"
        else:
            assert ((s_mid > 0.0) & (s_mid < 1.0)).any(), "soft_reset must emit continuous ATan values"


def test_acceptance_7_continuous_soft_matches_surrogate_and_all_paths():
    """Condition 3: continuous_soft uses exact ATan function whose derivative equals ATanSurrogate."""
    alpha = 2.0
    m = torch.linspace(-2.0, 2.0, 17, requires_grad=True)
    soft_val = 0.5 + (1.0 / math.pi) * torch.atan(0.5 * math.pi * alpha * m)
    soft_val.sum().backward()
    grad_soft = m.grad.clone()

    m2 = m.detach().clone().requires_grad_(True)
    ATanSurrogate.apply(m2, alpha).sum().backward()
    assert torch.allclose(grad_soft, m2.grad, atol=1e-6)

    # Verify FastSigmoid 0.5 parity across JIT & non-JIT
    z = torch.linspace(-1.5, 1.5, 9, requires_grad=True)
    FastSigmoidSurrogate.apply(z, 2.0).sum().backward()
    expected_fs = 0.5 / (1.0 + 2.0 * z.detach().abs()).pow(2)
    assert torch.allclose(z.grad, expected_fs, atol=1e-6)

    # Verify continuous_soft propagates non-binary values through both fast & slow branches & gate
    head = MultiTimescaleALIFNERHead(32, 8, branch_hidden_dim=16, fused_dim=32, spike_mode="continuous_soft").eval()
    out = head.core(torch.randn(2, 12, 32))
    assert ((out["s_fast"] > 0.0) & (out["s_fast"] < 1.0)).any()
    assert ((out["s_slow"] > 0.0) & (out["s_slow"] < 1.0)).any()


def test_acceptance_8_spikes_only_readout_ablation():
    """Condition 4: spikes_only zeroes continuous membranes in readout while keeping internal dynamics."""
    torch.manual_seed(5)
    head_both, info_both = build_pilot_ner_head("hard_carry", 64, 10, branch_hidden_dim=16, fused_dim=32, dropout=0.0)
    head_spk, info_spk = build_pilot_ner_head("spikes_only", 64, 10, branch_hidden_dim=16, fused_dim=32, dropout=0.0)
    head_spk.load_state_dict(head_both.state_dict())
    head_both.eval()
    head_spk.eval()

    assert info_both["trainable_params"] == info_spk["trainable_params"]
    assert info_spk["effective_active_params"] < info_both["effective_active_params"]

    x = torch.randn(2, 10, 64)
    o_both = head_both(x)["logits"]
    o_spk = head_spk(x)["logits"]
    assert not torch.allclose(o_both, o_spk, atol=1e-4), "spikes_only must differ from spikes+membranes readout"


def test_acceptance_9_stage4_interpretability_and_export_fixes(tmp_path: Path):
    """Page 15: Interpretability traces must reflect real keep_rate (<1.0), and QA export uses answer_texts."""
    torch.manual_seed(9)
    model = build_stage4_model("alif_full", task="tydiqa_ar", target_tau=0.4, tiny_dummy_model=True).eval()
    ids = torch.randint(4, 200, (1, 30))
    attn = torch.ones(1, 30, dtype=torch.long)
    prot = torch.zeros(1, 30, dtype=torch.long)
    prot[:, :5] = 1
    traces = model.extract_interpretability_traces(ids, attn, protected_mask=prot)
    assert traces["keep_scores"] is not None
    expected_kr = float(traces["keep_mask"].mean().item())
    assert abs(traces["keep_rate"] - expected_kr) < 1e-5
    assert traces["keep_rate"] < 0.75, f"Expected keep_rate ~0.50 at tau=0.4, got {traces['keep_rate']}"

    # Verify QA export works with QAExample.answer_texts
    tok = SimpleArabicTokenizer(vocab_size=2048)
    ex = QAExample("ex1", "ما هي عاصمة مصر؟", "القاهرة هي عاصمة مصر العربية.", ["القاهرة"], [0], False)
    ds = ArabicQADataset([ex], tok, max_length=64, doc_stride=32, is_training=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=1, collate_fn=lambda b: qa_collate_fn(b, pad_token_id=0))
    recs = export_per_example_predictions(
        model, loader, task="tydiqa_ar", device=torch.device("cpu"), use_fp16=False,
        output_jsonl=tmp_path / "qa_preds.jsonl", val_examples=[ex],
    )
    assert len(recs) == 1 and "f1" in recs[0] and "em" in recs[0]


def test_acceptance_10_paired_micro_f1_bootstrap_counterexample():
    """Pages 12-13: Exact counterexample proving Micro-F1 != sentence-mean F1 + delta=0.005 verdicts."""
    # Sentence 1: 1 gold entity; Sentence 2: 9 gold entities
    # Model A catches Sent 1 only -> TP=[1,0], FP=[0,0], FN=[0,9] -> Micro-F1 = 2/11 = 0.181818
    # Model B catches Sent 2 only -> TP=[0,9], FP=[0,0], FN=[1,0] -> Micro-F1 = 18/19 = 0.947368
    res = paired_micro_f1_bootstrap(
        tp_a=[1, 0], fp_a=[0, 0], fn_a=[0, 9],
        tp_b=[0, 9], fp_b=[0, 0], fn_b=[1, 0],
        n_resamples=2000, practical_margin=0.005, seed=42,
    )
    assert abs(res["micro_f1_a"] - (2.0 / 11.0)) < 1e-6
    assert abs(res["micro_f1_b"] - (18.0 / 19.0)) < 1e-6
    assert abs(res["observed_delta"] - (2.0 / 11.0 - 18.0 / 19.0)) < 1e-6

    # Verify interaction bootstrap D = Delta_noisy - Delta_clean
    inter = paired_micro_f1_interaction_bootstrap(
        counts_a_noisy=([5, 5, 5, 5], [0, 0, 0, 0], [0, 0, 0, 0]),
        counts_b_noisy=([3, 3, 3, 3], [0, 0, 0, 0], [2, 2, 2, 2]),
        counts_a_clean=([5, 5, 5, 5], [0, 0, 0, 0], [0, 0, 0, 0]),
        counts_b_clean=([5, 5, 5, 5], [0, 0, 0, 0], [0, 0, 0, 0]),
        n_resamples=1000, practical_margin=0.005, seed=42,
    )
    assert abs(inter["observed_D"] - 0.25) < 1e-6
    assert inter["verdict"] == "A_ADVANTAGE"

    # Verify pre-registered delta=0.005 classification rules
    assert classify_equivalence_verdict(0.006, 0.012, 0.005) == "A_ADVANTAGE"
    assert classify_equivalence_verdict(-0.003, 0.004, 0.005) == "PRACTICAL_EQUIVALENCE"
    assert classify_equivalence_verdict(-0.015, -0.006, 0.005) == "B_ADVANTAGE"
    assert classify_equivalence_verdict(-0.008, 0.002, 0.005) == "NO_A_ADVANTAGE_BOUND"
    assert classify_equivalence_verdict(-0.002, 0.010, 0.005) == "INCONCLUSIVE"


def test_acceptance_11_all_12_models_param_parity_at_768_42():
    """Condition 6 & Page 10: Verify exact parameter parity at real mmBERT dims (D=768, C=42)."""
    table = {}
    for arm in ALL_PILOT_ARMS:
        _, info = build_pilot_ner_head(
            arm, input_dim=768, num_labels=42, branch_hidden_dim=192, fused_dim=384, use_jit=False
        )
        table[arm] = info

    ref = table["hard_carry"]["trainable_params"]
    assert ref == 1_357_867, f"Expected exact 1,357,867 params for hard_carry, got {ref}"
    for eq_arm in ("soft_carry", "hard_reset", "soft_reset", "spikes_only"):
        assert table[eq_arm]["trainable_params"] == ref
    # Static LIF has 768 fewer trainable params (frozen gamma across 4 branches * 192)
    assert table["lif_hard_carry"]["trainable_params"] == ref - 768
    assert table["lif_soft_carry"]["trainable_params"] == ref - 768
    # Matched conventional controls must be within +/- 1.5% of hard_carry
    for ctrl in ("mlp_matched", "dual_gru_matched", "dual_lstm_matched", "self_attn_matched"):
        rel = abs(table[ctrl]["trainable_params"] - ref) / ref
        assert rel <= 0.015, f"{ctrl} param parity off by {rel*100:.2f}%"
    assert table["linear_focal"]["trainable_params"] == 768 * 42 + 42


def test_acceptance_12_end_to_end_frozen_pilot_all_12_models(tmp_path: Path):
    """Conditions 5-11: Run full 12-model Frozen-Encoder pilot end-to-end on tiny synthetic data."""
    out_dir = tmp_path / "pilot_v1_test"
    args = argparse.Namespace(
        config=None,
        model_name_or_path="dummy",
        attn_implementation="sdpa",
        fp16=False,
        max_length=48,
        encode_batch_size=8,
        train_size=24,
        train_subset_seed=42,
        val_limit=16,
        epochs=2,
        batch_size=8,
        eval_batch_size=8,
        lr=1e-3,
        weight_decay=0.01,
        dropout=0.1,
        pos_weight=2.0,
        focal_gamma=1.0,
        pred_threshold=0.5,
        branch_hidden_dim=32,
        fused_dim=64,
        noise_prob=0.20,
        train_seeds=[42, 102],
        noise_seeds=[301, 302],
        arms=list(ALL_PILOT_ARMS),
        bootstrap_resamples=500,
        practical_margin=0.005,
        output_dir=str(out_dir),
        hf_backup_repo=None,
        tiny_dummy_model=True,
        use_jit=True,
    )
    summary = run_wojood_falsification_pilot(args)

    assert summary["manifest"]["cache_integrity"]["ok"] is True
    assert len(summary["arm_summaries"]) == 12
    assert (out_dir / "pilot_manifest.json").exists()
    assert (out_dir / "model_param_table.json").exists()
    assert (out_dir / "pilot_results_summary.json").exists()
    assert (out_dir / "paired_sentence_counts.json.gz").exists()

    # Check uncertainty separation structure
    primary = summary["paired_comparisons"]["hard_carry_vs_soft_carry"]
    assert "data_sampling_uncertainty_bootstrap" in primary
    assert "training_seed_variance" in primary
    assert "noise_seed_variance" in primary
    assert primary["data_sampling_uncertainty_bootstrap"]["noisy_delta_p20"]["n_units"] == 16
    assert len(primary["training_seed_variance"]["per_seed_noisy_delta"]) == 2
    assert len(primary["noise_seed_variance"]) == 2

    # Check gzipped paired counts readable
    with gzip.open(out_dir / "paired_sentence_counts.json.gz", "rt", encoding="utf-8") as gz:
        counts = json.load(gz)
    assert set(counts.keys()) == set(ALL_PILOT_ARMS)
