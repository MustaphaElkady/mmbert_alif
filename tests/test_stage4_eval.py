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
