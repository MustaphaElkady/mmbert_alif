"""Stage 1 Unit & Smoke Tests for mmBERT Arabic NLP Baseline.

Verifies:
1. Wojood Flat & Nested NER tokenization, subword alignment, and span decoding.
2. TyDi QA UTF-8 byte-to-char offset conversion for Arabic & sliding-window chunking (HasAns/NoAns).
3. Dynamic architecture inspection, Flash Attention 2 rejection on T4, and frozen-embedding
   gradient check (zero grad on `tok_embeddings`, non-zero grads in encoder layers even with
   gradient checkpointing enabled).
4. Forward/backward pass under FP16 AMP (CUDA) or FP32 (CPU) for NER and QA models.
5. Arabic NER metrics (Flat F1, Nested F1, Partial Boundary Error Rate), Arabic-normalized
   QA EM/F1 (HasAns vs NoAns), and Expected Calibration Error (ECE).
6. End-to-end 10-step `--dry_run` training, epoch checkpointing, and JSON metric logging.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
import torch

from src.data.qa_loader import (
    ArabicQADataset,
    create_synthetic_qa_examples,
    parse_tydiqa_record,
    qa_collate_fn,
    utf8_byte_to_char_offset,
)
from src.data.simple_tokenizer import SimpleArabicTokenizer
from src.data.wojood_loader import (
    WojoodDataset,
    create_synthetic_wojood_examples,
    decode_multilabel_bio_to_spans,
    wojood_collate_fn,
)
from src.metrics.arabic_metrics import (
    compute_ece,
    compute_ner_metrics,
    compute_qa_metrics,
    normalize_arabic_text,
)
from src.models.mmbert_baseline import (
    MmBertForExtractiveQA,
    MmBertForNestedNER,
    TinyModernBertBackbone,
    enable_gradient_checkpointing_safe,
    freeze_embedding_table,
    inspect_mmbert_architecture,
    load_mmbert_backbone,
)
from src.train_baseline import create_grad_scaler, get_amp_autocast, run_training


def test_wojood_tokenization_and_subword_alignment() -> None:
    tokenizer = SimpleArabicTokenizer(vocab_size=2048)
    examples, schema = create_synthetic_wojood_examples(num_examples=8, ner_mode="nested")
    ds = WojoodDataset(examples, tokenizer, schema, max_length=128, label_all_tokens=False)

    item = ds[0]
    assert item["input_ids"].ndim == 1
    assert item["labels"].shape == (item["input_ids"].size(0), schema.num_labels)
    assert item["loss_mask"].sum().item() == len(examples[0].tokens)

    # Verify nested overlapping entities coexist on the SAME token as multi-hot labels
    # Template 0: "جامعة بيرزيت" -> ORG (1, 3) and GPE (2, 3) overlap at word index 2 ("بيرزيت")
    word2_first_tok = item["word_ids"].index(2)
    assert item["labels"][word2_first_tok].sum().item() >= 2.0
    assert item["labels"][word2_first_tok, schema.label2id["I-ORG"]].item() == 1.0
    assert item["labels"][word2_first_tok, schema.label2id["B-GPE"]].item() == 1.0

    # Perfect probabilities equal to gold labels must decode back to exact nested gold spans
    decoded = decode_multilabel_bio_to_spans(
        probs=item["labels"],
        word_ids=item["word_ids"],
        num_words=item["num_words"],
        id2label=schema.id2label,
        threshold=0.5,
    )
    assert set(decoded) == set(item["gold_spans"])

    batch = wojood_collate_fn([ds[0], ds[1]], pad_token_id=tokenizer.pad_token_id)
    assert batch["input_ids"].shape[0] == 2
    assert batch["labels"].shape[2] == schema.num_labels


def test_qa_utf8_byte_offsets_and_sliding_window() -> None:
    # Arabic chars are 2 bytes in UTF-8; verify exact byte-to-char mapping & full TyDi QA record parsing
    context = "تأسست جَامِعَةُ بيرزيت في فلسطين عام 1924 وتعد من أعرق الجامعات."
    ground_truth = "فلسطين"
    char_start = context.index(ground_truth)
    char_end = char_start + len(ground_truth)
    byte_start = len(context[:char_start].encode("utf-8"))
    byte_end = len(context[:char_end].encode("utf-8"))

    assert byte_start != char_start  # Confirms multi-byte UTF-8 shift
    assert utf8_byte_to_char_offset(context, byte_start) == char_start
    assert utf8_byte_to_char_offset(context, byte_end) == char_end
    assert context[utf8_byte_to_char_offset(context, byte_start) : utf8_byte_to_char_offset(context, byte_end)] == ground_truth
    assert utf8_byte_to_char_offset(context, -1) == -1

    # Verify raw TyDi QA primary_task record parsing extracts exact Arabic ground-truth text
    raw_tydi_record = {
        "id": "tydi_ar_test_1",
        "language": "arabic",
        "question_text": "أين تقع جامعة بيرزيت؟",
        "document_plaintext": context,
        "annotations": {
            "minimal_answers_start_byte": [byte_start],
            "minimal_answers_end_byte": [byte_end],
        },
    }
    parsed_ex = parse_tydiqa_record(raw_tydi_record)
    assert parsed_ex.is_impossible is False
    assert parsed_ex.answer_texts == [ground_truth]
    assert parsed_ex.answer_starts == [char_start]
    assert parsed_ex.context[parsed_ex.answer_starts[0] : parsed_ex.answer_starts[0] + len(ground_truth)] == ground_truth

    tokenizer = SimpleArabicTokenizer(vocab_size=2048)
    qa_examples = create_synthetic_qa_examples(num_examples=8, long_context=True)
    ds = ArabicQADataset(qa_examples, tokenizer, max_length=128, doc_stride=32, is_training=True)
    assert len(ds) > len(qa_examples)  # Confirms sliding-window chunking created overflow chunks

    has_ans_chunks = [ds[i] for i in range(len(ds)) if ds[i]["is_impossible"].item() == 0.0]
    no_ans_chunks = [ds[i] for i in range(len(ds)) if ds[i]["is_impossible"].item() == 1.0]
    assert len(has_ans_chunks) > 0
    assert len(no_ans_chunks) > 0

    for chunk in has_ans_chunks:
        assert chunk["start_position"].item() <= chunk["end_position"].item()
        assert chunk["start_position"].item() > 0  # Not CLS

    batch = qa_collate_fn([ds[0], ds[1]], pad_token_id=tokenizer.pad_token_id)
    assert batch["input_ids"].shape[0] == 2
    assert batch["is_impossible"].shape == (2,)


def test_dynamic_inspection_t4_guardrails_and_frozen_embedding_grads() -> None:
    # Flash Attention 2 must be rejected for T4 (sm_75)
    with pytest.raises(ValueError, match="Unsupported attn_implementation"):
        load_mmbert_backbone(attn_implementation="flash_attention_2")

    backbone = TinyModernBertBackbone(vocab_size=2048, hidden_size=64, num_hidden_layers=2)
    freeze_info = freeze_embedding_table(backbone)
    enable_gradient_checkpointing_safe(backbone, embeddings_frozen=True)
    arch = inspect_mmbert_architecture(backbone)

    assert arch["embedding_module_name"] == "embeddings.tok_embeddings"
    assert arch["encoder_layers_name"] == "layers"
    assert arch["final_norm_name"] == "final_norm"
    assert arch["num_layers"] == 2
    assert freeze_info["frozen_param_count"] > 0
    assert backbone.embeddings.tok_embeddings.weight.requires_grad is False

    # Verify gradients flow through checkpointed encoder layers while tok_embeddings stays frozen
    model = MmBertForNestedNER(backbone=backbone, num_labels=10, ner_mode="nested")
    model.train()
    input_ids = torch.randint(4, 200, (2, 16))
    attention_mask = torch.ones((2, 16), dtype=torch.long)
    labels = torch.zeros((2, 16, 10), dtype=torch.float32)
    labels[:, 3, 2] = 1.0
    loss_mask = torch.ones((2, 16), dtype=torch.float32)

    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, loss_mask=loss_mask)
    out["loss"].backward()

    assert backbone.embeddings.tok_embeddings.weight.grad is None
    layer0_grads = [p.grad for p in backbone.layers[0].parameters() if p.grad is not None]
    assert len(layer0_grads) > 0
    assert any(g.abs().sum().item() > 0 for g in layer0_grads)
    assert model.classifier.weight.grad is not None
    assert model.classifier.weight.grad.abs().sum().item() > 0


def test_forward_backward_fp16_safe_ner_and_qa() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"

    # 1. Nested NER forward/backward
    ner_backbone = TinyModernBertBackbone(vocab_size=2048, hidden_size=64, num_hidden_layers=2)
    freeze_embedding_table(ner_backbone)
    ner_model = MmBertForNestedNER(ner_backbone, num_labels=12, ner_mode="nested").to(device)
    scaler = create_grad_scaler(device, use_fp16)

    input_ids = torch.randint(4, 200, (2, 24), device=device)
    attention_mask = torch.ones((2, 24), dtype=torch.long, device=device)
    labels = torch.zeros((2, 24, 12), dtype=torch.float32, device=device)
    labels[:, 4, 1] = 1.0
    loss_mask = torch.ones((2, 24), dtype=torch.float32, device=device)

    with get_amp_autocast(device, use_fp16):
        ner_out = ner_model(input_ids, attention_mask, labels=labels, loss_mask=loss_mask)
    assert torch.isfinite(ner_out["loss"])
    scaler.scale(ner_out["loss"]).backward()
    assert ner_backbone.embeddings.tok_embeddings.weight.grad is None

    # 2. Extractive QA (Start/End + NoAns with class-weighted pos_weight for ArabicaQA imbalance)
    qa_backbone = TinyModernBertBackbone(vocab_size=2048, hidden_size=64, num_hidden_layers=2)
    freeze_embedding_table(qa_backbone)
    qa_model = MmBertForExtractiveQA(qa_backbone, no_ans_loss_weight=1.0, no_ans_pos_weight=10.0).to(device)

    start_pos = torch.tensor([5, 0], dtype=torch.long, device=device)
    end_pos = torch.tensor([8, 0], dtype=torch.long, device=device)
    is_imp = torch.tensor([0.0, 1.0], dtype=torch.float32, device=device)

    with get_amp_autocast(device, use_fp16):
        qa_out = qa_model(
            input_ids,
            attention_mask,
            start_positions=start_pos,
            end_positions=end_pos,
            is_impossible=is_imp,
        )
    assert torch.isfinite(qa_out["loss"])
    assert qa_out["no_ans_logit"].shape == (2,)
    scaler.scale(qa_out["loss"]).backward()
    assert qa_backbone.embeddings.tok_embeddings.weight.grad is None


def test_arabic_metrics_ner_qa_and_ece() -> None:
    # 1. Arabic normalization
    assert normalize_arabic_text("أَعْلَنَتْ جَامِعَةُ بِيرْزَيْتَ!") == normalize_arabic_text("اعلنت جامعه بيرزيت")

    # 2. NER metrics: 1 exact outer match, 1 partial boundary error on nested span
    gold = [[(1, 4, "ORG"), (2, 4, "GPE")]]
    pred = [[(1, 4, "ORG"), (2, 3, "GPE")]]  # GPE end boundary shifted by 1 token
    ner_res = compute_ner_metrics(gold, pred)

    assert ner_res["flat_micro_f1"] == 1.0
    assert ner_res["nested_micro_f1"] == pytest.approx(0.5, abs=1e-5)
    assert ner_res["partial_boundary_errors"] == 1.0
    assert ner_res["partial_boundary_error_rate"] == pytest.approx(0.5, abs=1e-5)
    assert ner_res["end_only_boundary_errors"] == 1.0

    # 3. QA metrics: HasAns + NoAns
    refs = [
        {"id": "1", "answers": ["القاهرة"], "is_impossible": False},
        {"id": "2", "answers": [], "is_impossible": True},
        {"id": "3", "answers": [], "is_impossible": True},
    ]
    preds = [
        {"id": "1", "prediction_text": "القاهره"},  # Matches after Arabic normalization
        {"id": "2", "prediction_text": ""},         # Correct NoAns abstention
        {"id": "3", "prediction_text": "عمان"},     # False positive answer on NoAns
    ]
    qa_res = compute_qa_metrics(preds, refs)
    assert qa_res["has_ans_em"] == 1.0
    assert qa_res["has_ans_f1"] == 1.0
    assert qa_res["no_ans_em"] == pytest.approx(0.5, abs=1e-5)
    assert qa_res["no_ans_f1"] == pytest.approx(2.0 / 3.0, abs=1e-4)

    # 4. ECE
    ece_perfect = compute_ece([1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], n_bins=10)
    assert ece_perfect["ece"] == pytest.approx(0.0, abs=1e-6)
    ece_miscalibrated = compute_ece([0.9, 0.9, 0.9, 0.9], [0.0, 0.0, 0.0, 0.0], n_bins=10)
    assert ece_miscalibrated["ece"] == pytest.approx(0.9, abs=1e-6)


def test_dry_run_end_to_end_checkpoint_and_json_logs(tmp_path: Path) -> None:
    for task in ("wojood_ner", "arabicaqa"):
        out_dir = tmp_path / f"dry_{task}"
        args = argparse.Namespace(
            task=task,
            config=None,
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
            seed=42,
            output_dir=str(out_dir),
            resume_from=None,
            dry_run=True,
            tiny_dummy_model=True,
        )
        metrics = run_training(args)
        assert metrics["epoch"] == 1
        assert (out_dir / "latest_checkpoint.pt").exists()
        assert (out_dir / "best_checkpoint.pt").exists()
        assert (out_dir / "architecture_summary.json").exists()
        assert (out_dir / "metrics_history.json").exists()

        with open(out_dir / "metrics_history.json", "r", encoding="utf-8") as f:
            hist = json.load(f)
        assert len(hist) == 1
        assert "ece" in hist[0]
        if task == "arabicaqa":
            assert "best_no_ans_threshold" in hist[0]
            assert "tuned_f1" in hist[0]
