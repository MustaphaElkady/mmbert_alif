"""Data loaders for Arabic NER (Wojood) and Extractive QA (TyDi QA, ArabicaQA)."""

from src.data.wojood_loader import (
    WOJOOD_ENTITY_TYPES,
    WojoodLabelSchema,
    WojoodDataset,
    load_wojood_splits,
    create_synthetic_wojood_examples,
    decode_multilabel_bio_to_spans,
    decode_flat_bio_to_spans,
    wojood_collate_fn,
)
from src.data.qa_loader import (
    ArabicQADataset,
    utf8_byte_to_char_offset,
    parse_tydiqa_record,
    load_tydiqa_arabic,
    load_arabicaqa,
    create_synthetic_qa_examples,
    qa_collate_fn,
)

__all__ = [
    "WOJOOD_ENTITY_TYPES",
    "WojoodLabelSchema",
    "WojoodDataset",
    "load_wojood_splits",
    "create_synthetic_wojood_examples",
    "decode_multilabel_bio_to_spans",
    "decode_flat_bio_to_spans",
    "wojood_collate_fn",
    "ArabicQADataset",
    "utf8_byte_to_char_offset",
    "load_tydiqa_arabic",
    "load_arabicaqa",
    "create_synthetic_qa_examples",
    "qa_collate_fn",
]
