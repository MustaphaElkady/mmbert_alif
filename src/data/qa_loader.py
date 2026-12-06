"""Data loaders for Arabic Extractive QA:
1. `google-research-datasets/tydiqa` (`primary_task`, Arabic, long-context up to 2048-4096 tokens)
2. `ArabicaQA` (SQuAD v2.0 JSON format supporting both `HasAns` and `NoAns` splits)

Includes UTF-8 byte-to-character offset conversion (critical for multi-byte Arabic text in TyDi QA),
sliding-window chunking with `doc_stride`, and synthetic Arabic QA generation for dry-runs/tests.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


@dataclass
class QAExample:
    """Unified representation of an Arabic extractive QA example (HasAns or NoAns)."""

    example_id: str
    question: str
    context: str
    # Lists of gold answer texts and character start offsets (empty if unanswerable)
    answer_texts: List[str]
    answer_starts: List[int]
    is_impossible: bool


def utf8_byte_to_char_offset(text: str, byte_offset: int) -> int:
    """Convert a UTF-8 byte offset (used by TyDi QA) to a Python string character offset.

    Arabic UTF-8 characters occupy 2 bytes each; indexing Python strings directly by byte
    offset silently misaligns answer spans. This helper decodes the byte prefix safely.
    """
    if byte_offset < 0:
        return -1
    raw_bytes = text.encode("utf-8")
    clamped = min(byte_offset, len(raw_bytes))
    return len(raw_bytes[:clamped].decode("utf-8", errors="ignore"))


def parse_tydiqa_record(row: Dict[str, Any], fallback_id: str = "tydiqa_ar_0") -> QAExample:
    """Convert one raw TyDi QA `primary_task` record (UTF-8 byte offsets) into a `QAExample`."""
    context = str(row.get("document_plaintext", ""))
    question = str(row.get("question_text", ""))
    ex_id = str(row.get("id", fallback_id))
    annotations = row.get("annotations", {}) or {}

    starts_byte = annotations.get("minimal_answers_start_byte", []) or []
    ends_byte = annotations.get("minimal_answers_end_byte", []) or []

    answer_texts: List[str] = []
    answer_starts: List[int] = []

    for sb, eb in zip(starts_byte, ends_byte):
        sb_int, eb_int = int(sb), int(eb)
        if sb_int >= 0 and eb_int > sb_int:
            sc = utf8_byte_to_char_offset(context, sb_int)
            ec = utf8_byte_to_char_offset(context, eb_int)
            span_text = context[sc:ec]
            if span_text.strip():
                answer_texts.append(span_text)
                answer_starts.append(sc)

    return QAExample(
        example_id=ex_id,
        question=question,
        context=context,
        answer_texts=answer_texts,
        answer_starts=answer_starts,
        is_impossible=(len(answer_texts) == 0),
    )


def load_tydiqa_arabic(
    split: str = "train",
    dataset_name: str = "google-research-datasets/tydiqa",
    config_name: str = "primary_task",
    language: str = "arabic",
    keep_unanswerable: bool = True,
    max_samples: Optional[int] = None,
) -> List[QAExample]:
    """Load and filter TyDi QA `primary_task` for Arabic long-context documents."""
    from datasets import load_dataset

    logger.info(
        "Loading TyDi QA '%s' (%s, split=%s, language=%s)...",
        dataset_name,
        config_name,
        split,
        language,
    )
    ds = load_dataset(dataset_name, config_name, split=split)
    ds_ar = ds.filter(lambda row: str(row.get("language", "")).lower() == language.lower())

    examples: List[QAExample] = []
    limit = min(len(ds_ar), max_samples) if max_samples is not None else len(ds_ar)

    for idx in range(limit):
        ex = parse_tydiqa_record(ds_ar[idx], fallback_id=f"tydiqa_ar_{split}_{idx}")
        if ex.is_impossible and not keep_unanswerable:
            continue
        examples.append(ex)

    n_no_ans = sum(1 for e in examples if e.is_impossible)
    logger.info(
        "Loaded TyDi QA Arabic (%s): %d total (%d HasAns, %d NoAns)",
        split,
        len(examples),
        len(examples) - n_no_ans,
        n_no_ans,
    )
    return examples


def parse_squad_v2_json(
    json_path: Path,
    keep_unanswerable: bool = True,
    max_samples: Optional[int] = None,
) -> List[QAExample]:
    """Parse a SQuAD v2.0 / ArabicaQA JSON file into `QAExample` instances."""
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    data_items = payload.get("data", payload if isinstance(payload, list) else [])
    examples: List[QAExample] = []

    for article in data_items:
        paragraphs = article.get("paragraphs", [])
        for para in paragraphs:
            context = str(para.get("context", ""))
            for qa in para.get("qas", []):
                ex_id = str(qa.get("id", f"arabicaqa_{len(examples)}"))
                question = str(qa.get("question", ""))
                raw_answers = qa.get("answers", []) or []
                flag_impossible = bool(qa.get("is_impossible", False))

                answer_texts: List[str] = []
                answer_starts: List[int] = []
                for ans in raw_answers:
                    if isinstance(ans, dict) and ans.get("text"):
                        txt = str(ans["text"])
                        start_idx = int(ans.get("answer_start", context.find(txt)))
                        if start_idx >= 0:
                            answer_texts.append(txt)
                            answer_starts.append(start_idx)

                is_impossible = flag_impossible or (len(answer_texts) == 0)
                if is_impossible and not keep_unanswerable:
                    continue

                examples.append(
                    QAExample(
                        example_id=ex_id,
                        question=question,
                        context=context,
                        answer_texts=answer_texts,
                        answer_starts=answer_starts,
                        is_impossible=is_impossible,
                    )
                )
                if max_samples is not None and len(examples) >= max_samples:
                    return examples

    return examples


def load_arabicaqa(
    split: str = "train",
    data_dir: Optional[str] = "data/arabicaqa",
    file_name: Optional[str] = None,
    hf_fallback: Optional[str] = None,
    keep_unanswerable: bool = True,
    max_samples: Optional[int] = None,
) -> List[QAExample]:
    """Load ArabicaQA split (`train`, `validation`/`val`/`dev`, or `test`) with HasAns + NoAns."""
    candidate_files: List[Path] = []
    if data_dir:
        base = Path(data_dir)
        if file_name:
            candidate_files.append(base / file_name)
        split_aliases = {
            "train": ["train.json", "arabicaqa_train.json"],
            "validation": ["val.json", "dev.json", "validation.json", "arabicaqa_val.json"],
            "val": ["val.json", "dev.json", "validation.json"],
            "test": ["test.json", "arabicaqa_test.json"],
        }
        for fname in split_aliases.get(split, [f"{split}.json"]):
            candidate_files.append(base / fname)

    for path in candidate_files:
        if path.exists():
            logger.info("Loading ArabicaQA (%s) from local JSON: %s", split, path)
            examples = parse_squad_v2_json(
                path, keep_unanswerable=keep_unanswerable, max_samples=max_samples
            )
            n_no_ans = sum(1 for e in examples if e.is_impossible)
            logger.info(
                "Loaded ArabicaQA (%s): %d total (%d HasAns, %d NoAns)",
                split,
                len(examples),
                len(examples) - n_no_ans,
                n_no_ans,
            )
            return examples

    if hf_fallback:
        from datasets import load_dataset

        logger.info("Loading ArabicaQA (%s) from HF fallback '%s'...", split, hf_fallback)
        ds = load_dataset(hf_fallback, split=split)
        examples = []
        limit = min(len(ds), max_samples) if max_samples is not None else len(ds)
        for idx in range(limit):
            row = ds[idx]
            answers = row.get("answers", {}) or {}
            texts = list(answers.get("text", []))
            starts = [int(s) for s in answers.get("answer_start", [])]
            is_imp = bool(row.get("is_impossible", len(texts) == 0))
            if is_imp and not keep_unanswerable:
                continue
            examples.append(
                QAExample(
                    example_id=str(row.get("id", f"arabicaqa_{split}_{idx}")),
                    question=str(row.get("question", "")),
                    context=str(row.get("context", "")),
                    answer_texts=texts,
                    answer_starts=starts,
                    is_impossible=is_imp,
                )
            )
        return examples

    raise FileNotFoundError(
        f"ArabicaQA JSON file not found for split '{split}' in '{data_dir}'. "
        "Clone https://github.com/DataScienceUIBK/ArabicaQA and place train.json, val.json, "
        "test.json in data/arabicaqa/, or pass --dry_run to run on synthetic Arabic data."
    )


def create_synthetic_qa_examples(
    num_examples: int = 48,
    long_context: bool = False,
) -> List[QAExample]:
    """Generate realistic Arabic QA examples with balanced HasAns and NoAns instances."""
    filler_paragraph = (
        "تعد اللغة العربية من أقدم اللغات السامية وأكثرها انتشاراً في العالم، حيث يتحدثها مئات الملايين "
        "من البشر في الشرق الأوسط وشمال أفريقيا، وتتميز ببنيتها الصرفية الغنية والاشتقاقية المعقدة. "
    )
    prefix = (filler_paragraph * 18) if long_context else ""

    base_items = [
        # HasAns
        (
            "أين تقع جامعة بيرزيت؟",
            prefix + "تأسست جامعة بيرزيت في فلسطين وتعد من أعرق المؤسسات الأكاديمية العربية في البحث العلمي.",
            "فلسطين",
            False,
        ),
        # NoAns (unanswerable)
        (
            "كم عدد الطلاب المسجلين في جامعة بيرزيت عام 1995؟",
            prefix + "تأسست جامعة بيرزيت في فلسطين وتعد من أعرق المؤسسات الأكاديمية العربية في البحث العلمي.",
            "",
            True,
        ),
        # HasAns
        (
            "ما هي عاصمة المملكة الأردنية الهاشمية؟",
            prefix + "تقع مدينة عمان في قلب المملكة الأردنية الهاشمية وهي العاصمة السياسية والاقتصادية للبلاد.",
            "عمان",
            False,
        ),
        # NoAns (unanswerable)
        (
            "ما هو ارتفاع جبل طارق بالأمتار؟",
            prefix + "تقع مدينة عمان في قلب المملكة الأردنية الهاشمية وهي العاصمة السياسية والاقتصادية للبلاد.",
            "",
            True,
        ),
    ]

    examples: List[QAExample] = []
    for i in range(num_examples):
        q, ctx, ans_txt, is_imp = base_items[i % len(base_items)]
        if is_imp:
            ans_texts: List[str] = []
            ans_starts: List[int] = []
        else:
            start_pos = ctx.find(ans_txt)
            ans_texts = [ans_txt]
            ans_starts = [start_pos]

        examples.append(
            QAExample(
                example_id=f"syn_qa_{i}",
                question=q,
                context=ctx,
                answer_texts=ans_texts,
                answer_starts=ans_starts,
                is_impossible=is_imp,
            )
        )
    return examples


class ArabicQADataset(Dataset):
    """Sliding-window extractive QA dataset supporting long contexts (up to 4096 tokens) and NoAns."""

    def __init__(
        self,
        examples: Sequence[QAExample],
        tokenizer: Any,
        max_length: int = 2048,
        doc_stride: int = 512,
        is_training: bool = True,
    ) -> None:
        self.examples = list(examples)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.doc_stride = min(doc_stride, max(1, max_length // 2))
        self.is_training = is_training
        self.features: List[Dict[str, Any]] = self._build_features()

    def _build_features(self) -> List[Dict[str, Any]]:
        features: List[Dict[str, Any]] = []
        cls_token_id = getattr(self.tokenizer, "cls_token_id", None)
        if cls_token_id is None:
            cls_token_id = getattr(self.tokenizer, "bos_token_id", 0)

        for ex_idx, ex in enumerate(self.examples):
            enc = self.tokenizer(
                ex.question,
                ex.context,
                truncation="only_second",
                max_length=self.max_length,
                stride=self.doc_stride,
                return_overflowing_tokens=True,
                return_offsets_mapping=True,
                return_attention_mask=True,
            )

            num_chunks = len(enc["input_ids"])
            for chunk_idx in range(num_chunks):
                input_ids = list(enc["input_ids"][chunk_idx])
                attention_mask = list(enc["attention_mask"][chunk_idx])
                offsets = list(enc["offset_mapping"][chunk_idx])

                if hasattr(enc, "sequence_ids"):
                    seq_ids = enc.sequence_ids(chunk_idx)
                elif "sequence_ids" in enc:
                    seq_ids = enc["sequence_ids"][chunk_idx]
                else:
                    # Fallback: assume tokens after first sep belong to context
                    seq_ids = [1] * len(input_ids)

                cls_index = input_ids.index(cls_token_id) if cls_token_id in input_ids else 0

                # Build context mask (1 for context tokens, 0 for question/special tokens)
                context_mask = [1 if s == 1 else 0 for s in seq_ids]
                # Allow CLS position as valid target for unanswerable spans
                context_mask[cls_index] = 1

                start_position = cls_index
                end_position = cls_index
                chunk_is_impossible = 1.0

                if not ex.is_impossible and ex.answer_starts:
                    ans_start_char = ex.answer_starts[0]
                    ans_end_char = ans_start_char + len(ex.answer_texts[0])

                    # Find context token span boundaries in this chunk
                    ctx_token_indices = [i for i, s in enumerate(seq_ids) if s == 1]
                    if ctx_token_indices:
                        token_start_idx = ctx_token_indices[0]
                        token_end_idx = ctx_token_indices[-1]

                        if (
                            offsets[token_start_idx][0] <= ans_start_char
                            and offsets[token_end_idx][1] >= ans_end_char
                        ):
                            # Narrow down start and end token indices
                            while (
                                token_start_idx <= token_end_idx
                                and offsets[token_start_idx][0] <= ans_start_char
                            ):
                                token_start_idx += 1
                            start_position = max(ctx_token_indices[0], token_start_idx - 1)

                            while (
                                token_end_idx >= start_position
                                and offsets[token_end_idx][1] >= ans_end_char
                            ):
                                token_end_idx -= 1
                            end_position = min(ctx_token_indices[-1], token_end_idx + 1)
                            if end_position < start_position:
                                end_position = start_position
                            chunk_is_impossible = 0.0

                features.append(
                    {
                        "example_id": ex.example_id,
                        "example_idx": ex_idx,
                        "input_ids": input_ids,
                        "attention_mask": attention_mask,
                        "context_mask": context_mask,
                        "offset_mapping": offsets,
                        "start_position": start_position,
                        "end_position": end_position,
                        "is_impossible": chunk_is_impossible,
                        "cls_index": cls_index,
                    }
                )

        return features

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        feat = self.features[idx]
        return {
            "example_id": feat["example_id"],
            "example_idx": feat["example_idx"],
            "input_ids": torch.tensor(feat["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(feat["attention_mask"], dtype=torch.long),
            "context_mask": torch.tensor(feat["context_mask"], dtype=torch.long),
            "offset_mapping": feat["offset_mapping"],
            "start_position": torch.tensor(feat["start_position"], dtype=torch.long),
            "end_position": torch.tensor(feat["end_position"], dtype=torch.long),
            "is_impossible": torch.tensor(feat["is_impossible"], dtype=torch.float32),
            "cls_index": feat["cls_index"],
        }


def qa_collate_fn(batch: List[Dict[str, Any]], pad_token_id: int = 0) -> Dict[str, Any]:
    """Dynamic padding collator for Arabic QA batches."""
    max_len = max(item["input_ids"].size(0) for item in batch)
    batch_size = len(batch)

    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    context_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    start_positions = torch.zeros((batch_size,), dtype=torch.long)
    end_positions = torch.zeros((batch_size,), dtype=torch.long)
    is_impossible = torch.zeros((batch_size,), dtype=torch.float32)

    example_ids: List[str] = []
    example_indices: List[int] = []
    offset_mappings: List[List[Tuple[int, int]]] = []
    cls_indices: List[int] = []

    for i, item in enumerate(batch):
        L = item["input_ids"].size(0)
        input_ids[i, :L] = item["input_ids"]
        attention_mask[i, :L] = item["attention_mask"]
        context_mask[i, :L] = item["context_mask"]
        start_positions[i] = item["start_position"]
        end_positions[i] = item["end_position"]
        is_impossible[i] = item["is_impossible"]
        example_ids.append(item["example_id"])
        example_indices.append(item["example_idx"])
        offset_mappings.append(item["offset_mapping"] + [(0, 0)] * (max_len - L))
        cls_indices.append(item["cls_index"])

    return {
        "example_ids": example_ids,
        "example_indices": example_indices,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "context_mask": context_mask,
        "offset_mapping": offset_mappings,
        "start_positions": start_positions,
        "end_positions": end_positions,
        "is_impossible": is_impossible,
        "cls_indices": cls_indices,
    }
