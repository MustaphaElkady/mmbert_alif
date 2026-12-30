"""Data loader for SinaLab/Wojood Arabic Flat & Nested NER.

Supports:
- Hugging Face `SinaLab/Wojood` dataset (handling multiple tag schema variants:
  space-separated multi-tag strings, list-of-lists BIO tags, flat BIO tags, or span lists).
- Both `nested` (multi-label BIO per token) and `flat` (single-label BIO per token) modes.
- Subword-to-word alignment tracking (`word_ids`) for accurate entity decoding and
  Partial Boundary Error Rate (PBER) diagnostics.
- Synthetic Arabic nested NER generator for `--dry_run` and offline unit tests.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

# Standard 21 entity types in the SinaLab Wojood Arabic NER corpus
WOJOOD_ENTITY_TYPES: List[str] = [
    "CARDINAL",
    "CURR",
    "DATE",
    "EVENT",
    "FAC",
    "GPE",
    "LANGUAGE",
    "LAW",
    "LOC",
    "MONEY",
    "NORP",
    "OCC",
    "ORDINAL",
    "ORG",
    "PERCENT",
    "PERS",
    "PRODUCT",
    "QUANTITY",
    "TIME",
    "UNIT",
    "WEBSITE",
]

Span = Tuple[int, int, str]  # (start_word_idx, end_word_idx_exclusive, entity_type)


@dataclass
class WojoodExample:
    """Normalized representation of one Wojood NER sentence."""

    example_id: str
    tokens: List[str]
    # Per-token list of active BIO tags (e.g., ["B-ORG", "B-GPE"] or ["O"])
    token_tags: List[List[str]]
    # Optional pre-extracted word-level gold spans (start_inclusive, end_exclusive, label)
    gold_spans: List[Span] = field(default_factory=list)


class WojoodLabelSchema:
    """Manages BIO label <-> ID mappings for both Flat and Nested Wojood NER."""

    def __init__(
        self,
        entity_types: Optional[Sequence[str]] = None,
        mode: str = "nested",
    ) -> None:
        if mode not in ("nested", "flat"):
            raise ValueError(f"Unsupported ner_mode '{mode}'. Expected 'nested' or 'flat'.")
        self.mode = mode
        types = sorted(set(entity_types or WOJOOD_ENTITY_TYPES))
        self.entity_types: List[str] = types

        self.label2id: Dict[str, int] = {}
        self.id2label: Dict[int, str] = {}

        idx = 0
        if self.mode == "flat":
            self.label2id["O"] = idx
            self.id2label[idx] = "O"
            idx += 1

        for etype in self.entity_types:
            for prefix in ("B", "I"):
                tag = f"{prefix}-{etype}"
                self.label2id[tag] = idx
                self.id2label[idx] = tag
                idx += 1

    @property
    def num_labels(self) -> int:
        return len(self.label2id)

    def add_entity_types(self, new_types: Sequence[str]) -> None:
        """Dynamically register any unseen entity types discovered in a dataset."""
        added = False
        for etype in sorted(set(new_types)):
            if etype and etype != "O" and etype not in self.entity_types:
                self.entity_types.append(etype)
                for prefix in ("B", "I"):
                    tag = f"{prefix}-{etype}"
                    if tag not in self.label2id:
                        idx = len(self.label2id)
                        self.label2id[tag] = idx
                        self.id2label[idx] = tag
                added = True
        if added:
            self.entity_types.sort()


def _parse_single_token_tags(raw_tag: Any, int2str: Optional[Any] = None) -> List[str]:
    """Normalize a raw per-token tag entry into a list of clean BIO tag strings."""
    if raw_tag is None:
        return ["O"]

    if isinstance(raw_tag, int):
        tag_str = int2str(raw_tag) if int2str is not None else str(raw_tag)
        return _parse_single_token_tags(tag_str)

    if isinstance(raw_tag, str):
        stripped = raw_tag.strip()
        if not stripped or stripped.upper() in ("O", "_", "-", "NONE"):
            return ["O"]
        # Wojood often stores nested tags as space- or pipe-separated strings: "B-ORG B-GPE"
        parts = [p.strip() for p in stripped.replace("|", " ").split() if p.strip()]
        cleaned = [p for p in parts if p.upper() != "O"]
        return cleaned if cleaned else ["O"]

    if isinstance(raw_tag, (list, tuple)):
        tags: List[str] = []
        for item in raw_tag:
            sub = _parse_single_token_tags(item, int2str=int2str)
            for t in sub:
                if t != "O":
                    tags.append(t)
        return tags if tags else ["O"]

    return ["O"]


def _extract_entity_type(bio_tag: str) -> Optional[str]:
    if not bio_tag or bio_tag == "O":
        return None
    if "-" in bio_tag:
        _, etype = bio_tag.split("-", 1)
        return etype.strip()
    return bio_tag.strip()


def extract_spans_from_token_tags(token_tags: Sequence[Sequence[str]]) -> List[Span]:
    """Convert per-token multi-label BIO tags into sorted word-level spans.

    Each span is `(start_word_idx, end_word_idx_exclusive, entity_type)`.
    Handles overlapping/nested entities of distinct types cleanly.
    """
    active: Dict[str, int] = {}  # entity_type -> start_word_idx
    spans: List[Span] = []

    for idx, tags in enumerate(token_tags):
        b_types = set()
        i_types = set()
        for tag in tags:
            if not tag or tag == "O":
                continue
            if tag.startswith("B-"):
                b_types.add(tag[2:])
            elif tag.startswith("I-"):
                i_types.add(tag[2:])
            else:
                b_types.add(tag)

        # Close active spans that are not continued by I- or are restarted by B-
        for etype in list(active.keys()):
            if etype in b_types or etype not in i_types:
                spans.append((active.pop(etype), idx, etype))

        # Start new spans from B- tags
        for etype in b_types:
            active[etype] = idx

        # Handle orphan I- tags gracefully (treat as span start if not active)
        for etype in i_types:
            if etype not in active:
                active[etype] = idx

    # Close any spans active at sentence end
    n_tokens = len(token_tags)
    for etype, start_idx in active.items():
        spans.append((start_idx, n_tokens, etype))

    return sorted(set(spans), key=lambda s: (s[0], s[1], s[2]))


def _spans_to_token_tags(num_tokens: int, spans: Sequence[Span]) -> List[List[str]]:
    """Convert word-level spans `(start, end, entity_type)` into per-token multi-label BIO."""
    token_tags: List[List[str]] = [[] for _ in range(num_tokens)]
    for start, end, etype in spans:
        start_c = max(0, min(start, num_tokens))
        end_c = max(start_c, min(end, num_tokens))
        for pos in range(start_c, end_c):
            prefix = "B" if pos == start_c else "I"
            tag = f"{prefix}-{etype}"
            if tag not in token_tags[pos]:
                token_tags[pos].append(tag)
    return [tags if tags else ["O"] for tags in token_tags]


def _normalize_hf_record(
    record: Dict[str, Any],
    idx: int,
    ner_mode: str,
    int2str: Optional[Any] = None,
) -> WojoodExample:
    """Parse a raw Hugging Face `SinaLab/Wojood` record into a `WojoodExample`."""
    tokens = record.get("tokens") or record.get("words") or []
    if isinstance(tokens, str):
        tokens = tokens.split()
    tokens = [str(t) for t in tokens]

    raw_tags = None
    candidate_cols = (
        ["nested_tags", "tags", "ner_tags", "labels"]
        if ner_mode == "nested"
        else ["flat_tags", "tags", "ner_tags", "labels"]
    )
    for col in candidate_cols:
        if col in record and record[col] is not None:
            raw_tags = record[col]
            break

    if raw_tags is not None and len(raw_tags) == len(tokens):
        token_tags = [_parse_single_token_tags(t, int2str=int2str) for t in raw_tags]
        if ner_mode == "flat":
            # Keep only the outermost / first tag per token in flat mode
            token_tags = [[t[0]] for t in token_tags]
        gold_spans = extract_spans_from_token_tags(token_tags)
    elif "entities" in record and record["entities"] is not None:
        spans: List[Span] = []
        for ent in record["entities"]:
            if isinstance(ent, dict):
                s = int(ent.get("start", 0))
                e = int(ent.get("end", s + 1))
                etype = str(ent.get("type") or ent.get("label") or ent.get("entity", "MISC"))
                spans.append((s, e, etype))
        gold_spans = sorted(set(spans))
        token_tags = _spans_to_token_tags(len(tokens), gold_spans)
        if ner_mode == "flat":
            token_tags = [[t[0]] for t in token_tags]
            gold_spans = extract_spans_from_token_tags(token_tags)
    else:
        token_tags = [["O"] for _ in tokens]
        gold_spans = []

    ex_id = str(record.get("id", f"wojood_{idx}"))
    return WojoodExample(
        example_id=ex_id,
        tokens=tokens,
        token_tags=token_tags,
        gold_spans=gold_spans,
    )


def _load_wojood_local_file(
    file_path: Path,
    ner_mode: str,
    schema: WojoodLabelSchema,
    max_samples: Optional[int] = None,
) -> List[WojoodExample]:
    """Load Wojood split from a local CSV (SinaLab/ArabicNER format) or whitespace/TSV CoNLL file."""
    examples: List[WojoodExample] = []

    def _finalize_sentence(tokens: List[str], raw_tags: List[Any], sent_idx: int) -> None:
        if not tokens:
            return
        token_tags = [_parse_single_token_tags(t) for t in raw_tags]
        if ner_mode == "flat":
            token_tags = [[t[0]] for t in token_tags]
        gold_spans = extract_spans_from_token_tags(token_tags)
        discovered = {
            _extract_entity_type(tag)
            for tags in token_tags
            for tag in tags
            if tag != "O"
        }
        schema.add_entity_types([t for t in discovered if t])
        examples.append(
            WojoodExample(
                example_id=f"{file_path.stem}_{sent_idx}",
                tokens=tokens,
                token_tags=token_tags,
                gold_spans=gold_spans,
            )
        )

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        with open(file_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            cur_tokens: List[str] = []
            cur_tags: List[Any] = []
            prev_sent_id: Optional[str] = None
            sent_idx = 0

            for row in reader:
                tok = (row.get("token") or row.get("word") or row.get("tokens") or "").strip()
                sent_id = row.get("global_sentence_id") or row.get("sentence_id") or row.get("sent_id")
                tag_val = (
                    row.get("tags")
                    or row.get("nested_tags")
                    or row.get("ner_tags")
                    or row.get("flat_tags")
                    or "O"
                )
                if not tok:
                    if cur_tokens:
                        _finalize_sentence(cur_tokens, cur_tags, sent_idx)
                        sent_idx += 1
                        cur_tokens, cur_tags = [], []
                        if max_samples is not None and len(examples) >= max_samples:
                            return examples
                    continue

                if sent_id is not None and prev_sent_id is not None and sent_id != prev_sent_id and cur_tokens:
                    _finalize_sentence(cur_tokens, cur_tags, sent_idx)
                    sent_idx += 1
                    cur_tokens, cur_tags = [], []
                    if max_samples is not None and len(examples) >= max_samples:
                        return examples

                prev_sent_id = sent_id
                cur_tokens.append(tok)
                cur_tags.append(tag_val)

            if cur_tokens and (max_samples is None or len(examples) < max_samples):
                _finalize_sentence(cur_tokens, cur_tags, sent_idx)
    else:
        # CoNLL / TSV / TXT format: one token per line (`token\ttag1 tag2...`), blank line = sentence break
        cur_tokens, cur_tags = [], []
        sent_idx = 0
        with open(file_path, "r", encoding="utf-8-sig") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    if cur_tokens:
                        _finalize_sentence(cur_tokens, cur_tags, sent_idx)
                        sent_idx += 1
                        cur_tokens, cur_tags = [], []
                        if max_samples is not None and len(examples) >= max_samples:
                            return examples
                    continue
                parts = stripped.split("\t") if "\t" in stripped else stripped.split()
                cur_tokens.append(parts[0])
                cur_tags.append(" ".join(parts[1:]) if len(parts) > 1 else "O")
            if cur_tokens and (max_samples is None or len(examples) < max_samples):
                _finalize_sentence(cur_tokens, cur_tags, sent_idx)

    return examples


def load_wojood_single_split(
    split_name: str,
    *,
    data_dir: str,
    ner_mode: str = "nested",
    entity_types: Optional[Sequence[str]] = None,
    max_samples: Optional[int] = None,
) -> Tuple[List[WojoodExample], WojoodLabelSchema, Path]:
    """Load ONLY a single local Wojood split (e.g. 'validation') without ever touching other split files.

    Guarantees strict test/train isolation during validation-only diagnostics:
    `train.csv` and `test.csv` are never opened, stated, or read when `split_name == 'validation'`.
    Preserves the exact `_load_wojood_local_file` parsing behavior.
    """
    split_candidates = {
        "train": ["train.csv", "train.tsv", "train.txt", "train.conll"],
        "validation": ["val.csv", "dev.csv", "validation.csv", "val.tsv", "dev.tsv", "val.txt", "dev.txt"],
        "test": ["test.csv", "test.tsv", "test.txt", "test.conll"],
    }
    if split_name not in split_candidates:
        raise ValueError(f"Unsupported split_name '{split_name}'. Use one of {list(split_candidates.keys())}.")

    base = Path(data_dir)
    if not base.exists():
        raise FileNotFoundError(f"Wojood data_dir not found: {base}")

    schema = WojoodLabelSchema(entity_types=entity_types or WOJOOD_ENTITY_TYPES, mode=ner_mode)
    for fname in split_candidates[split_name]:
        fpath = base / fname
        if fpath.exists():
            logger.info("Loading local Wojood split '%s' ONLY from %s...", split_name, fpath)
            examples = _load_wojood_local_file(
                fpath, ner_mode=ner_mode, schema=schema, max_samples=max_samples
            )
            logger.info("Loaded local Wojood split '%s' ONLY: %d examples", split_name, len(examples))
            return examples, schema, fpath

    raise FileNotFoundError(
        f"No local file found for Wojood split '{split_name}' in {base} "
        f"(searched: {split_candidates[split_name]})."
    )


def load_wojood_splits(
    dataset_name: str = "SinaLab/Wojood",
    ner_mode: str = "nested",
    entity_types: Optional[Sequence[str]] = None,
    max_samples: Optional[int] = None,
    data_dir: Optional[str] = None,
) -> Tuple[Dict[str, List[WojoodExample]], WojoodLabelSchema]:
    """Load Wojood splits from a local directory (CSV/TSV/CoNLL) or Hugging Face Hub."""
    schema = WojoodLabelSchema(entity_types=entity_types or WOJOOD_ENTITY_TYPES, mode=ner_mode)
    splits: Dict[str, List[WojoodExample]] = {}

    # 1. Check local directory first (SinaLab/Wojood is distributed via SinaLab portal / ArabicNER repo)
    if data_dir and Path(data_dir).exists():
        base = Path(data_dir)
        split_candidates = {
            "train": ["train.csv", "train.tsv", "train.txt", "train.conll"],
            "validation": ["val.csv", "dev.csv", "validation.csv", "val.tsv", "dev.tsv", "val.txt", "dev.txt"],
            "test": ["test.csv", "test.tsv", "test.txt", "test.conll"],
        }
        for split_name, filenames in split_candidates.items():
            for fname in filenames:
                fpath = base / fname
                if fpath.exists():
                    logger.info("Loading local Wojood split '%s' from %s...", split_name, fpath)
                    splits[split_name] = _load_wojood_local_file(
                        fpath, ner_mode=ner_mode, schema=schema, max_samples=max_samples
                    )
                    logger.info("Loaded local Wojood split '%s': %d examples", split_name, len(splits[split_name]))
                    break
        if "train" in splits:
            return splits, schema

    # 2. Fallback to Hugging Face Hub
    from datasets import load_dataset  # Lazy import so offline tests work cleanly

    logger.info("Loading Wojood dataset '%s' from HF Hub (mode=%s)...", dataset_name, ner_mode)
    raw_ds = load_dataset(dataset_name)

    schema = WojoodLabelSchema(entity_types=entity_types or WOJOOD_ENTITY_TYPES, mode=ner_mode)
    splits: Dict[str, List[WojoodExample]] = {}

    for split_name in raw_ds.keys():
        hf_split = raw_ds[split_name]
        # Detect ClassLabel int2str if present
        int2str = None
        for col in ("tags", "ner_tags", "flat_tags", "nested_tags"):
            if col in hf_split.features:
                feat = hf_split.features[col]
                inner = getattr(feat, "feature", feat)
                if hasattr(inner, "int2str"):
                    int2str = inner.int2str
                    break

        examples: List[WojoodExample] = []
        limit = min(len(hf_split), max_samples) if max_samples is not None else len(hf_split)
        for i in range(limit):
            ex = _normalize_hf_record(hf_split[i], i, ner_mode=ner_mode, int2str=int2str)
            if not ex.tokens:
                continue
            discovered = {
                _extract_entity_type(tag)
                for tags in ex.token_tags
                for tag in tags
                if tag != "O"
            }
            schema.add_entity_types([t for t in discovered if t])
            examples.append(ex)

        # Normalize split naming ("dev" -> "validation")
        norm_split = "validation" if split_name == "dev" else split_name
        splits[norm_split] = examples
        logger.info("Loaded Wojood split '%s': %d examples", norm_split, len(examples))

    return splits, schema


def create_synthetic_wojood_examples(
    num_examples: int = 48,
    ner_mode: str = "nested",
) -> Tuple[List[WojoodExample], WojoodLabelSchema]:
    """Generate realistic synthetic Arabic Flat & Nested NER sentences for dry-runs & tests."""
    templates: List[Tuple[List[str], List[Span]]] = [
        (
            ["أعلنت", "جامعة", "بيرزيت", "في", "فلسطين", "عن", "مؤتمر", "الذكاء", "الاصطناعي", "عام", "2026"],
            [(1, 3, "ORG"), (2, 3, "GPE"), (4, 5, "GPE"), (6, 9, "EVENT"), (10, 11, "DATE")],
        ),
        (
            ["التقى", "رئيس", "وزراء", "المملكة", "الأردنية", "الهاشمية", "مع", "وفد", "الأمم", "المتحدة", "في", "عمان"],
            [(1, 3, "OCC"), (1, 6, "PERS"), (3, 6, "GPE"), (8, 10, "ORG"), (11, 12, "GPE")],
        ),
        (
            ["افتتح", "بنك", "مصر", "فرعاً", "جديداً", "في", "القاهرة", "بتكلفة", "50", "مليون", "جنيه"],
            [(1, 3, "ORG"), (2, 3, "GPE"), (6, 7, "GPE"), (8, 11, "MONEY"), (8, 10, "CARDINAL"), (10, 11, "CURR")],
        ),
        (
            ["تحدث", "الدكتور", "أحمد", "الخطيب", "من", "كلية", "الهندسة", "بجامعة", "القاهرة", "عن", "اللغة", "العربية"],
            [(1, 4, "PERS"), (1, 2, "OCC"), (5, 9, "ORG"), (8, 9, "GPE"), (10, 12, "LANGUAGE")],
        ),
    ]

    schema = WojoodLabelSchema(entity_types=WOJOOD_ENTITY_TYPES, mode=ner_mode)
    examples: List[WojoodExample] = []

    for i in range(num_examples):
        tokens, spans = templates[i % len(templates)]
        token_tags = _spans_to_token_tags(len(tokens), spans)
        if ner_mode == "flat":
            # Keep outermost span per token in flat mode
            token_tags = [[tags[0]] for tags in token_tags]
            used_spans = extract_spans_from_token_tags(token_tags)
        else:
            used_spans = sorted(set(spans))

        examples.append(
            WojoodExample(
                example_id=f"syn_wojood_{i}",
                tokens=list(tokens),
                token_tags=token_tags,
                gold_spans=used_spans,
            )
        )

    return examples, schema


class WojoodDataset(Dataset):
    """PyTorch Dataset that aligns word-level Wojood tags to mmBERT subwords."""

    def __init__(
        self,
        examples: Sequence[WojoodExample],
        tokenizer: Any,
        label_schema: WojoodLabelSchema,
        max_length: int = 512,
        label_all_tokens: bool = False,
    ) -> None:
        self.examples = list(examples)
        self.tokenizer = tokenizer
        self.schema = label_schema
        self.max_length = max_length
        self.label_all_tokens = label_all_tokens

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ex = self.examples[idx]
        encoding = self.tokenizer(
            ex.tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_length,
            return_attention_mask=True,
        )

        # Extract word_ids aligned to subwords (None for special tokens like [CLS]/[SEP])
        if hasattr(encoding, "word_ids"):
            word_ids = encoding.word_ids()
        elif isinstance(encoding, dict) and "word_ids" in encoding:
            word_ids = encoding["word_ids"]
        else:
            raise RuntimeError(
                "Tokenizer output does not expose `word_ids()`. "
                "Please use a Fast Hugging Face tokenizer (`use_fast=True`)."
            )

        input_ids = list(encoding["input_ids"])
        attention_mask = list(encoding["attention_mask"])
        seq_len = len(input_ids)

        # Build aligned labels and loss_mask (1 for supervised subwords, 0 for special/ignored)
        if self.schema.mode == "nested":
            labels = np.zeros((seq_len, self.schema.num_labels), dtype=np.float32)
            loss_mask = np.zeros((seq_len,), dtype=np.float32)
        else:
            labels = np.full((seq_len,), -100, dtype=np.int64)
            loss_mask = np.zeros((seq_len,), dtype=np.float32)

        prev_word_idx: Optional[int] = None
        clean_word_ids: List[int] = []

        for tok_idx, word_idx in enumerate(word_ids):
            if word_idx is None or word_idx >= len(ex.token_tags):
                clean_word_ids.append(-1)
                continue

            clean_word_ids.append(int(word_idx))
            is_first_subword = word_idx != prev_word_idx
            prev_word_idx = word_idx

            if not is_first_subword and not self.label_all_tokens:
                continue

            loss_mask[tok_idx] = 1.0
            tags = ex.token_tags[word_idx]

            if self.schema.mode == "nested":
                for tag in tags:
                    if tag == "O":
                        continue
                    # For continuation subwords when label_all_tokens=True, convert B- -> I-
                    mapped_tag = (
                        f"I-{tag[2:]}"
                        if (not is_first_subword and tag.startswith("B-"))
                        else tag
                    )
                    if mapped_tag in self.schema.label2id:
                        labels[tok_idx, self.schema.label2id[mapped_tag]] = 1.0
            else:
                tag = tags[0] if tags else "O"
                mapped_tag = (
                    f"I-{tag[2:]}"
                    if (not is_first_subword and tag.startswith("B-"))
                    else tag
                )
                labels[tok_idx] = self.schema.label2id.get(mapped_tag, 0)

        return {
            "example_id": ex.example_id,
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.float32),
            "word_ids": clean_word_ids,
            "num_words": len(ex.tokens),
            "gold_spans": ex.gold_spans,
        }


def wojood_collate_fn(batch: List[Dict[str, Any]], pad_token_id: int = 0) -> Dict[str, Any]:
    """Dynamic padding collator for Wojood NER batches."""
    max_len = max(item["input_ids"].size(0) for item in batch)
    batch_size = len(batch)

    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    loss_mask = torch.zeros((batch_size, max_len), dtype=torch.float32)

    is_nested = batch[0]["labels"].ndim == 2
    if is_nested:
        num_labels = batch[0]["labels"].size(1)
        labels = torch.zeros((batch_size, max_len, num_labels), dtype=torch.float32)
    else:
        labels = torch.full((batch_size, max_len), -100, dtype=torch.long)

    word_ids_batch: List[List[int]] = []
    gold_spans_batch: List[List[Span]] = []
    example_ids: List[str] = []
    num_words_batch: List[int] = []

    for i, item in enumerate(batch):
        L = item["input_ids"].size(0)
        input_ids[i, :L] = item["input_ids"]
        attention_mask[i, :L] = item["attention_mask"]
        loss_mask[i, :L] = item["loss_mask"]
        labels[i, :L] = item["labels"]
        word_ids_batch.append(item["word_ids"] + [-1] * (max_len - L))
        gold_spans_batch.append(item["gold_spans"])
        example_ids.append(item["example_id"])
        num_words_batch.append(item["num_words"])

    return {
        "example_ids": example_ids,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "loss_mask": loss_mask,
        "word_ids": word_ids_batch,
        "num_words": num_words_batch,
        "gold_spans": gold_spans_batch,
    }


def decode_multilabel_bio_to_spans(
    probs: Union[np.ndarray, torch.Tensor],
    word_ids: Sequence[int],
    num_words: int,
    id2label: Dict[int, str],
    threshold: float = 0.5,
) -> List[Span]:
    """Decode subword-level multi-label BIO probabilities into word-level nested spans.

    Uses the first subword of each word (consistent with `label_all_tokens=False`).
    """
    if isinstance(probs, torch.Tensor):
        probs_np = probs.detach().cpu().numpy()
    else:
        probs_np = np.asarray(probs)

    word_tags: List[List[str]] = [["O"] for _ in range(num_words)]
    seen_words = set()

    for tok_idx, w_idx in enumerate(word_ids):
        if w_idx < 0 or w_idx >= num_words or w_idx in seen_words:
            continue
        seen_words.add(w_idx)
        active_indices = np.where(probs_np[tok_idx] >= threshold)[0]
        if len(active_indices) > 0:
            word_tags[w_idx] = [id2label[int(c)] for c in active_indices]

    return extract_spans_from_token_tags(word_tags)


def decode_flat_bio_to_spans(
    pred_ids: Union[np.ndarray, torch.Tensor],
    word_ids: Sequence[int],
    num_words: int,
    id2label: Dict[int, str],
) -> List[Span]:
    """Decode subword-level flat BIO tag IDs into word-level flat spans."""
    if isinstance(pred_ids, torch.Tensor):
        ids_np = pred_ids.detach().cpu().numpy()
    else:
        ids_np = np.asarray(pred_ids)

    word_tags: List[List[str]] = [["O"] for _ in range(num_words)]
    seen_words = set()

    for tok_idx, w_idx in enumerate(word_ids):
        if w_idx < 0 or w_idx >= num_words or w_idx in seen_words:
            continue
        seen_words.add(w_idx)
        tag = id2label.get(int(ids_np[tok_idx]), "O")
        word_tags[w_idx] = [tag]

    return extract_spans_from_token_tags(word_tags)
