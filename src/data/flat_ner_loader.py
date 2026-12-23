"""Flat Arabic NER Data Loaders (ANERcorp CAMeL Lab Official Split & WikiANN Arabic).

Supports:
1. ANERcorp (CAMeL Lab official train/test split, 2020):
   - Official source: https://camel.abudhabi.nyu.edu/anercorp/
   - Expected official word counts: train=125,102 words, test=25,008 words.
   - Deterministic ~10% local validation split from train ONLY using a dedicated fixed
     split seed (default 1337, independent of training seeds 42/102/202), grouping by
     normalized text (and doc_id when present) so NO normalized duplicate group crosses
     train and validation.
2. WikiANN Arabic (`unimelb-nlp/wikiann`, config=`ar`, pinned revision):
   - Official splits preserved: train=20,000, validation=10,000, test=10,000.
   - Strictly rejects `arz` (Egyptian Arabic) to prevent config confusion.
3. Strict IOB2 BIO decoding, invalid transition auditing, tokenizer word-to-subword
   alignment (`ignore_index=-100` on special tokens, padding, and subword continuations),
   and deterministic synthetic fixtures for offline CPU tests.
"""

from __future__ import annotations

import hashlib
import logging
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from src.eval.wojood_data_manifest import normalize_wojood_sentence_key

logger = logging.getLogger(__name__)

Span = Tuple[int, int, str]  # (start_inclusive, end_exclusive, entity_type)

WIKIANN_AR_PINNED_REVISION = "f0a3be6dc5564c0cc4150bb660144800a1f539d4"
WIKIANN_AR_TAG_NAMES = ("O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC")
ANERCORP_ENTITY_TYPES = ("LOC", "MISC", "ORG", "PER")
WIKIANN_ENTITY_TYPES = ("LOC", "ORG", "PER")

ANERCORP_TAG_CANONICAL_MAP = {
    "B-PERS": "B-PER",
    "I-PERS": "I-PER",
    "B-PER": "B-PER",
    "I-PER": "I-PER",
    "B-LOC": "B-LOC",
    "I-LOC": "I-LOC",
    "B-ORG": "B-ORG",
    "I-ORG": "I-ORG",
    "B-MISC": "B-MISC",
    "I-MISC": "I-MISC",
    "O": "O",
}


@dataclass
class FlatNERExample:
    example_id: str
    tokens: List[str]
    tags: List[str]
    gold_spans: List[Span]
    doc_id: Optional[str] = None
    source_split: str = ""
    raw_tags: List[str] = field(default_factory=list)


class FlatNERLabelSchema:
    """Mutually exclusive IOB2 label schema for Flat Arabic NER (`O` + `B-T` / `I-T`)."""

    def __init__(self, entity_types: Sequence[str]) -> None:
        self.entity_types = sorted(set(str(t) for t in entity_types))
        labels: List[str] = ["O"]
        for et in self.entity_types:
            labels.append(f"B-{et}")
            labels.append(f"I-{et}")
        self.label2id: Dict[str, int] = {lbl: i for i, lbl in enumerate(labels)}
        self.id2label: Dict[int, str] = {i: lbl for i, lbl in enumerate(labels)}
        self.num_labels: int = len(labels)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_types": list(self.entity_types),
            "label2id": dict(self.label2id),
            "id2label": {str(k): v for k, v in self.id2label.items()},
            "num_labels": self.num_labels,
        }


def audit_iob2_transitions(tags: Sequence[str]) -> Dict[str, Any]:
    """Count invalid IOB2 transitions (`O -> I-X` and `B/I-X -> I-Y` with X != Y)."""
    o_to_i = 0
    type_mismatch_i = 0
    prev_prefix, prev_type = "O", ""
    for tag in tags:
        if not tag or tag == "O":
            prev_prefix, prev_type = "O", ""
            continue
        if tag.startswith("B-"):
            prev_prefix, prev_type = "B", tag[2:]
        elif tag.startswith("I-"):
            cur_type = tag[2:]
            if prev_prefix == "O":
                o_to_i += 1
            elif prev_type != cur_type:
                type_mismatch_i += 1
            prev_prefix, prev_type = "I", cur_type
        else:
            prev_prefix, prev_type = "O", ""
    return {
        "o_to_i_transitions": o_to_i,
        "type_mismatch_i_transitions": type_mismatch_i,
        "total_invalid_transitions": o_to_i + type_mismatch_i,
    }


def decode_flat_iob2_strict(tags: Sequence[str]) -> List[Span]:
    """True Strict IOB2 span decoder matching `seqeval(mode='strict', scheme=IOB2)`.

    - An entity MUST begin with `B-X`.
    - `I-X` extends an active entity ONLY if `cur_type == X`.
    - Orphan `I-X` (at sentence start, after `O`, or after `B/I-Y` with `Y != X`) closes
      any active entity and is NOT silently repaired into a new entity.
    """
    spans: List[Span] = []
    cur_start: Optional[int] = None
    cur_type: Optional[str] = None

    for idx, tag in enumerate(tags):
        if tag.startswith("B-"):
            if cur_start is not None and cur_type is not None:
                spans.append((cur_start, idx, cur_type))
            cur_start = idx
            cur_type = tag[2:]
        elif tag.startswith("I-"):
            etype = tag[2:]
            if cur_start is not None and cur_type == etype:
                continue
            # Invalid I-X transition: close any active entity, do NOT start a new one
            if cur_start is not None and cur_type is not None:
                spans.append((cur_start, idx, cur_type))
            cur_start, cur_type = None, None
        else:
            if cur_start is not None and cur_type is not None:
                spans.append((cur_start, idx, cur_type))
            cur_start, cur_type = None, None

    if cur_start is not None and cur_type is not None:
        spans.append((cur_start, len(tags), cur_type))

    return spans


def decode_flat_conll_compatible(tags: Sequence[str]) -> List[Span]:
    """CoNLL-compatible IOB2 span decoder matching default `seqeval` (`mode=None`).

    Invalid `I-X` transitions (`O -> I-X` or `B/I-Y -> I-X` with `Y != X`) close any
    active entity and start a new entity of type `X` at the current token.
    """
    spans: List[Span] = []
    cur_start: Optional[int] = None
    cur_type: Optional[str] = None

    for idx, tag in enumerate(tags):
        if not tag or tag == "O":
            if cur_start is not None and cur_type is not None:
                spans.append((cur_start, idx, cur_type))
                cur_start, cur_type = None, None
        elif tag.startswith("B-"):
            if cur_start is not None and cur_type is not None:
                spans.append((cur_start, idx, cur_type))
            cur_start = idx
            cur_type = tag[2:]
        elif tag.startswith("I-"):
            etype = tag[2:]
            if cur_start is not None and cur_type == etype:
                continue
            if cur_start is not None and cur_type is not None:
                spans.append((cur_start, idx, cur_type))
            cur_start = idx
            cur_type = etype
        else:
            if cur_start is not None and cur_type is not None:
                spans.append((cur_start, idx, cur_type))
                cur_start, cur_type = None, None

    if cur_start is not None and cur_type is not None:
        spans.append((cur_start, len(tags), cur_type))

    return spans


def decode_flat_iob2_to_spans(tags: Sequence[str], mode: str = "strict") -> List[Span]:
    """Decode IOB2 tag sequence to spans using `mode='strict'` (default) or `mode='conll'`."""
    if mode == "strict":
        return decode_flat_iob2_strict(tags)
    if mode == "conll":
        return decode_flat_conll_compatible(tags)
    raise ValueError(f"Unsupported decode mode '{mode}'. Use 'strict' or 'conll'.")


def decode_word_logits_to_word_tags(
    token_logits: torch.Tensor,
    word_ids: Sequence[Optional[int]],
    num_words: int,
    id2label: Dict[int, str],
) -> List[str]:
    """Reconstruct raw word-level IOB2 predictions from first-subword logits without repairing invalid transitions."""
    pred_ids = token_logits.argmax(dim=-1).tolist()
    word_tags: List[str] = ["O"] * num_words
    seen_words = set()
    for tok_idx, wid in enumerate(word_ids):
        if wid is None or wid in seen_words or wid >= num_words or tok_idx >= len(pred_ids):
            continue
        seen_words.add(wid)
        word_tags[wid] = id2label.get(int(pred_ids[tok_idx]), "O")
    return word_tags


def decode_word_logits_to_flat_spans(
    token_logits: torch.Tensor,
    word_ids: Sequence[Optional[int]],
    num_words: int,
    id2label: Dict[int, str],
    mode: str = "strict",
) -> List[Span]:
    """Reconstruct word-level IOB2 predictions from first-subword logits and decode spans."""
    word_tags = decode_word_logits_to_word_tags(token_logits, word_ids, num_words, id2label)
    return decode_flat_iob2_to_spans(word_tags, mode=mode)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_conll_flat_ner_file(
    file_path: Path,
    split_name: str,
    canonical_tag_map: Optional[Dict[str, str]] = None,
) -> Tuple[List[FlatNERExample], Dict[str, Any]]:
    """Parse a 2-column CoNLL/ANERcorp file (whitespace or tab separated, blank-line delimited)."""
    examples: List[FlatNERExample] = []
    cur_tokens: List[str] = []
    cur_tags: List[str] = []
    cur_raw_tags: List[str] = []
    cur_doc_id: Optional[str] = None

    empty_sentences = 0
    missing_values = 0
    unknown_labels: Counter = Counter()
    converted_tags = 0

    def _flush() -> None:
        nonlocal empty_sentences
        if not cur_tokens:
            return
        spans = decode_flat_iob2_to_spans(cur_tags)
        ex_id = f"{split_name}_{len(examples):05d}"
        examples.append(
            FlatNERExample(
                example_id=ex_id,
                tokens=list(cur_tokens),
                tags=list(cur_tags),
                gold_spans=spans,
                doc_id=cur_doc_id,
                source_split=split_name,
                raw_tags=list(cur_raw_tags),
            )
        )
        cur_tokens.clear()
        cur_tags.clear()
        cur_raw_tags.clear()

    with open(file_path, "r", encoding="utf-8-sig") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                if cur_tokens:
                    _flush()
                else:
                    empty_sentences += 1
                continue
            if line.startswith("-DOCSTART-"):
                _flush()
                cur_doc_id = f"doc_{len(examples)}"
                continue

            parts = line.split("\t") if "\t" in line else line.split()
            if len(parts) < 2:
                missing_values += 1
                continue
            tok, raw_tag = parts[0].strip(), parts[-1].strip()
            if not tok or not raw_tag:
                missing_values += 1
                continue
            if canonical_tag_map is not None:
                if raw_tag in canonical_tag_map:
                    canon_tag = canonical_tag_map[raw_tag]
                    if canon_tag != raw_tag:
                        converted_tags += 1
                else:
                    unknown_labels[raw_tag] += 1
                    canon_tag = "O"
            else:
                canon_tag = raw_tag

            cur_tokens.append(tok)
            cur_tags.append(canon_tag)
            cur_raw_tags.append(raw_tag)

    _flush()

    stats = {
        "file_path": str(file_path),
        "sha256": _sha256_file(file_path),
        "size_bytes": int(file_path.stat().st_size),
        "num_sentences": len(examples),
        "num_tokens": sum(len(ex.tokens) for ex in examples),
        "empty_line_blocks": empty_sentences,
        "missing_value_lines": missing_values,
        "unknown_labels": dict(unknown_labels),
        "canonical_tag_conversions": converted_tags,
    }
    return examples, stats


def create_deterministic_group_val_split(
    train_examples: Sequence[FlatNERExample],
    val_ratio: float = 0.10,
    split_seed: int = 1337,
    norm_policy: str = "extended",
) -> Tuple[List[FlatNERExample], List[FlatNERExample], Dict[str, Any]]:
    """Deterministically partition official train into (train_sub, val_local) with ZERO group leakage.

    Groups sentences by `doc_id` if available across the split, otherwise by normalized text
    key (`norm_policy="extended"`), ensuring no normalized duplicate group crosses train and val.
    """
    has_docs = any(ex.doc_id is not None for ex in train_examples)
    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, ex in enumerate(train_examples):
        if has_docs and ex.doc_id is not None:
            gkey = f"doc::{ex.doc_id}"
        else:
            gkey = normalize_wojood_sentence_key(ex.tokens, policy=norm_policy)
        groups[gkey].append(idx)

    group_keys = sorted(groups.keys())
    rng = random.Random(split_seed)
    rng.shuffle(group_keys)

    target_val = max(1, int(round(len(train_examples) * val_ratio)))
    val_indices: List[int] = []
    train_indices: List[int] = []

    for gk in group_keys:
        idxs = groups[gk]
        if len(val_indices) < target_val:
            val_indices.extend(idxs)
        else:
            train_indices.extend(idxs)

    val_indices.sort()
    train_indices.sort()

    train_sub = [train_examples[i] for i in train_indices]
    val_local = [train_examples[i] for i in val_indices]

    split_meta = {
        "is_locally_constructed": True,
        "split_strategy": "document_group" if has_docs else f"normalized_text_group_{norm_policy}",
        "split_seed": int(split_seed),
        "target_val_ratio": float(val_ratio),
        "actual_val_ratio": round(len(val_indices) / max(1, len(train_examples)), 6),
        "official_train_sentences": len(train_examples),
        "train_sub_sentences": len(train_indices),
        "val_local_sentences": len(val_indices),
        "train_indices_sha256": hashlib.sha256(",".join(map(str, train_indices)).encode("utf-8")).hexdigest(),
        "val_indices_sha256": hashlib.sha256(",".join(map(str, val_indices)).encode("utf-8")).hexdigest(),
        "val_indices": val_indices,
    }
    return train_sub, val_local, split_meta


def load_anercorp_camellab(
    data_dir: str | Path,
    val_ratio: float = 0.10,
    split_seed: int = 1337,
) -> Tuple[Dict[str, List[FlatNERExample]], FlatNERLabelSchema, Dict[str, Any]]:
    """Load official CAMeL Lab ANERcorp train/test splits and build deterministic local validation."""
    base = Path(data_dir)
    train_candidates = [base / "ANERCorp_CamelLab_train.txt", base / "train.txt"]
    test_candidates = [base / "ANERCorp_CamelLab_test.txt", base / "test.txt"]

    train_file = next((p for p in train_candidates if p.is_file()), None)
    test_file = next((p for p in test_candidates if p.is_file()), None)
    if train_file is None or test_file is None:
        raise FileNotFoundError(
            "Official CAMeL Lab ANERcorp files not found in "
            f"'{base}'. Expected 'ANERCorp_CamelLab_train.txt' and 'ANERCorp_CamelLab_test.txt'.\n"
            "Official download page (requires license/form acceptance — do not substitute unofficial splits):\n"
            "  https://camel.abudhabi.nyu.edu/anercorp/"
        )

    official_train, train_stats = parse_conll_flat_ner_file(
        train_file, split_name="anercorp_train", canonical_tag_map=ANERCORP_TAG_CANONICAL_MAP
    )
    official_test, test_stats = parse_conll_flat_ner_file(
        test_file, split_name="anercorp_test", canonical_tag_map=ANERCORP_TAG_CANONICAL_MAP
    )

    if train_stats["num_tokens"] != 125102 or test_stats["num_tokens"] != 25008:
        logger.warning(
            "ANERcorp token counts (train=%d, test=%d) differ from published CAMeL Lab 2020 "
            "counts (train=125102, test=25008). Verify file provenance!",
            train_stats["num_tokens"],
            test_stats["num_tokens"],
        )

    train_sub, val_local, split_meta = create_deterministic_group_val_split(
        official_train, val_ratio=val_ratio, split_seed=split_seed, norm_policy="extended"
    )
    schema = FlatNERLabelSchema(ANERCORP_ENTITY_TYPES)
    provenance = {
        "dataset_name": "ANERcorp (CAMeL Lab Official Split 2020)",
        "source_url": "https://camel.abudhabi.nyu.edu/anercorp/",
        "license": "CAMeL Lab / Benajiba Academic Research License (verify terms on official page)",
        "revision": "camellab_2020_official_split",
        "tag_canonicalization": "B-PERS/I-PERS -> B-PER/I-PER (canonical 4-class IOB2: PER, LOC, ORG, MISC)",
        "official_train_file": train_stats,
        "official_test_file": test_stats,
        "local_validation_split": split_meta,
    }
    return {"train": train_sub, "validation": val_local, "test": official_test, "official_train_full": official_train}, schema, provenance


def load_wikiann_ar(
    revision: str = WIKIANN_AR_PINNED_REVISION,
    cache_dir: Optional[str] = None,
) -> Tuple[Dict[str, List[FlatNERExample]], FlatNERLabelSchema, Dict[str, Any]]:
    """Load official WikiANN Arabic (`unimelb-nlp/wikiann`, config='ar', pinned revision)."""
    from datasets import load_dataset

    config_name = "ar"
    if config_name != "ar":
        raise ValueError("WikiANN config must be strictly 'ar' (not 'arz').")

    ds = load_dataset(
        "unimelb-nlp/wikiann",
        name=config_name,
        revision=revision,
        cache_dir=cache_dir,
    )
    tag_names = list(ds["train"].features["ner_tags"].feature.names)
    splits: Dict[str, List[FlatNERExample]] = {}
    split_hashes: Dict[str, str] = {}

    for sp_name in ("train", "validation", "test"):
        h = hashlib.sha256()
        ex_list: List[FlatNERExample] = []
        for idx, row in enumerate(ds[sp_name]):
            tokens = [str(t) for t in row["tokens"]]
            tags = [tag_names[int(tid)] for tid in row["ner_tags"]]
            spans = decode_flat_iob2_to_spans(tags)
            ex_list.append(
                FlatNERExample(
                    example_id=f"wikiann_ar_{sp_name}_{idx:05d}",
                    tokens=tokens,
                    tags=tags,
                    gold_spans=spans,
                    source_split=sp_name,
                    raw_tags=list(tags),
                )
            )
            h.update((" ".join(tokens) + "\t" + " ".join(tags) + "\n").encode("utf-8"))
        splits[sp_name] = ex_list
        split_hashes[sp_name] = h.hexdigest()

    schema = FlatNERLabelSchema(WIKIANN_ENTITY_TYPES)
    provenance = {
        "dataset_name": "WikiANN Arabic (PAN-X)",
        "hf_dataset_id": "unimelb-nlp/wikiann",
        "config": "ar",
        "source_url": "https://huggingface.co/datasets/unimelb-nlp/wikiann",
        "license": "ODC-BY / Wikipedia CC-BY-SA (auto-annotated silver labels from Wikipedia links; Pan et al., ACL 2017)",
        "revision": revision,
        "tag_names": tag_names,
        "split_content_sha256": split_hashes,
        "annotation_caveat": (
            "WikiANN labels are automatically projected from Wikipedia cross-lingual links "
            "(silver-standard); noisy/incomplete spans are expected compared to human-annotated corpora."
        ),
    }
    return splits, schema, provenance


def create_synthetic_flat_ner_examples(
    num_examples: int = 32,
    entity_types: Sequence[str] = ANERCORP_ENTITY_TYPES,
    seed: int = 42,
) -> Tuple[List[FlatNERExample], FlatNERLabelSchema]:
    """Deterministic synthetic Arabic Flat NER dataset for offline CPU acceptance tests."""
    rng = random.Random(seed)
    vocab_words = [
        "افتتح", "رئيس", "جامعة", "القاهرة", "المؤتمر", "الدولي", "في", "مصر",
        "شركة", "الأهرام", "أعلنت", "عن", "مشروع", "جديد", "بالرياض", "أمس",
        "محمد", "أحمد", "الأمم", "المتحدة", "التعليم", "العالي", "بمدينة", "الإسكندرية",
    ]
    schema = FlatNERLabelSchema(entity_types)
    et_list = list(schema.entity_types)
    examples: List[FlatNERExample] = []
    for i in range(num_examples):
        n_w = rng.randint(6, 14)
        tokens = [rng.choice(vocab_words) for _ in range(n_w)]
        tags = ["O"] * n_w
        pos = rng.randint(0, max(0, n_w - 4))
        span_len = rng.randint(1, min(3, n_w - pos))
        et = et_list[i % len(et_list)]
        tags[pos] = f"B-{et}"
        for k in range(1, span_len):
            tags[pos + k] = f"I-{et}"
        examples.append(
            FlatNERExample(
                example_id=f"synth_flat_{i:04d}",
                tokens=tokens,
                tags=tags,
                gold_spans=decode_flat_iob2_to_spans(tags),
                source_split="synthetic",
                raw_tags=list(tags),
            )
        )
    return examples, schema


class FlatNERDataset(Dataset):
    """Token-aligned PyTorch Dataset for Flat Arabic NER (mutually exclusive IOB2 classes).

    Label alignment policy:
    - First subword of each word receives the integer BIO label ID in `[0, num_labels - 1]`.
    - Special tokens (`word_id is None`), padding, and non-first subword continuations
      receive `ignore_index = -100`.
    """

    def __init__(
        self,
        examples: Sequence[FlatNERExample],
        tokenizer: Any,
        schema: FlatNERLabelSchema,
        max_length: int = 512,
    ) -> None:
        self.examples = list(examples)
        self.tokenizer = tokenizer
        self.schema = schema
        self.max_length = int(max_length)
        self.pad_token_id = getattr(tokenizer, "pad_token_id", 0) or 0

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ex = self.examples[idx]
        enc = self.tokenizer(
            ex.tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_length,
            return_attention_mask=True,
        )
        input_ids: List[int] = list(enc["input_ids"])
        attention_mask: List[int] = list(enc["attention_mask"])
        word_ids: List[Optional[int]] = list(enc.word_ids())

        labels: List[int] = []
        seen_words = set()
        for wid in word_ids:
            if wid is None or wid in seen_words or wid >= len(ex.tags):
                labels.append(-100)
            else:
                seen_words.add(wid)
                labels.append(self.schema.label2id.get(ex.tags[wid], 0))

        return {
            "example_id": ex.example_id,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "word_ids": word_ids,
            "num_words": len(ex.tokens),
            "gold_spans": list(ex.gold_spans),
        }


def flat_ner_collate_fn(batch: Sequence[Dict[str, Any]], pad_token_id: int = 0) -> Dict[str, Any]:
    max_len = max(len(item["input_ids"]) for item in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)

    for i, item in enumerate(batch):
        L = len(item["input_ids"])
        input_ids[i, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
        attention_mask[i, :L] = torch.tensor(item["attention_mask"], dtype=torch.long)
        labels[i, :L] = torch.tensor(item["labels"], dtype=torch.long)

    return {
        "example_ids": [item["example_id"] for item in batch],
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "word_ids": [item["word_ids"] for item in batch],
        "num_words": [item["num_words"] for item in batch],
        "gold_spans": [item["gold_spans"] for item in batch],
    }
