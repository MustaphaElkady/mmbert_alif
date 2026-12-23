"""Reusable Data Integrity Manifest Generator for Flat Arabic NER (ANERcorp & WikiANN Arabic).

Records:
- Dataset provenance, license, revision, download timestamp, SHA-256 fingerprints & file sizes
- Sentence/token/entity counts, entity-type distribution, sentence-length & entity-length distributions
- Invalid BIO transitions, empty sentences, missing values, unknown labels
- Within-split duplicates, conflicting annotations, and cross-split overlap under
  `official`, `conservative`, and `extended` policies (reusing Wojood normalization)
- Tokenization & truncation audit (number of sentences and entities affected by truncation)
- Strict held-out test-label protection before protocol lock (`audit_test_labels=False` default):
  only text-only overlap masks, sentence/token counts, and file fingerprints are computed on test
  until locked evaluation explicitly enables test-label audits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.data.flat_ner_loader import (
    FlatNERExample,
    WIKIANN_AR_PINNED_REVISION,
    audit_iob2_transitions,
    load_anercorp_camellab,
    load_wikiann_ar,
)
from src.eval.wojood_data_manifest import NORMALIZATION_POLICIES, normalize_wojood_sentence_key


def _length_stats(lengths: Sequence[int]) -> Dict[str, Any]:
    if not lengths:
        return {"count": 0, "min": 0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0, "mean": 0.0}
    arr = np.asarray(lengths, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": int(arr.min()),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
        "max": int(arr.max()),
        "mean": round(float(arr.mean()), 2),
    }


def _audit_split_integrity(
    examples: Sequence[FlatNERExample],
    include_labels: bool = True,
) -> Dict[str, Any]:
    sent_lens = [len(ex.tokens) for ex in examples]
    empty_sents = sum(1 for n in sent_lens if n == 0)
    out: Dict[str, Any] = {
        "num_sentences": len(examples),
        "num_tokens": int(sum(sent_lens)),
        "empty_sentences": int(empty_sents),
        "sentence_length_distribution": _length_stats(sent_lens),
        "labels_audited": bool(include_labels),
    }
    if not include_labels:
        out["note"] = "Test-label-dependent distributions deferred until locked evaluation."
        return out

    ent_type_counts: Counter = Counter()
    ent_lens: List[int] = []
    o_to_i = 0
    mismatch_i = 0
    for ex in examples:
        tr = audit_iob2_transitions(ex.tags)
        o_to_i += tr["o_to_i_transitions"]
        mismatch_i += tr["type_mismatch_i_transitions"]
        for s, e, t in ex.gold_spans:
            ent_type_counts[t] += 1
            ent_lens.append(int(e - s))

    out["num_entities"] = int(sum(ent_type_counts.values()))
    out["entity_type_distribution"] = dict(sorted(ent_type_counts.items()))
    out["entity_length_distribution"] = _length_stats(ent_lens)
    out["invalid_bio_transitions"] = {
        "o_to_i": int(o_to_i),
        "type_mismatch_i": int(mismatch_i),
        "total": int(o_to_i + mismatch_i),
    }
    return out


def _audit_within_split_dups(
    examples: Sequence[FlatNERExample],
    policy: str,
    include_labels: bool = True,
) -> Dict[str, Any]:
    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, ex in enumerate(examples):
        groups[normalize_wojood_sentence_key(ex.tokens, policy=policy)].append(idx)
    dup_groups = {k: idxs for k, idxs in groups.items() if len(idxs) > 1}
    extra_dups = sum(len(idxs) - 1 for idxs in dup_groups.values())

    res: Dict[str, Any] = {
        "policy": policy,
        "total_sentences": len(examples),
        "unique_normalized_groups": len(groups),
        "duplicate_normalized_groups": len(dup_groups),
        "extra_duplicate_sentences": int(extra_dups),
        "within_split_dup_rate_pct": round(100.0 * extra_dups / max(1, len(examples)), 4),
    }
    if include_labels:
        conflicts = sum(
            1 for idxs in dup_groups.values() if len({tuple(examples[i].gold_spans) for i in idxs}) > 1
        )
        res["conflicting_annotation_groups"] = int(conflicts)
    else:
        res["conflicting_annotation_groups"] = None
    return res


def compute_flat_deoverlap_masks(
    train_examples: Sequence[FlatNERExample],
    val_examples: Sequence[FlatNERExample],
    test_examples: Sequence[FlatNERExample],
    policy: str = "extended",
    audit_test_conflicts: bool = False,
) -> Dict[str, Any]:
    """Compute strict normalized-text de-overlap masks for validation and test splits."""
    train_keys = {normalize_wojood_sentence_key(ex.tokens, policy=policy) for ex in train_examples}
    val_keys = {normalize_wojood_sentence_key(ex.tokens, policy=policy) for ex in val_examples}
    train_span_map: Dict[str, set] = defaultdict(set)
    val_span_map: Dict[str, set] = defaultdict(set)
    for ex in train_examples:
        train_span_map[normalize_wojood_sentence_key(ex.tokens, policy=policy)].add(tuple(ex.gold_spans))
    for ex in val_examples:
        val_span_map[normalize_wojood_sentence_key(ex.tokens, policy=policy)].add(tuple(ex.gold_spans))

    val_keep: List[bool] = []
    val_excl: List[int] = []
    val_conflicts = 0
    for i, ex in enumerate(val_examples):
        k = normalize_wojood_sentence_key(ex.tokens, policy=policy)
        if k in train_keys:
            val_keep.append(False)
            val_excl.append(i)
            if tuple(ex.gold_spans) not in train_span_map[k]:
                val_conflicts += 1
        else:
            val_keep.append(True)

    test_keep: List[bool] = []
    test_in_train: List[int] = []
    test_in_val_only: List[int] = []
    test_excl: List[int] = []
    test_conflicts = 0
    for i, ex in enumerate(test_examples):
        k = normalize_wojood_sentence_key(ex.tokens, policy=policy)
        in_tr = k in train_keys
        in_va = k in val_keys
        if in_tr or in_va:
            test_keep.append(False)
            test_excl.append(i)
            if in_tr:
                test_in_train.append(i)
            else:
                test_in_val_only.append(i)
            if audit_test_conflicts:
                ref_spans = (train_span_map[k] if in_tr else set()) | (val_span_map[k] if in_va else set())
                if tuple(ex.gold_spans) not in ref_spans:
                    test_conflicts += 1
        else:
            test_keep.append(True)

    return {
        "policy": policy,
        "validation": {
            "official_count": len(val_examples),
            "excluded_in_train_count": len(val_excl),
            "excluded_pct": round(100.0 * len(val_excl) / max(1, len(val_examples)), 4),
            "deoverlapped_count": int(sum(val_keep)),
            "cross_split_conflicting_annotations": int(val_conflicts),
            "keep_mask": val_keep,
            "keep_mask_sha256": hashlib.sha256(
                "".join("1" if b else "0" for b in val_keep).encode("utf-8")
            ).hexdigest(),
        },
        "test": {
            "official_count": len(test_examples),
            "excluded_in_train_count": len(test_in_train),
            "excluded_in_val_only_count": len(test_in_val_only),
            "excluded_in_train_or_val_count": len(test_excl),
            "excluded_pct": round(100.0 * len(test_excl) / max(1, len(test_examples)), 4),
            "deoverlapped_count": int(sum(test_keep)),
            "cross_split_conflicting_annotations": int(test_conflicts) if audit_test_conflicts else None,
            "keep_mask": test_keep,
            "keep_mask_sha256": hashlib.sha256(
                "".join("1" if b else "0" for b in test_keep).encode("utf-8")
            ).hexdigest(),
        },
    }


def audit_truncation_impact(
    examples: Sequence[FlatNERExample],
    tokenizer: Any,
    max_length: int = 512,
    include_labels: bool = True,
) -> Dict[str, Any]:
    """Quantify sentences and entity spans affected by subword truncation at `max_length`."""
    truncated_sents = 0
    entities_truncated = 0
    subword_lens: List[int] = []
    for ex in examples:
        enc = tokenizer(
            ex.tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=max_length,
            return_attention_mask=False,
        )
        wids = [w for w in enc.word_ids() if w is not None]
        subword_lens.append(len(enc["input_ids"]))
        max_kept_word = max(wids) if wids else -1
        if max_kept_word < len(ex.tokens) - 1:
            truncated_sents += 1
            if include_labels:
                for s, e, _ in ex.gold_spans:
                    if e - 1 > max_kept_word:
                        entities_truncated += 1

    return {
        "max_length": int(max_length),
        "subword_length_distribution": _length_stats(subword_lens),
        "truncated_sentences": int(truncated_sents),
        "truncated_sentences_pct": round(100.0 * truncated_sents / max(1, len(examples)), 4),
        "entities_affected_by_truncation": int(entities_truncated) if include_labels else None,
    }


def build_flat_ner_manifest(
    dataset_name: str,
    splits: Dict[str, List[FlatNERExample]],
    schema_dict: Dict[str, Any],
    provenance: Dict[str, Any],
    tokenizer: Optional[Any] = None,
    max_length: int = 512,
    audit_test_labels: bool = False,
    output_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate complete reproducible JSON manifest for a Flat Arabic NER benchmark."""
    train_ex = splits["train"]
    val_ex = splits["validation"]
    test_ex = splits["test"]

    comp = hashlib.sha256()
    for sp_name, exs in (("train", train_ex), ("validation", val_ex), ("test", test_ex)):
        h = hashlib.sha256()
        for ex in exs:
            h.update((" ".join(ex.tokens) + "\n").encode("utf-8"))
        comp.update(f"{sp_name}:{len(exs)}:{h.hexdigest()}\n".encode("utf-8"))

    within_by_policy: Dict[str, Any] = {}
    cross_by_policy: Dict[str, Any] = {}
    for pol in NORMALIZATION_POLICIES:
        within_by_policy[pol] = {
            "train": _audit_within_split_dups(train_ex, policy=pol, include_labels=True),
            "validation": _audit_within_split_dups(val_ex, policy=pol, include_labels=True),
            "test": _audit_within_split_dups(test_ex, policy=pol, include_labels=audit_test_labels),
        }
        deov = compute_flat_deoverlap_masks(
            train_ex, val_ex, test_ex, policy=pol, audit_test_conflicts=audit_test_labels
        )
        cross_by_policy[pol] = {
            "policy": pol,
            "validation": {k: v for k, v in deov["validation"].items() if k != "keep_mask"},
            "test": {k: v for k, v in deov["test"].items() if k != "keep_mask"},
        }

    truncation_audit = None
    if tokenizer is not None:
        truncation_audit = {
            "train": audit_truncation_impact(train_ex, tokenizer, max_length=max_length, include_labels=True),
            "validation": audit_truncation_impact(val_ex, tokenizer, max_length=max_length, include_labels=True),
            "test": audit_truncation_impact(test_ex, tokenizer, max_length=max_length, include_labels=audit_test_labels),
        }

    manifest = {
        "dataset": dataset_name,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "test_labels_audited": bool(audit_test_labels),
        "provenance": provenance,
        "composite_text_sha256": comp.hexdigest(),
        "label_schema": schema_dict,
        "normalization_policies": ["official", *NORMALIZATION_POLICIES],
        "split_integrity": {
            "train": _audit_split_integrity(train_ex, include_labels=True),
            "validation": _audit_split_integrity(val_ex, include_labels=True),
            "test": _audit_split_integrity(test_ex, include_labels=audit_test_labels),
        },
        "within_split_duplicates_by_policy": within_by_policy,
        "cross_split_deoverlap_by_policy": cross_by_policy,
        "truncation_audit": truncation_audit,
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Flat Arabic NER Data Integrity Manifest (CPU-only)")
    parser.add_argument("--dataset", type=str, choices=["anercorp", "wikiann_ar"], required=True)
    parser.add_argument("--data_dir", type=str, default="data/anercorp")
    parser.add_argument("--wikiann_revision", type=str, default=WIKIANN_AR_PINNED_REVISION)
    parser.add_argument("--model_name_or_path", type=str, default="jhu-clsp/mmbert-base")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--skip_tokenizer_audit", action="store_true")
    parser.add_argument("--audit_test_labels", action="store_true", help="ONLY enable during locked test audit.")
    parser.add_argument("--output_json", type=str, required=True)
    args = parser.parse_args()

    if args.dataset == "anercorp":
        splits, schema, prov = load_anercorp_camellab(args.data_dir)
    else:
        splits, schema, prov = load_wikiann_ar(revision=args.wikiann_revision)

    tokenizer = None
    if not args.skip_tokenizer_audit:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)

    m = build_flat_ner_manifest(
        dataset_name=args.dataset,
        splits=splits,
        schema_dict=schema.to_dict(),
        provenance=prov,
        tokenizer=tokenizer,
        max_length=args.max_length,
        audit_test_labels=bool(args.audit_test_labels),
        output_json=Path(args.output_json),
    )
    print(f"=== FLAT NER MANIFEST [{args.dataset.upper()}] | test_labels_audited={args.audit_test_labels} ===")
    print("Composite text SHA-256:", m["composite_text_sha256"])
    for sp, info in m["split_integrity"].items():
        print(f"  {sp:10s}: sents={info['num_sentences']:6d} | tokens={info['num_tokens']:7d} | entities={info.get('num_entities', 'DEFERRED')}")
    for pol in NORMALIZATION_POLICIES:
        v = m["cross_split_deoverlap_by_policy"][pol]["validation"]
        t = m["cross_split_deoverlap_by_policy"][pol]["test"]
        print(
            f"  [{pol:12s}] Val: {v['official_count']}->{v['deoverlapped_count']} (-{v['excluded_pct']:.2f}%) | "
            f"Test: {t['official_count']}->{t['deoverlapped_count']} (-{t['excluded_pct']:.2f}%)"
        )
    print(f"Saved manifest -> {args.output_json}")


if __name__ == "__main__":
    main()
