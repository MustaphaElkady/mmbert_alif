"""Wojood 1.1 Official Data Manifest, Dual Arabic Normalization De-Overlap Policy & Entity-Loss Auditor.

Implements finalized Confirmatory v2 requirements:
1. Preserves official Wojood 1.1 train / validation / test splits untouched.
2. Reports overlap and duplicates under TWO explicit Arabic normalization policies:
   - `conservative`: removes Arabic diacritics and tatweel, normalizes punctuation and whitespace,
     lowercases Latin (preserves Alef variants, taa marbuta `ة/ه`, and alif maqsura `ى/ي`).
   - `extended`: additionally normalizes Alef variants (`أ/إ/آ/ٱ -> ا`), taa marbuta (`ة -> ه`),
     alif maqsura (`ى -> ي`), and Hamza seats (`ؤ -> و`, `ئ -> ي`).
3. Strict de-overlap policy:
   - Validation excludes normalized text groups present in official `train`.
   - Test excludes normalized text groups present in EITHER official `train` OR official `validation`.
   - Documents within-split duplicates and conflicting gold annotations.
4. Entity-level nested preservation audit on raw tags BEFORE Multi-label BIO conversion:
   - Raw entity count
   - Recoverable same-type nested entities
   - Entities completely lost during Multi-label BIO conversion
   - Boundary mismatches (shifted/split entities)
   - Affected sentence counts and percentages for all three splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import string
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.wojood_loader import (
    WojoodExample,
    extract_spans_from_token_tags,
    load_wojood_splits,
)
from src.metrics.arabic_metrics import normalize_arabic_text

Span = Tuple[int, int, str]

_DIACRITICS_TATWEEL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_PUNCT_CHARS = set(string.punctuation + "،؛؟«»ـ…“”‘’–—")
_WHITESPACE_RE = re.compile(r"\s+")

NORMALIZATION_POLICIES = ("conservative", "extended")


def normalize_wojood_sentence_key(tokens: Sequence[str], policy: str = "extended") -> str:
    """Canonical Arabic-normalized text key under `conservative` or `extended` policy."""
    raw = " ".join(tokens)
    if policy == "extended":
        return normalize_arabic_text(raw)
    if policy == "conservative":
        # Remove diacritics & tatweel; normalize punctuation, whitespace, and Latin case ONLY
        out = _DIACRITICS_TATWEEL_RE.sub("", raw)
        out = "".join(ch if ch not in _PUNCT_CHARS else " " for ch in out)
        return _WHITESPACE_RE.sub(" ", out.lower()).strip()
    raise ValueError(f"Unsupported normalization policy '{policy}'. Use 'conservative' or 'extended'.")


def extract_raw_spans_with_same_type_stack(token_tags: Sequence[Sequence[str]]) -> List[Span]:
    """Reconstruct entity spans from raw per-token tag lists allowing same-type nesting."""
    active_stacks: Dict[str, List[int]] = defaultdict(list)
    spans: List[Span] = []

    for idx, tags in enumerate(token_tags):
        b_counts: Dict[str, int] = defaultdict(int)
        i_counts: Dict[str, int] = defaultdict(int)
        for tag in tags:
            if not tag or tag == "O":
                continue
            if tag.startswith("B-"):
                b_counts[tag[2:]] += 1
            elif tag.startswith("I-"):
                i_counts[tag[2:]] += 1
            else:
                b_counts[tag] += 1

        all_types = set(active_stacks.keys()) | set(b_counts.keys()) | set(i_counts.keys())
        for etype in all_types:
            stack = active_stacks[etype]
            n_i = i_counts.get(etype, 0)
            n_b = b_counts.get(etype, 0)

            while len(stack) > n_i:
                start_idx = stack.pop()
                spans.append((start_idx, idx, etype))

            while len(stack) < n_i:
                stack.append(idx)

            for _ in range(n_b):
                stack.append(idx)

    n_tok = len(token_tags)
    for etype, stack in active_stacks.items():
        while stack:
            spans.append((stack.pop(), n_tok, etype))

    return sorted(spans, key=lambda s: (s[0], s[1], s[2]))


def _spans_overlap_same_type(a: Span, b: Span) -> bool:
    return a[2] == b[2] and max(a[0], b[0]) < min(a[1], b[1])


def audit_same_type_entity_loss_on_examples(examples: Sequence[WojoodExample]) -> Dict[str, Any]:
    """Quantify exact entity-level preservation, loss, and boundary mismatches during Multi-label BIO conversion."""
    raw_total = 0
    bio_total = 0
    recoverable_same_type_nested = 0
    entities_completely_lost = 0
    boundary_mismatches = 0
    spurious_split_entities = 0
    affected_sentences = 0
    sample_diffs: List[Dict[str, Any]] = []

    for idx, ex in enumerate(examples):
        raw_spans = extract_raw_spans_with_same_type_stack(ex.token_tags)
        bio_spans = extract_spans_from_token_tags(ex.token_tags)

        raw_total += len(raw_spans)
        bio_total += len(bio_spans)

        for i, (s1, e1, t1) in enumerate(raw_spans):
            if any(
                i != j and t1 == t2 and s2 <= s1 and e1 <= e2 and (s2 < s1 or e1 < e2)
                for j, (s2, e2, t2) in enumerate(raw_spans)
            ):
                recoverable_same_type_nested += 1

        raw_set = set(raw_spans)
        bio_set = set(bio_spans)
        unmatched_raw = sorted(raw_set - bio_set)
        unmatched_bio = sorted(bio_set - raw_set)

        if unmatched_raw or unmatched_bio:
            affected_sentences += 1
            spurious_split_entities += len(unmatched_bio)
            sent_lost = 0
            sent_mismatch = 0
            # Partition unmatched raw entities into boundary mismatches (overlap an unmatched BIO span of same type)
            # vs completely lost (no unmatched BIO span of same type overlaps them).
            for r_sp in unmatched_raw:
                if any(_spans_overlap_same_type(r_sp, b_sp) for b_sp in unmatched_bio):
                    sent_mismatch += 1
                else:
                    sent_lost += 1
            entities_completely_lost += sent_lost
            boundary_mismatches += sent_mismatch

            if len(sample_diffs) < 5:
                sample_diffs.append(
                    {
                        "sentence_idx": idx,
                        "example_id": ex.example_id,
                        "tokens": ex.tokens[:20],
                        "unmatched_raw": unmatched_raw,
                        "unmatched_bio": unmatched_bio,
                        "completely_lost": sent_lost,
                        "boundary_mismatches": sent_mismatch,
                    }
                )

    total_affected_entities = entities_completely_lost + boundary_mismatches
    return {
        "n_sentences": len(examples),
        "raw_entity_count": raw_total,
        "multilabel_bio_entity_count": bio_total,
        "net_entity_count_diff": raw_total - bio_total,
        "recoverable_same_type_nested_entities": recoverable_same_type_nested,
        "entities_completely_lost_in_bio": entities_completely_lost,
        "boundary_mismatches_in_bio": boundary_mismatches,
        "exact_raw_entities_lost_or_shifted_in_bio": total_affected_entities,
        "spurious_split_entities_in_bio": spurious_split_entities,
        "entity_loss_or_mismatch_pct": round(100.0 * total_affected_entities / max(1, raw_total), 4),
        "affected_sentences": affected_sentences,
        "affected_sentences_pct": round(100.0 * affected_sentences / max(1, len(examples)), 4),
        "sample_diffs": sample_diffs,
    }


def _audit_within_split_duplicates(examples: Sequence[WojoodExample], policy: str) -> Dict[str, Any]:
    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, ex in enumerate(examples):
        groups[normalize_wojood_sentence_key(ex.tokens, policy=policy)].append(idx)

    dup_groups = {k: idxs for k, idxs in groups.items() if len(idxs) > 1}
    extra_dup_sentences = sum(len(idxs) - 1 for idxs in dup_groups.values())
    total_sentences_in_dup_groups = sum(len(idxs) for idxs in dup_groups.values())

    conflicting_groups = 0
    conflicting_sentences = 0
    for idxs in dup_groups.values():
        if len({tuple(examples[i].gold_spans) for i in idxs}) > 1:
            conflicting_groups += 1
            conflicting_sentences += len(idxs)

    return {
        "policy": policy,
        "total_sentences": len(examples),
        "unique_normalized_groups": len(groups),
        "duplicate_normalized_groups": len(dup_groups),
        "extra_duplicate_sentences": extra_dup_sentences,
        "sentences_in_duplicate_groups": total_sentences_in_dup_groups,
        "within_split_dup_rate_pct": round(100.0 * extra_dup_sentences / max(1, len(examples)), 4),
        "conflicting_annotation_groups": conflicting_groups,
        "conflicting_annotation_sentences": conflicting_sentences,
    }


def compute_deoverlap_masks(
    train_examples: Sequence[WojoodExample],
    val_examples: Sequence[WojoodExample],
    test_examples: Sequence[WojoodExample] = (),
    policy: str = "extended",
) -> Dict[str, Any]:
    """Compute strict normalized-text de-overlap masks under `conservative` or `extended` policy."""
    train_keys: Dict[str, Set[Tuple[Span, ...]]] = defaultdict(set)
    for ex in train_examples:
        train_keys[normalize_wojood_sentence_key(ex.tokens, policy=policy)].add(tuple(ex.gold_spans))

    val_keys: Dict[str, Set[Tuple[Span, ...]]] = defaultdict(set)
    val_keep_mask: List[bool] = []
    val_excluded_indices: List[int] = []
    val_cross_conflict = 0

    for idx, ex in enumerate(val_examples):
        k = normalize_wojood_sentence_key(ex.tokens, policy=policy)
        g = tuple(ex.gold_spans)
        val_keys[k].add(g)
        if k in train_keys:
            val_keep_mask.append(False)
            val_excluded_indices.append(idx)
            if g not in train_keys[k]:
                val_cross_conflict += 1
        else:
            val_keep_mask.append(True)

    train_or_val_keys = set(train_keys.keys()) | set(val_keys.keys())
    test_keep_mask: List[bool] = []
    test_excluded_in_train: List[int] = []
    test_excluded_in_val_only: List[int] = []
    test_excluded_union: List[int] = []
    test_cross_conflict = 0

    for idx, ex in enumerate(test_examples):
        k = normalize_wojood_sentence_key(ex.tokens, policy=policy)
        g = tuple(ex.gold_spans)
        in_tr = k in train_keys
        in_va = k in val_keys
        if in_tr:
            test_excluded_in_train.append(idx)
        elif in_va:
            test_excluded_in_val_only.append(idx)
        if k in train_or_val_keys:
            test_keep_mask.append(False)
            test_excluded_union.append(idx)
            ref_annots = train_keys.get(k, set()) | val_keys.get(k, set())
            if g not in ref_annots:
                test_cross_conflict += 1
        else:
            test_keep_mask.append(True)

    policy_desc = (
        "remove diacritics/tatweel + normalize punctuation/whitespace/Latin case (preserves alef, taa marbuta, alif maqsura)"
        if policy == "conservative"
        else "conservative + normalize alef variants, taa marbuta (ة->ه), alif maqsura (ى->ي), hamza seats"
    )
    return {
        "policy": {
            "name": policy,
            "description": policy_desc,
            "validation_rule": "exclude normalized text groups present in official train",
            "test_rule": "exclude normalized text groups present in official train OR official validation",
            "official_splits_preserved": True,
        },
        "validation": {
            "official_count": len(val_examples),
            "excluded_in_train_count": len(val_excluded_indices),
            "excluded_pct": round(100.0 * len(val_excluded_indices) / max(1, len(val_examples)), 4),
            "deoverlapped_count": sum(val_keep_mask),
            "cross_split_conflicting_annotations": val_cross_conflict,
            "excluded_indices": val_excluded_indices,
            "keep_mask": val_keep_mask,
        },
        "test": {
            "official_count": len(test_examples),
            "excluded_in_train_count": len(test_excluded_in_train),
            "excluded_in_val_only_count": len(test_excluded_in_val_only),
            "excluded_in_train_or_val_count": len(test_excluded_union),
            "excluded_pct": round(100.0 * len(test_excluded_union) / max(1, len(test_examples)), 4),
            "deoverlapped_count": sum(test_keep_mask),
            "cross_split_conflicting_annotations": test_cross_conflict,
            "excluded_indices": test_excluded_union,
            "keep_mask": test_keep_mask,
        },
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dataset_fingerprints(
    data_dir: Optional[Path],
    split_sentence_counts: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Compute SHA-256 hashes, file sizes, and sentence counts for train.csv, val.csv, test.csv."""
    counts = split_sentence_counts or {}
    file_map = {
        "train": "train.csv",
        "validation": "val.csv",
        "test": "test.csv",
    }
    files_info: Dict[str, Any] = {}
    composite = hashlib.sha256()
    base = Path(data_dir) if data_dir is not None else None

    for split_name, fname in file_map.items():
        fpath = (base / fname) if base is not None else None
        exists = bool(fpath is not None and fpath.is_file())
        sha = _sha256_file(fpath) if exists and fpath is not None else None
        size_bytes = int(fpath.stat().st_size) if exists and fpath is not None else None
        sent_count = int(counts[split_name]) if split_name in counts else None
        files_info[fname] = {
            "split": split_name,
            "path": str(fpath) if fpath is not None else None,
            "exists": exists,
            "sha256": sha,
            "size_bytes": size_bytes,
            "sentence_count": sent_count,
        }
        composite.update(f"{fname}:{sha or 'MISSING'}:{sent_count}\n".encode("utf-8"))

    return {
        "data_dir": str(data_dir) if data_dir is not None else None,
        "composite_sha256": composite.hexdigest(),
        "files": files_info,
    }


def build_wojood_data_manifest(
    data_dir: Path,
    output_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build complete official Wojood 1.1 data manifest under BOTH conservative & extended normalization."""
    splits, schema = load_wojood_splits(data_dir=str(data_dir), ner_mode="nested")
    train_ex = splits["train"]
    val_ex = splits["validation"]
    test_ex = splits.get("test", [])

    split_counts = {
        "train": len(train_ex),
        "validation": len(val_ex),
        "test": len(test_ex),
    }
    fingerprints = compute_dataset_fingerprints(data_dir, split_sentence_counts=split_counts)

    within_by_policy: Dict[str, Any] = {}
    cross_by_policy: Dict[str, Any] = {}
    for pol in NORMALIZATION_POLICIES:
        within_by_policy[pol] = {
            "train": _audit_within_split_duplicates(train_ex, policy=pol),
            "validation": _audit_within_split_duplicates(val_ex, policy=pol),
            "test": _audit_within_split_duplicates(test_ex, policy=pol),
        }
        deov = compute_deoverlap_masks(train_ex, val_ex, test_ex, policy=pol)
        cross_by_policy[pol] = {
            "policy": deov["policy"],
            "validation": {k: v for k, v in deov["validation"].items() if k != "keep_mask"},
            "test": {k: v for k, v in deov["test"].items() if k != "keep_mask"},
        }

    manifest = {
        "data_dir": str(data_dir),
        "dataset_fingerprints": fingerprints,
        "num_entity_types": len(schema.entity_types),
        "num_bio_labels": schema.num_labels,
        "official_split_sizes": split_counts,
        "normalization_policies": list(NORMALIZATION_POLICIES),
        "within_split_duplicates_by_policy": within_by_policy,
        "cross_split_deoverlap_by_policy": cross_by_policy,
        "same_type_bio_entity_loss": {
            "train": audit_same_type_entity_loss_on_examples(train_ex),
            "validation": audit_same_type_entity_loss_on_examples(val_ex),
            "test": audit_same_type_entity_loss_on_examples(test_ex),
        },
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Official Wojood 1.1 Confirmatory Data Manifest (CPU-only)")
    parser.add_argument("--data_dir", type=str, default="data/wojood")
    parser.add_argument("--output_json", type=str, default="results/confirmatory_wojood_v2/wojood_data_manifest.json")
    args = parser.parse_args()

    m = build_wojood_data_manifest(Path(args.data_dir), Path(args.output_json))
    print("=== OFFICIAL WOJOOD 1.1 DATA MANIFEST (Dual Normalization + Entity-Level Same-Type Audit) ===")
    print("Official split sizes:", m["official_split_sizes"])
    fp = m["dataset_fingerprints"]
    print(f"Composite SHA-256: {fp['composite_sha256']}")
    for fname, finfo in fp["files"].items():
        print(
            f"  {fname:10s} | exists={finfo['exists']} | bytes={finfo['size_bytes']} "
            f"| sents={finfo['sentence_count']} | sha256={finfo['sha256']}"
        )

    for pol in NORMALIZATION_POLICIES:
        print(f"\n--- Normalization Policy: [{pol.upper()}] ---")
        print("  Within-Split Duplicates & Conflicting Annotations:")
        for sp, d in m["within_split_duplicates_by_policy"][pol].items():
            print(
                f"    {sp:10s}: total={d['total_sentences']:5d} | unique={d['unique_normalized_groups']:5d} "
                f"| dup_groups={d['duplicate_normalized_groups']:4d} | extra_dups={d['extra_duplicate_sentences']:4d} ({d['within_split_dup_rate_pct']:.2f}%) "
                f"| conflicting_groups={d['conflicting_annotation_groups']:3d}"
            )
        v = m["cross_split_deoverlap_by_policy"][pol]["validation"]
        t = m["cross_split_deoverlap_by_policy"][pol]["test"]
        print(
            f"  Cross-Split Val  (excl in train):       {v['official_count']} -> {v['deoverlapped_count']} "
            f"(excluded={v['excluded_in_train_count']}, {v['excluded_pct']:.2f}%, cross_conflicts={v['cross_split_conflicting_annotations']})"
        )
        print(
            f"  Cross-Split Test (excl in train U val): {t['official_count']} -> {t['deoverlapped_count']} "
            f"(in_train={t['excluded_in_train_count']}, in_val_only={t['excluded_in_val_only_count']}, "
            f"union={t['excluded_in_train_or_val_count']}, {t['excluded_pct']:.2f}%, cross_conflicts={t['cross_split_conflicting_annotations']})"
        )

    print("\n--- Entity-Level Nested Preservation Audit (Raw Stack vs Multi-Label BIO) ---")
    for sp, e in m["same_type_bio_entity_loss"].items():
        print(
            f"  {sp:10s}: raw={e['raw_entity_count']:5d} | bio={e['multilabel_bio_entity_count']:5d} "
            f"| recoverable_same_type={e['recoverable_same_type_nested_entities']:4d} "
            f"| completely_lost={e['entities_completely_lost_in_bio']:4d} "
            f"| boundary_mismatches={e['boundary_mismatches_in_bio']:4d} "
            f"| total_affected_ent={e['exact_raw_entities_lost_or_shifted_in_bio']:4d} ({e['entity_loss_or_mismatch_pct']:.2f}%) "
            f"| affected_sents={e['affected_sentences']:4d} ({e['affected_sentences_pct']:.2f}%)"
        )
    print(f"\nSaved manifest -> {args.output_json}")


if __name__ == "__main__":
    main()
