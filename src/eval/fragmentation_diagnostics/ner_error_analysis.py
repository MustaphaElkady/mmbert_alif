"""Phase B — Deterministic One-to-One Nested NER Error Analysis & Granular Metrics.

Classifies every gold and predicted entity span into mutually documented categories:
- exact_match
- missing_entity
- wrong_entity_type
- incorrect_start_boundary
- incorrect_end_boundary
- incorrect_both_boundaries
- spurious_entity
- nested_structure_error (gold inner span predicted accurately, but enclosing outer span missed)

Reports separately:
- Nested Micro-F1, Inner Entity F1, Outer Entity F1
- Gold-inner span recall (inner gold found anywhere in pred_all)
- Nested structure recall (inner gold found inside a predicted outer span in pred_inner)
- Boundary F1 (type-agnostic exact span boundaries)
- Per-entity-type and per-entity-length (1, 2, 3, 4+) metrics
- Sentence-level paired counts for bootstrap uncertainty.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Sequence, Set, Tuple

from src.metrics.arabic_metrics import (
    Span,
    _micro_prf,
    filter_inner_nested_spans,
    filter_outermost_flat_spans,
)


def _overlap_len(a: Span, b: Span) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def _len_bucket(span: Span) -> str:
    L = int(span[1] - span[0])
    if L <= 1:
        return "1"
    if L == 2:
        return "2"
    if L == 3:
        return "3"
    return "4+"


def match_sentence_spans_one_to_one(
    gold_spans: Sequence[Span],
    pred_spans: Sequence[Span],
) -> Dict[str, Any]:
    """Deterministic greedy one-to-one span matcher with explicit nested-structure accounting."""
    g_list = sorted({(int(s[0]), int(s[1]), str(s[2])) for s in gold_spans})
    p_list = sorted({(int(s[0]), int(s[1]), str(s[2])) for s in pred_spans})
    g_set = set(g_list)
    p_set = set(p_list)

    g_inner_set = set(filter_inner_nested_spans(g_list))
    p_inner_set = set(filter_inner_nested_spans(p_list))

    used_g: Set[int] = set()
    used_p: Set[int] = set()
    gold_category: Dict[Span, str] = {}
    pred_category: Dict[Span, str] = {}

    # 1. Exact matches (start, end, type)
    p_idx_map = {sp: i for i, sp in enumerate(p_list)}
    for gi, g in enumerate(g_list):
        if g in p_idx_map and p_idx_map[g] not in used_p:
            pi = p_idx_map[g]
            used_g.add(gi)
            used_p.add(pi)
            if g in g_inner_set and g not in p_inner_set:
                # Inner entity was accurately localized & typed, but its enclosing outer span was missed!
                gold_category[g] = "nested_structure_error"
                pred_category[p_list[pi]] = "nested_structure_error"
            else:
                gold_category[g] = "exact_match"
                pred_category[p_list[pi]] = "exact_match"

    # 2. Same boundary (start, end), wrong entity type (deterministic order)
    for gi, g in enumerate(g_list):
        if gi in used_g:
            continue
        for pi, p in enumerate(p_list):
            if pi in used_p:
                continue
            if g[0] == p[0] and g[1] == p[1] and g[2] != p[2]:
                used_g.add(gi)
                used_p.add(pi)
                gold_category[g] = "wrong_entity_type"
                pred_category[p] = "wrong_entity_type"
                break

    # 3. Same type overlapping boundary errors — deterministic max-overlap one-to-one matching
    candidates: List[Tuple[int, int, int, int, int]] = []
    for gi, g in enumerate(g_list):
        if gi in used_g:
            continue
        for pi, p in enumerate(p_list):
            if pi in used_p:
                continue
            if g[2] == p[2]:
                ov = _overlap_len(g, p)
                if ov > 0:
                    # Prefer larger overlap, then smaller total length diff, then deterministic index order
                    len_diff = abs((g[1] - g[0]) - (p[1] - p[0]))
                    candidates.append((-ov, len_diff, gi, pi, ov))
    candidates.sort()
    for _, _, gi, pi, _ in candidates:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        g, p = g_list[gi], p_list[pi]
        if g[0] != p[0] and g[1] == p[1]:
            cat = "incorrect_start_boundary"
        elif g[0] == p[0] and g[1] != p[1]:
            cat = "incorrect_end_boundary"
        else:
            cat = "incorrect_both_boundaries"
        gold_category[g] = cat
        pred_category[p] = cat

    # 4. Remaining unmatched gold = missing_entity; unmatched pred = spurious_entity
    for gi, g in enumerate(g_list):
        if gi not in used_g:
            gold_category[g] = "missing_entity"
    for pi, p in enumerate(p_list):
        if pi not in used_p:
            pred_category[p] = "spurious_entity"

    # Distinguish inner recognized (outer missed) vs genuinely missed inner entity
    inner_recognized_outer_missed = sum(1 for g in g_inner_set if g in p_set and g not in p_inner_set)
    inner_fully_recovered = sum(1 for g in g_inner_set if g in p_inner_set)
    inner_genuinely_missed = sum(1 for g in g_inner_set if g not in p_set)

    return {
        "gold_category": gold_category,
        "pred_category": pred_category,
        "inner_fully_recovered": inner_fully_recovered,
        "inner_recognized_outer_missed": inner_recognized_outer_missed,
        "inner_genuinely_missed": inner_genuinely_missed,
    }


def analyze_ner_errors(
    gold_spans_list: Sequence[Sequence[Span]],
    pred_spans_list: Sequence[Sequence[Span]],
    sentence_ids: Sequence[str] | None = None,
) -> Dict[str, Any]:
    """Run complete Phase B NER error taxonomy and granular metric computation."""
    if len(gold_spans_list) != len(pred_spans_list):
        raise ValueError("Length mismatch between gold and predicted span lists.")

    cat_counts: Counter = Counter()
    spurious_count = 0
    inner_fully_rec = 0
    inner_rec_outer_missed = 0
    inner_genuinely_missed = 0

    nested_tp = nested_fp = nested_fn = 0
    inner_tp = inner_fp = inner_fn = 0
    outer_tp = outer_fp = outer_fn = 0
    bnd_tp = bnd_fp = bnd_fn = 0
    gold_inner_span_tp = gold_inner_span_fn = 0

    per_type = defaultdict(lambda: [0, 0, 0])  # tp, fp, fn
    per_len = defaultdict(lambda: [0, 0, 0])

    paired_counts = {
        "sentence_ids": list(sentence_ids) if sentence_ids is not None else [f"val_{i:05d}" for i in range(len(gold_spans_list))],
        "tp": [], "fp": [], "fn": [],
        "inner_tp": [], "inner_fp": [], "inner_fn": [],
        "gold_inner_span_tp": [], "gold_inner_span_fn": [],
    }
    per_sentence_gold_cats: List[Dict[Span, str]] = []

    for g_raw, p_raw in zip(gold_spans_list, pred_spans_list):
        g_set = {(int(s[0]), int(s[1]), str(s[2])) for s in g_raw}
        p_set = {(int(s[0]), int(s[1]), str(s[2])) for s in p_raw}

        g_inner = set(filter_inner_nested_spans(list(g_set)))
        p_inner = set(filter_inner_nested_spans(list(p_set)))
        g_outer = set(filter_outermost_flat_spans(list(g_set)))
        p_outer = set(filter_outermost_flat_spans(list(p_set)))

        m = match_sentence_spans_one_to_one(list(g_set), list(p_set))
        per_sentence_gold_cats.append(m["gold_category"])
        for cat in m["gold_category"].values():
            cat_counts[cat] += 1
        spurious_count += sum(1 for c in m["pred_category"].values() if c == "spurious_entity")

        inner_fully_rec += m["inner_fully_recovered"]
        inner_rec_outer_missed += m["inner_recognized_outer_missed"]
        inner_genuinely_missed += m["inner_genuinely_missed"]

        # Standard Nested, Inner, Outer, Boundary counts
        tp_n = len(p_set & g_set)
        fp_n = len(p_set - g_set)
        fn_n = len(g_set - p_set)
        nested_tp += tp_n; nested_fp += fp_n; nested_fn += fn_n

        tp_i = len(p_inner & g_inner)
        fp_i = len(p_inner - g_inner)
        fn_i = len(g_inner - p_inner)
        inner_tp += tp_i; inner_fp += fp_i; inner_fn += fn_i

        outer_tp += len(p_outer & g_outer)
        outer_fp += len(p_outer - g_outer)
        outer_fn += len(g_outer - p_outer)

        g_bnd = {(s[0], s[1]) for s in g_set}
        p_bnd = {(s[0], s[1]) for s in p_set}
        bnd_tp += len(p_bnd & g_bnd)
        bnd_fp += len(p_bnd - g_bnd)
        bnd_fn += len(g_bnd - p_bnd)

        gi_span_tp = len(g_inner & p_set)
        gi_span_fn = len(g_inner - p_set)
        gold_inner_span_tp += gi_span_tp
        gold_inner_span_fn += gi_span_fn

        paired_counts["tp"].append(tp_n)
        paired_counts["fp"].append(fp_n)
        paired_counts["fn"].append(fn_n)
        paired_counts["inner_tp"].append(tp_i)
        paired_counts["inner_fp"].append(fp_i)
        paired_counts["inner_fn"].append(fn_i)
        paired_counts["gold_inner_span_tp"].append(gi_span_tp)
        paired_counts["gold_inner_span_fn"].append(gi_span_fn)

        for sp in g_set & p_set:
            per_type[sp[2]][0] += 1
            per_len[_len_bucket(sp)][0] += 1
        for sp in p_set - g_set:
            per_type[sp[2]][1] += 1
            per_len[_len_bucket(sp)][1] += 1
        for sp in g_set - p_set:
            per_type[sp[2]][2] += 1
            per_len[_len_bucket(sp)][2] += 1

    np_, nr_, nf1 = _micro_prf(nested_tp, nested_fp, nested_fn)
    ip_, ir_, if1 = _micro_prf(inner_tp, inner_fp, inner_fn)
    op_, or_, of1 = _micro_prf(outer_tp, outer_fp, outer_fn)
    bp_, br_, bf1 = _micro_prf(bnd_tp, bnd_fp, bnd_fn)

    total_gold_inner = gold_inner_span_tp + gold_inner_span_fn
    gold_inner_span_rec = gold_inner_span_tp / total_gold_inner if total_gold_inner > 0 else 0.0
    nested_struct_rec = inner_fully_rec / total_gold_inner if total_gold_inner > 0 else 0.0

    def _fmt_group(tbl: Dict[str, List[int]]) -> Dict[str, Dict[str, Any]]:
        out = {}
        for k in sorted(tbl.keys()):
            tp, fp, fn = tbl[k]
            p, r, f1 = _micro_prf(tp, fp, fn)
            out[k] = {
                "support": int(tp + fn),
                "tp": int(tp), "fp": int(fp), "fn": int(fn),
                "precision": round(p, 6), "recall": round(r, 6), "f1": round(f1, 6),
            }
        return out

    return {
        "metrics": {
            "nested_precision": round(np_, 6),
            "nested_recall": round(nr_, 6),
            "nested_micro_f1": round(nf1, 6),
            "inner_entity_precision": round(ip_, 6),
            "inner_entity_recall": round(ir_, 6),
            "inner_entity_f1": round(if1, 6),
            "outer_entity_precision": round(op_, 6),
            "outer_entity_recall": round(or_, 6),
            "outer_entity_f1": round(of1, 6),
            "gold_inner_span_recall": round(gold_inner_span_rec, 6),
            "nested_structure_recall": round(nested_struct_rec, 6),
            "boundary_precision": round(bp_, 6),
            "boundary_recall": round(br_, 6),
            "boundary_f1": round(bf1, 6),
        },
        "error_categories": {
            "exact_match": int(cat_counts["exact_match"]),
            "nested_structure_error": int(cat_counts["nested_structure_error"]),
            "missing_entity": int(cat_counts["missing_entity"]),
            "wrong_entity_type": int(cat_counts["wrong_entity_type"]),
            "incorrect_start_boundary": int(cat_counts["incorrect_start_boundary"]),
            "incorrect_end_boundary": int(cat_counts["incorrect_end_boundary"]),
            "incorrect_both_boundaries": int(cat_counts["incorrect_both_boundaries"]),
            "spurious_entity": int(spurious_count),
        },
        "inner_entity_decomposition": {
            "total_gold_inner": int(total_gold_inner),
            "inner_fully_recovered_with_outer": int(inner_fully_rec),
            "inner_recognized_but_outer_missed": int(inner_rec_outer_missed),
            "inner_genuinely_missed": int(inner_genuinely_missed),
        },
        "per_entity_type": _fmt_group(per_type),
        "per_entity_length": _fmt_group(per_len),
        "paired_counts": paired_counts,
        "per_sentence_gold_categories": per_sentence_gold_cats,
    }
