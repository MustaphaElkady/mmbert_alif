"""Arabic NLP Evaluation Metrics for Stage 1 (and Stages 2-4).

Implements:
1. Arabic text normalization (diacritics, tatweel, Alef/Ya/Teh-Marbuta, punctuation).
2. NER Metrics:
   - Flat Micro-F1 (outermost non-embedded spans)
   - Nested Micro-F1 (all spans including nested)
   - Inner Nested Micro-F1 (strictly embedded spans)
   - Partial Boundary Error Rate (PBER) to diagnose subword fragmentation & boundary shifts
3. Extractive QA Metrics:
   - Arabic-normalized Overall EM & F1
   - HasAns EM & F1
   - NoAns EM, Precision, Recall, & F1 (abstention quality)
4. Expected Calibration Error (ECE) for confidence calibration analysis.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np

Span = Tuple[int, int, str]  # (start_inclusive, end_exclusive, entity_type)

# Arabic diacritics (tashkeel) and tatweel
_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_ALEF_RE = re.compile(r"[أإآٱ]")
_PUNCT_CHARS = set(string.punctuation + "،؛؟«»ـ…“”‘’–—")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_arabic_text(text: str, strip_definite_article: bool = False) -> str:
    """Normalize Arabic text for fair Extractive QA EM/F1 evaluation."""
    if not text:
        return ""
    # 1. Remove diacritics (tashkeel) & tatweel
    out = _ARABIC_DIACRITICS_RE.sub("", text)
    # 2. Orthographic normalization
    out = _ALEF_RE.sub("ا", out)
    out = out.replace("ى", "ي").replace("ة", "ه")
    out = out.replace("ؤ", "و").replace("ئ", "ي")
    # 3. Remove Arabic and Latin punctuation
    out = "".join(ch if ch not in _PUNCT_CHARS else " " for ch in out)
    # 4. Lowercase Latin chars & collapse whitespace
    out = _WHITESPACE_RE.sub(" ", out.lower()).strip()

    if strip_definite_article and out:
        tokens = [tok[2:] if (tok.startswith("ال") and len(tok) > 3) else tok for tok in out.split()]
        out = " ".join(tokens)

    return out


def _is_strictly_enclosed(inner: Span, outer: Span) -> bool:
    """Return True if `inner` is enclosed within `outer` and is not identical to `outer`."""
    is_s, is_e, _ = inner
    os_s, os_e, _ = outer
    if (is_s, is_e) == (os_s, os_e):
        return False
    return os_s <= is_s and is_e <= os_e


def filter_outermost_flat_spans(spans: Sequence[Span]) -> List[Span]:
    """Keep only outermost (flat) spans, excluding spans nested inside a wider span."""
    unique_spans = list(set(spans))
    flat: List[Span] = []
    for sp in unique_spans:
        enclosed = any(_is_strictly_enclosed(sp, other) for other in unique_spans)
        if not enclosed:
            flat.append(sp)
    return sorted(flat)


def filter_inner_nested_spans(spans: Sequence[Span]) -> List[Span]:
    """Keep only strictly nested (inner) spans enclosed inside a wider entity span."""
    unique_spans = list(set(spans))
    inner: List[Span] = []
    for sp in unique_spans:
        enclosed = any(_is_strictly_enclosed(sp, other) for other in unique_spans)
        if enclosed:
            inner.append(sp)
    return sorted(inner)


def _micro_prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def compute_ner_metrics(
    gold_spans_list: Sequence[Sequence[Span]],
    pred_spans_list: Sequence[Sequence[Span]],
) -> Dict[str, float]:
    """Compute Flat Micro-F1, Nested Micro-F1, Inner Nested F1, and Partial Boundary Error Rate.

    Partial Boundary Error Rate (PBER):
      Among all type-correct localized entity predictions (exact matches + same-type
      overlapping boundary errors), the fraction whose start and/or end boundaries do not
      exactly match the gold span. Directly diagnoses Arabic subword fragmentation.
    """
    if len(gold_spans_list) != len(pred_spans_list):
        raise ValueError(
            f"Length mismatch: {len(gold_spans_list)} gold vs {len(pred_spans_list)} pred."
        )

    nested_tp = nested_fp = nested_fn = 0
    flat_tp = flat_fp = flat_fn = 0
    inner_tp = inner_fp = inner_fn = 0

    exact_matches = 0
    partial_boundary_errors = 0
    start_only_errors = 0
    end_only_errors = 0
    both_boundary_errors = 0
    total_pred_spans = 0
    total_gold_spans = 0

    for gold_raw, pred_raw in zip(gold_spans_list, pred_spans_list):
        # Coerce inner spans to hashable (int, int, str) tuples (PyTorch 2.5 pin_memory can convert tuples to lists)
        gold_set: Set[Span] = {(int(s[0]), int(s[1]), str(s[2])) for s in gold_raw}
        pred_set: Set[Span] = {(int(s[0]), int(s[1]), str(s[2])) for s in pred_raw}

        total_gold_spans += len(gold_set)
        total_pred_spans += len(pred_set)

        # 1. Nested Micro-F1 (all spans)
        exact_set = gold_set & pred_set
        nested_tp += len(exact_set)
        nested_fp += len(pred_set - gold_set)
        nested_fn += len(gold_set - pred_set)
        exact_matches += len(exact_set)

        # 2. Flat Micro-F1 (outermost spans)
        flat_gold = set(filter_outermost_flat_spans(list(gold_set)))
        flat_pred = set(filter_outermost_flat_spans(list(pred_set)))
        flat_tp += len(flat_gold & flat_pred)
        flat_fp += len(flat_pred - flat_gold)
        flat_fn += len(flat_gold - flat_pred)

        # 3. Inner Nested Micro-F1 (embedded spans)
        inner_gold = set(filter_inner_nested_spans(list(gold_set)))
        inner_pred = set(filter_inner_nested_spans(list(pred_set)))
        inner_tp += len(inner_gold & inner_pred)
        inner_fp += len(inner_pred - inner_gold)
        inner_fn += len(inner_gold - inner_pred)

        # 4. Partial Boundary Error Rate (same entity type, overlapping, non-exact boundaries)
        for ps, pe, pl in (pred_set - gold_set):
            overlapping_same_type = [
                (gs, ge, gl)
                for (gs, ge, gl) in gold_set
                if gl == pl and min(pe, ge) > max(ps, gs)
            ]
            if overlapping_same_type:
                partial_boundary_errors += 1
                # Compare against best-overlapping gold span for start/end breakdown
                best_g = max(
                    overlapping_same_type,
                    key=lambda g: min(pe, g[1]) - max(ps, g[0]),
                )
                start_mismatch = ps != best_g[0]
                end_mismatch = pe != best_g[1]
                if start_mismatch and end_mismatch:
                    both_boundary_errors += 1
                elif start_mismatch:
                    start_only_errors += 1
                elif end_mismatch:
                    end_only_errors += 1

    nested_p, nested_r, nested_f1 = _micro_prf(nested_tp, nested_fp, nested_fn)
    flat_p, flat_r, flat_f1 = _micro_prf(flat_tp, flat_fp, flat_fn)
    inner_p, inner_r, inner_f1 = _micro_prf(inner_tp, inner_fp, inner_fn)

    localized_denom = exact_matches + partial_boundary_errors
    pber = partial_boundary_errors / localized_denom if localized_denom > 0 else 0.0
    pber_over_pred = partial_boundary_errors / total_pred_spans if total_pred_spans > 0 else 0.0

    return {
        "flat_precision": round(flat_p, 6),
        "flat_recall": round(flat_r, 6),
        "flat_micro_f1": round(flat_f1, 6),
        "nested_precision": round(nested_p, 6),
        "nested_recall": round(nested_r, 6),
        "nested_micro_f1": round(nested_f1, 6),
        "inner_nested_precision": round(inner_p, 6),
        "inner_nested_recall": round(inner_r, 6),
        "inner_nested_micro_f1": round(inner_f1, 6),
        "partial_boundary_error_rate": round(pber, 6),
        "partial_boundary_error_rate_over_pred": round(pber_over_pred, 6),
        "exact_matches": float(exact_matches),
        "partial_boundary_errors": float(partial_boundary_errors),
        "start_only_boundary_errors": float(start_only_errors),
        "end_only_boundary_errors": float(end_only_errors),
        "both_boundary_errors": float(both_boundary_errors),
        "total_gold_spans": float(total_gold_spans),
        "total_pred_spans": float(total_pred_spans),
    }


def compute_qa_em_f1_single(prediction: str, ground_truth: str) -> Tuple[float, float]:
    """Compute Arabic-normalized Exact Match (EM) and token-level F1 for a single pair."""
    norm_pred = normalize_arabic_text(prediction)
    norm_gold = normalize_arabic_text(ground_truth)

    # Both empty -> exact match on NoAns
    if norm_pred == "" and norm_gold == "":
        return 1.0, 1.0
    if norm_pred == "" or norm_gold == "":
        return 0.0, 0.0

    em = 1.0 if norm_pred == norm_gold else 0.0

    pred_tokens = norm_pred.split()
    gold_tokens = norm_gold.split()
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return em, 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    f1 = 2.0 * precision * recall / (precision + recall)
    return em, f1


def compute_qa_metrics(
    predictions: Sequence[Dict[str, Any]],
    references: Sequence[Dict[str, Any]],
) -> Dict[str, float]:
    """Compute Arabic-normalized QA EM/F1, HasAns EM/F1, and NoAns EM/F1.

    Args:
        predictions: List of dicts with keys `id` and `prediction_text` (empty string for NoAns).
        references: List of dicts with keys `id`, `answers` (list of gold strings),
            and `is_impossible` (bool).
    """
    pred_map = {str(p["id"]): str(p.get("prediction_text", "")) for p in predictions}

    total_em = 0.0
    total_f1 = 0.0
    total_count = 0

    has_ans_em = 0.0
    has_ans_f1 = 0.0
    has_ans_count = 0

    no_ans_tp = 0  # gold NoAns & pred ""
    no_ans_fp = 0  # gold HasAns & pred ""
    no_ans_fn = 0  # gold NoAns & pred non-empty
    no_ans_count = 0

    for ref in references:
        ex_id = str(ref["id"])
        pred_text = pred_map.get(ex_id, "")
        norm_pred = normalize_arabic_text(pred_text)
        gold_answers: List[str] = list(ref.get("answers", []) or [])
        is_impossible = bool(ref.get("is_impossible", len(gold_answers) == 0))

        total_count += 1
        if is_impossible:
            no_ans_count += 1
            if norm_pred == "":
                em, f1 = 1.0, 1.0
                no_ans_tp += 1
            else:
                em, f1 = 0.0, 0.0
                no_ans_fn += 1
        else:
            has_ans_count += 1
            if norm_pred == "":
                no_ans_fp += 1
            scores = [compute_qa_em_f1_single(pred_text, ga) for ga in gold_answers]
            em = max(s[0] for s in scores) if scores else 0.0
            f1 = max(s[1] for s in scores) if scores else 0.0
            has_ans_em += em
            has_ans_f1 += f1

        total_em += em
        total_f1 += f1

    overall_em = total_em / total_count if total_count > 0 else 0.0
    overall_f1 = total_f1 / total_count if total_count > 0 else 0.0
    has_em = has_ans_em / has_ans_count if has_ans_count > 0 else 0.0
    has_f1 = has_ans_f1 / has_ans_count if has_ans_count > 0 else 0.0
    no_p, no_r, no_f1 = _micro_prf(no_ans_tp, no_ans_fp, no_ans_fn)
    no_em = no_ans_tp / no_ans_count if no_ans_count > 0 else 0.0

    return {
        "exact_match": round(overall_em, 6),
        "f1": round(overall_f1, 6),
        "has_ans_em": round(has_em, 6),
        "has_ans_f1": round(has_f1, 6),
        "no_ans_em": round(no_em, 6),
        "no_ans_precision": round(no_p, 6),
        "no_ans_recall": round(no_r, 6),
        "no_ans_f1": round(no_f1, 6),
        "total_count": float(total_count),
        "has_ans_count": float(has_ans_count),
        "no_ans_count": float(no_ans_count),
    }


def compute_ece(
    confidences: Sequence[float],
    accuracies: Sequence[float],
    n_bins: int = 15,
) -> Dict[str, Any]:
    """Compute Expected Calibration Error (ECE) over `n_bins` equally spaced confidence bins."""
    conf = np.asarray(confidences, dtype=np.float64)
    acc = np.asarray(accuracies, dtype=np.float64)

    if conf.size == 0 or acc.size == 0:
        return {"ece": 0.0, "avg_confidence": 0.0, "avg_accuracy": 0.0, "n_samples": 0}
    if conf.shape != acc.shape:
        raise ValueError(f"Shape mismatch: confidences {conf.shape} vs accuracies {acc.shape}.")

    conf = np.clip(conf, 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(conf.size)

    for b in range(n_bins):
        low, high = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            in_bin = (conf >= low) & (conf <= high)
        else:
            in_bin = (conf > low) & (conf <= high)
        count = int(np.sum(in_bin))
        if count > 0:
            avg_conf_bin = float(np.mean(conf[in_bin]))
            avg_acc_bin = float(np.mean(acc[in_bin]))
            ece += (count / n) * abs(avg_acc_bin - avg_conf_bin)

    return {
        "ece": round(float(ece), 6),
        "avg_confidence": round(float(np.mean(conf)), 6),
        "avg_accuracy": round(float(np.mean(acc)), 6),
        "n_samples": int(n),
    }


def compute_flat_ner_metrics(
    gold_spans_list: Sequence[Sequence[Span]],
    pred_spans_list: Sequence[Sequence[Span]],
    entity_types: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Strict entity-level Flat NER evaluation (Micro-F1, Macro-F1, Per-Type F1, Boundary-Only F1, Exact Span Acc)."""
    if len(gold_spans_list) != len(pred_spans_list):
        raise ValueError(f"Length mismatch: {len(gold_spans_list)} gold vs {len(pred_spans_list)} pred.")

    tp = fp = fn = 0
    bnd_tp = bnd_fp = bnd_fn = 0
    exact_sent_matches = 0
    per_type_tp: Counter = Counter()
    per_type_fp: Counter = Counter()
    per_type_fn: Counter = Counter()
    observed_types: Set[str] = set(entity_types or ())

    for gold_raw, pred_raw in zip(gold_spans_list, pred_spans_list):
        g_set: Set[Span] = {(int(s[0]), int(s[1]), str(s[2])) for s in gold_raw}
        p_set: Set[Span] = {(int(s[0]), int(s[1]), str(s[2])) for s in pred_raw}
        if g_set == p_set:
            exact_sent_matches += 1

        tp += len(p_set & g_set)
        fp += len(p_set - g_set)
        fn += len(g_set - p_set)

        g_bnd = {(s, e) for s, e, _ in g_set}
        p_bnd = {(s, e) for s, e, _ in p_set}
        bnd_tp += len(p_bnd & g_bnd)
        bnd_fp += len(p_bnd - g_bnd)
        bnd_fn += len(g_bnd - p_bnd)

        for _, _, t in g_set | p_set:
            observed_types.add(t)
        for s in p_set & g_set:
            per_type_tp[s[2]] += 1
        for s in p_set - g_set:
            per_type_fp[s[2]] += 1
        for s in g_set - p_set:
            per_type_fn[s[2]] += 1

    micro_p, micro_r, micro_f1 = _micro_prf(tp, fp, fn)
    bnd_p, bnd_r, bnd_f1 = _micro_prf(bnd_tp, bnd_fp, bnd_fn)

    per_type: Dict[str, Dict[str, Any]] = {}
    type_f1s: List[float] = []
    for t in sorted(observed_types):
        ttp, tfp, tfn = int(per_type_tp[t]), int(per_type_fp[t]), int(per_type_fn[t])
        tp_, tr_, tf1 = _micro_prf(ttp, tfp, tfn)
        per_type[t] = {
            "precision": round(tp_, 6),
            "recall": round(tr_, 6),
            "f1": round(tf1, 6),
            "tp": ttp,
            "fp": tfp,
            "fn": tfn,
            "support": ttp + tfn,
        }
        if (ttp + tfn) > 0:
            type_f1s.append(tf1)

    macro_f1 = float(np.mean(type_f1s)) if type_f1s else 0.0
    exact_span_acc = exact_sent_matches / max(1, len(gold_spans_list))
    return {
        "micro_precision": round(micro_p, 6),
        "micro_recall": round(micro_r, 6),
        "micro_f1": round(micro_f1, 6),
        "macro_f1": round(macro_f1, 6),
        "boundary_precision": round(bnd_p, 6),
        "boundary_recall": round(bnd_r, 6),
        "boundary_only_f1": round(bnd_f1, 6),
        "exact_span_sentence_accuracy": round(exact_span_acc, 6),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "total_gold_spans": int(tp + fn),
        "total_pred_spans": int(tp + fp),
        "per_entity_type": per_type,
    }
