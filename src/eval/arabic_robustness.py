"""Stage 4 Calibration (ECE / Reliability Diagrams) & Arabic Orthographic Robustness Suite.

Zero external paid APIs: implements a reproducible controlled Arabic orthographic
noise benchmark across p in {0.0, 0.05, 0.10, 0.20}:
- Alef/Hamza swaps:          أ / إ / آ <-> ا
- Teh Marbuta / Heh swaps:   ة <-> ه
- Alef Maksura / Yeh swaps:  ى <-> ي
- Random Arabic diacritic injection / stripping (Tashkeel)
- Clitic spacing noise (و / ف / ال boundary perturbation on raw text)
"""

from __future__ import annotations

import copy
from dataclasses import replace
import json
import random
import re
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.qa_loader import ArabicQADataset, QAExample, qa_collate_fn
from src.data.wojood_loader import WojoodDataset, WojoodExample, WojoodLabelSchema, wojood_collate_fn
from src.train_baseline import evaluate_extractive_qa, evaluate_wojood_ner

ARABIC_DIACRITICS = ["\u064e", "\u064f", "\u0650", "\u0651", "\u0652", "\u064b", "\u064c", "\u064d"]
DIACRITIC_RE = re.compile(r"[\u064B-\u065F\u0670]")
ALEF_VARIANTS = ["أ", "إ", "آ"]


def compute_calibration_curve(
    confidences: Sequence[float],
    accuracies: Sequence[float],
    n_bins: int = 15,
) -> Dict[str, Any]:
    """Compute Expected Calibration Error (ECE), MCE, and reliability diagram bin statistics."""
    conf = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)
    acc = np.clip(np.asarray(accuracies, dtype=np.float64), 0.0, 1.0)
    if conf.size == 0 or conf.shape != acc.shape:
        return {"ece": 0.0, "mce": 0.0, "n_samples": 0, "bins": []}

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = float(conf.size)
    ece = 0.0
    mce = 0.0
    bins_out: List[Dict[str, float]] = []

    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(conf[mask].mean())
            avg_acc = float(acc[mask].mean())
            gap = abs(avg_acc - avg_conf)
            ece += (count / n) * gap
            mce = max(mce, gap)
        else:
            avg_conf = 0.5 * (lo + hi)
            avg_acc = 0.0
            gap = 0.0
        bins_out.append(
            {
                "bin_low": lo,
                "bin_high": hi,
                "count": count,
                "avg_confidence": round(avg_conf, 6),
                "avg_accuracy": round(avg_acc, 6),
                "gap": round(gap, 6),
            }
        )

    return {
        "ece": round(float(ece), 6),
        "mce": round(float(mce), 6),
        "n_samples": int(n),
        "n_bins": int(n_bins),
        "bins": bins_out,
    }


def compute_calibration_from_jsonl(jsonl_path: Path, n_bins: int = 15) -> Dict[str, Any]:
    """Load `confidence` & `correct` from a Stage 4 `.jsonl` predictions file and compute ECE."""
    confs: List[float] = []
    accs: List[float] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "confidence" in row and "correct" in row:
                confs.append(float(row["confidence"]))
                accs.append(float(row["correct"]))
    return compute_calibration_curve(confs, accs, n_bins=n_bins)


def _perturb_arabic_word(word: str, p: float, rng: random.Random) -> str:
    """Apply character-level Arabic orthographic swaps & diacritic noise inside a single word."""
    if p <= 0.0 or not word:
        return word

    out_chars: List[str] = []
    for ch in word:
        # Strip existing diacritics with prob p
        if DIACRITIC_RE.match(ch):
            if rng.random() < p:
                continue
            out_chars.append(ch)
            continue

        new_ch = ch
        if rng.random() < p:
            if ch in ALEF_VARIANTS:
                new_ch = "ا"
            elif ch == "ا":
                new_ch = rng.choice(ALEF_VARIANTS)
            elif ch == "ة":
                new_ch = "ه"
            elif ch == "ه":
                new_ch = "ة"
            elif ch == "ى":
                new_ch = "ي"
            elif ch == "ي":
                new_ch = "ى"
        out_chars.append(new_ch)

        # Inject a random Arabic diacritic after Arabic letters with prob 0.5 * p
        if "\u0621" <= new_ch <= "\u064A" and rng.random() < (0.5 * p):
            out_chars.append(rng.choice(ARABIC_DIACRITICS))

    return "".join(out_chars)


def perturb_arabic_text(
    text: str,
    noise_prob: float,
    seed: int = 42,
    apply_clitic_spacing: bool = True,
) -> str:
    """Apply controlled Arabic orthographic + clitic spacing noise to raw Arabic text."""
    if noise_prob <= 0.0 or not text:
        return text

    rng = random.Random(seed)
    words = text.split(" ")
    perturbed_words: List[str] = []

    for w in words:
        pw = _perturb_arabic_word(w, noise_prob, rng)
        if apply_clitic_spacing and len(pw) >= 4 and rng.random() < (0.35 * noise_prob):
            if pw.startswith("و") or pw.startswith("ف"):
                pw = pw[0] + " " + pw[1:]
            elif pw.startswith("ال"):
                pw = "ال " + pw[2:]
        perturbed_words.append(pw)

    return " ".join(perturbed_words)


def perturb_wojood_examples(
    examples: Sequence[WojoodExample],
    noise_prob: float,
    seed: int = 42,
) -> List[WojoodExample]:
    """Perturb WojoodNER tokens in-place (preserving 1-to-1 token alignment for gold BIO tags)."""
    if noise_prob <= 0.0:
        return list(examples)
    rng = random.Random(seed)
    perturbed: List[WojoodExample] = []
    for ex in examples:
        new_tokens = [_perturb_arabic_word(tok, noise_prob, rng) for tok in ex.tokens]
        perturbed.append(replace(ex, tokens=new_tokens))
    return perturbed


def _perturb_arabic_text_with_char_map(
    text: str,
    noise_prob: float,
    rng: random.Random,
    apply_clitic_spacing: bool = False,
) -> tuple[str, List[int], List[int]]:
    """Perturb Arabic text while building exact char-offset maps `[orig_idx] -> new_start/new_end`.

    Guarantees that QA answer spans `(answer_start, answer_text)` remain exactly aligned
    even when diacritics are inserted/stripped or clitic spaces are added.
    """
    n = len(text)
    if noise_prob <= 0.0 or n == 0:
        return text, list(range(n + 1)), list(range(n + 1))

    out_chars: List[str] = []
    # orig_start_map[i] = start index in perturbed text for original char i
    # orig_end_map[i]   = exclusive end index in perturbed text after original char i-1
    orig_start_map: List[int] = [0] * (n + 1)
    orig_end_map: List[int] = [0] * (n + 1)

    p = float(noise_prob)
    pos = 0
    while pos < n:
        ch = text[pos]
        if ch == " ":
            orig_start_map[pos] = len(out_chars)
            out_chars.append(" ")
            orig_end_map[pos + 1] = len(out_chars)
            pos += 1
            continue

        # Find contiguous word span [word_start, word_end)
        word_start = pos
        while pos < n and text[pos] != " ":
            pos += 1
        word_end = pos

        word_out_start = len(out_chars)
        for i in range(word_start, word_end):
            c = text[i]
            orig_start_map[i] = len(out_chars)
            if DIACRITIC_RE.match(c):
                if rng.random() < p:
                    orig_end_map[i + 1] = len(out_chars)
                    continue
                out_chars.append(c)
                orig_end_map[i + 1] = len(out_chars)
                continue

            new_ch = c
            if rng.random() < p:
                if c in ALEF_VARIANTS:
                    new_ch = "ا"
                elif c == "ا":
                    new_ch = rng.choice(ALEF_VARIANTS)
                elif c == "ة":
                    new_ch = "ه"
                elif c == "ه":
                    new_ch = "ة"
                elif c == "ى":
                    new_ch = "ي"
                elif c == "ي":
                    new_ch = "ى"
            out_chars.append(new_ch)

            if "\u0621" <= new_ch <= "\u064A" and rng.random() < (0.5 * p):
                out_chars.append(rng.choice(ARABIC_DIACRITICS))

            orig_end_map[i + 1] = len(out_chars)

        # Optional clitic split (shifts char indices after split point by +1)
        word_out_len = len(out_chars) - word_out_start
        if apply_clitic_spacing and word_out_len >= 4 and rng.random() < (0.35 * p):
            w_str = "".join(out_chars[word_out_start:])
            split_k = 0
            if w_str.startswith("و") or w_str.startswith("ف"):
                split_k = 1
            elif w_str.startswith("ال"):
                split_k = 2
            if split_k > 0:
                ins_at = word_out_start + split_k
                out_chars.insert(ins_at, " ")
                for i in range(word_start, word_end):
                    if orig_start_map[i] >= ins_at:
                        orig_start_map[i] += 1
                    if orig_end_map[i + 1] > ins_at:
                        orig_end_map[i + 1] += 1

    orig_start_map[n] = len(out_chars)
    orig_end_map[0] = 0
    return "".join(out_chars), orig_start_map, orig_end_map


def perturb_qa_examples(
    examples: Sequence[QAExample],
    noise_prob: float,
    seed: int = 42,
) -> List[QAExample]:
    """Perturb Arabic QA questions and contexts while accurately remapping gold answer offsets."""
    if noise_prob <= 0.0:
        return list(examples)
    perturbed: List[QAExample] = []
    for idx, ex in enumerate(examples):
        p_q = perturb_arabic_text(ex.question, noise_prob=noise_prob, seed=seed + idx * 2, apply_clitic_spacing=True)
        rng_c = random.Random(seed + idx * 2 + 1)
        p_c, start_map, end_map = _perturb_arabic_text_with_char_map(
            ex.context, noise_prob=noise_prob, rng=rng_c, apply_clitic_spacing=False
        )
        new_starts: List[int] = []
        new_texts: List[str] = []
        n_ctx = len(ex.context)
        for orig_s, orig_t in zip(ex.answer_starts, ex.answer_texts):
            if orig_s < 0 or orig_s >= n_ctx or not orig_t:
                new_starts.append(orig_s)
                new_texts.append(orig_t)
                continue
            orig_e = min(n_ctx, orig_s + len(orig_t))
            ns = start_map[orig_s]
            ne = end_map[orig_e]
            if ne <= ns:
                ne = min(len(p_c), ns + max(1, len(orig_t)))
            remapped_txt = p_c[ns:ne]
            new_starts.append(ns)
            new_texts.append(remapped_txt if remapped_txt else orig_t)
        perturbed.append(
            replace(
                ex,
                question=p_q,
                context=p_c,
                answer_starts=new_starts,
                answer_texts=new_texts,
            )
        )
    return perturbed


@torch.no_grad()
def evaluate_ner_robustness_curve(
    model: torch.nn.Module,
    val_examples: Sequence[WojoodExample],
    tokenizer: Any,
    label_schema: WojoodLabelSchema,
    device: torch.device,
    use_fp16: bool = False,
    noise_levels: Sequence[float] = (0.0, 0.05, 0.10, 0.20),
    max_length: int = 512,
    batch_size: int = 8,
    mode: str = "nested",
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate a NER model across Arabic orthographic noise levels p in {0.0, 0.05, 0.10, 0.20}."""
    results: List[Dict[str, Any]] = []
    collate_fn = partial(wojood_collate_fn, pad_token_id=tokenizer.pad_token_id or 0)
    clean_f1 = None

    for p in noise_levels:
        p_ex = perturb_wojood_examples(val_examples, noise_prob=float(p), seed=seed)
        ds = WojoodDataset(p_ex, tokenizer, label_schema, max_length=max_length)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        metrics = evaluate_wojood_ner(model, loader, label_schema, device, use_fp16)
        f1 = float(metrics.get("nested_micro_f1", metrics.get("flat_micro_f1", 0.0)))
        if clean_f1 is None:
            clean_f1 = f1
        results.append(
            {
                "noise_prob": float(p),
                "f1": f1,
                "inner_f1": float(metrics.get("inner_nested_micro_f1", 0.0)),
                "delta_vs_clean": round(f1 - clean_f1, 6),
                "ece": float(metrics.get("ece", 0.0)),
                "pber": float(metrics.get("partial_boundary_error_rate", metrics.get("pber", 0.0))),
            }
        )
    return {"task": "wojood_ner", "curve": results}


@torch.no_grad()
def evaluate_qa_robustness_curve(
    model: torch.nn.Module,
    val_examples: Sequence[QAExample],
    tokenizer: Any,
    device: torch.device,
    use_fp16: bool = False,
    noise_levels: Sequence[float] = (0.0, 0.05, 0.10, 0.20),
    max_length: int = 2048,
    doc_stride: int = 512,
    batch_size: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate a QA model across Arabic orthographic noise levels p in {0.0, 0.05, 0.10, 0.20}."""
    results: List[Dict[str, Any]] = []
    collate_fn = partial(qa_collate_fn, pad_token_id=tokenizer.pad_token_id or 0)
    clean_f1 = None

    for p in noise_levels:
        p_ex = perturb_qa_examples(val_examples, noise_prob=float(p), seed=seed)
        ds = ArabicQADataset(p_ex, tokenizer, max_length=max_length, doc_stride=min(doc_stride, max_length // 2), is_training=False)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        metrics = evaluate_extractive_qa(model, loader, p_ex, device, use_fp16, tune_no_ans_threshold=False)
        f1 = float(metrics.get("f1", 0.0))
        if clean_f1 is None:
            clean_f1 = f1
        results.append(
            {
                "noise_prob": float(p),
                "f1": f1,
                "em": float(metrics.get("exact_match", metrics.get("em", 0.0))),
                "has_ans_f1": float(metrics.get("has_ans_f1", 0.0)),
                "no_ans_f1": float(metrics.get("no_ans_f1", 0.0)),
                "delta_vs_clean": round(f1 - clean_f1, 6),
                "ece": float(metrics.get("ece", 0.0)),
            }
        )
    return {"task": "qa", "curve": results}
