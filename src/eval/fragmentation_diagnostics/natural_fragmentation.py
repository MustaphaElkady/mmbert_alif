"""Phases C, D, F — Natural Fragmentation, Streaming Backbone Drift, and Neuronal Diagnostics.

- Phase C: Word-level subword fragmentation alignment (excluding padding & [CLS]/[SEP]),
  truncation detection, 6 fragmentation-delta buckets, 4 corruption×fragmentation regimes
  (A/B/C/D), and stratified controls (word length, orig frag, entity length, entity type,
  nesting depth, corrupted char count, sentence length, truncation).
- Phase D: Streaming word-level backbone representation drift (cosine similarity, L2 distance,
  norm ratio, first-subword drift, mean-pooled drift) without writing hidden states to disk.
- Phase F: Extended fast/slow neuronal diagnostics (firing rate, continuous activation, dead %,
  membrane mean/std, threshold mean/max, post-spike U_t, negative post-spike fraction,
  activity-weighted post-reset U_t, state transitions per word, cumulative passive retention).
"""

from __future__ import annotations

from collections import defaultdict
from functools import partial
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.wojood_loader import (
    WojoodDataset,
    WojoodExample,
    WojoodLabelSchema,
    decode_multilabel_bio_to_spans,
    wojood_collate_fn,
)
from src.eval.fragmentation_diagnostics.ner_error_analysis import analyze_ner_errors
from src.metrics.arabic_metrics import Span, filter_inner_nested_spans
from src.train_baseline import get_amp_autocast


def _char_edit_distance(a: str, b: str) -> int:
    """Fast Levenshtein distance for counting corrupted characters per Arabic word."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def frag_delta_bucket(delta: int) -> str:
    if delta < 0:
        return "decreased"
    if delta == 0:
        return "unchanged"
    if delta == 1:
        return "+1"
    if delta == 2:
        return "+2"
    if delta == 3:
        return "+3"
    return "+4+"


def corruption_frag_regime(word_corrupted: bool, delta_sw: int) -> str:
    if not word_corrupted and delta_sw == 0:
        return "A_unchanged_word_unchanged_frag"
    if word_corrupted and delta_sw == 0:
        return "B_corrupted_word_unchanged_frag"
    if word_corrupted and delta_sw > 0:
        return "C_corrupted_word_increased_frag"
    if word_corrupted and delta_sw < 0:
        return "D_corrupted_word_decreased_frag"
    return "E_unchanged_word_changed_frag"


def _subword_counts_and_truncation(
    tokens: Sequence[str],
    tokenizer: Any,
    max_length: int,
) -> Tuple[List[int], List[bool]]:
    """Return per-word subword counts and boolean truncation flag (word_id absent from truncated sequence)."""
    enc = tokenizer(
        list(tokens),
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
        return_attention_mask=False,
    )
    wids = enc.word_ids() if hasattr(enc, "word_ids") else [None] + list(range(len(tokens))) + [None]
    counts = [0] * len(tokens)
    for w in wids:
        if w is not None and 0 <= w < len(tokens):
            counts[w] += 1
    truncated = [c == 0 for c in counts]
    return counts, truncated


def _word_entity_membership(
    num_words: int,
    spans: Sequence[Span],
) -> List[Dict[str, Any]]:
    inner_set = set(filter_inner_nested_spans(list(spans)))
    info = [
        {"in_entity": False, "types": [], "status": "O", "nesting_depth": 0, "max_entity_len": 0, "spans": []}
        for _ in range(num_words)
    ]
    for sp in spans:
        s, e, et = int(sp[0]), int(sp[1]), str(sp[2])
        is_in = sp in inner_set
        for wi in range(max(0, s), min(num_words, e)):
            info[wi]["in_entity"] = True
            info[wi]["types"].append(et)
            info[wi]["nesting_depth"] += 1
            info[wi]["max_entity_len"] = max(info[wi]["max_entity_len"], e - s)
            info[wi]["spans"].append(sp)
            if info[wi]["status"] == "O":
                info[wi]["status"] = "inner" if is_in else "outer"
            elif (info[wi]["status"] == "outer" and is_in) or (info[wi]["status"] == "inner" and not is_in):
                info[wi]["status"] = "both_inner_and_outer"
    return info


@torch.no_grad()
def predict_and_collect_streaming_diagnostics(
    model: nn.Module,
    examples: Sequence[WojoodExample],
    tokenizer: Any,
    schema: WojoodLabelSchema,
    max_length: int,
    eval_batch_size: int,
    device: torch.device,
    use_fp16: bool,
    pred_threshold: float = 0.5,
    clean_examples_for_drift: Optional[Sequence[WojoodExample]] = None,
) -> Dict[str, Any]:
    """Single batched pass over `examples` returning:
    - word-level predicted spans
    - Phase F neuronal diagnostics (fast & slow branches, content-masked, incl. transitions/word & passive retention)
    - Optional Phase D streaming backbone representation drift vs `clean_examples_for_drift` (zero disk dump!)
    """
    model.eval()
    ds = WojoodDataset(examples, tokenizer, schema, max_length=max_length, label_all_tokens=False)
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    loader = DataLoader(
        ds, batch_size=eval_batch_size, shuffle=False, num_workers=0,
        collate_fn=partial(wojood_collate_fn, pad_token_id=pad_id),
    )

    clean_loader = None
    if clean_examples_for_drift is not None:
        c_ds = WojoodDataset(clean_examples_for_drift, tokenizer, schema, max_length=max_length, label_all_tokens=False)
        clean_loader = iter(
            DataLoader(
                c_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0,
                collate_fn=partial(wojood_collate_fn, pad_token_id=pad_id),
            )
        )

    is_alif_head = hasattr(model.head, "core") and hasattr(model.head.core, "fast_branch")
    all_pred_spans: List[List[Span]] = []
    word_drift_records: List[Dict[str, Any]] = []

    # Pre-fetch exact per-neuron channel betas (FP32) for exact cumulative passive retention: mean_i(beta_i^k_w)
    beta_vecs: Dict[str, Dict[str, np.ndarray]] = {}
    if is_alif_head:
        for br in ("fast", "slow"):
            branch = getattr(model.head.core, f"{br}_branch")
            bf, _, _, _ = branch.fwd_alif.get_effective_params()
            bb, _, _, _ = branch.bwd_alif.get_effective_params()
            beta_vecs[br] = {
                "fwd": bf.detach().float().cpu().numpy().reshape(-1),
                "bwd": bb.detach().float().cpu().numpy().reshape(-1),
            }

    acc: Dict[str, Dict[str, List[float]]] = {
        "fast": defaultdict(list),
        "slow": defaultdict(list),
    }
    post_counts = {"fast": 0, "slow": 0}
    transitions_per_word_all: List[int] = []
    retention_per_word: Dict[str, Dict[str, List[float]]] = {
        "fast": {"fwd": [], "bwd": [], "bidir": []},
        "slow": {"fwd": [], "bwd": [], "bidir": []},
    }
    total_content_tokens = 0

    for batch in loader:
        in_ids = batch["input_ids"].to(device, non_blocking=True)
        att_m = batch["attention_mask"].to(device, non_blocking=True)
        wids_t = torch.tensor(batch["word_ids"], dtype=torch.long, device=device)
        content_mask = (wids_t >= 0) & att_m.bool()
        total_content_tokens += int(content_mask.sum().item())

        with get_amp_autocast(device, use_fp16):
            bb_out = model.backbone(input_ids=in_ids, attention_mask=att_m)
            hidden = bb_out.last_hidden_state if hasattr(bb_out, "last_hidden_state") else bb_out[0]
            if is_alif_head:
                out = model.head(hidden, attention_mask=att_m, stats_mask=content_mask)
            else:
                out = model.head(hidden, attention_mask=att_m)

        probs = torch.sigmoid(out["logits"].float()).cpu()

        # Optional Phase D streaming backbone drift against paired clean batch
        c_hidden = None
        c_wids_batch = None
        if clean_loader is not None:
            c_batch = next(clean_loader)
            c_in = c_batch["input_ids"].to(device, non_blocking=True)
            c_att = c_batch["attention_mask"].to(device, non_blocking=True)
            with get_amp_autocast(device, use_fp16):
                c_bb = model.backbone(input_ids=c_in, attention_mask=c_att)
                c_hidden = (c_bb.last_hidden_state if hasattr(c_bb, "last_hidden_state") else c_bb[0]).float().cpu()
            c_wids_batch = c_batch["word_ids"]

        n_hidden_cpu = hidden.float().cpu() if c_hidden is not None else None

        for b in range(probs.size(0)):
            wids = batch["word_ids"][b]
            n_words = int(batch["num_words"][b])
            pred = decode_multilabel_bio_to_spans(probs[b], wids, n_words, schema.id2label, threshold=pred_threshold)
            all_pred_spans.append(pred)

            # Transitions per word & cumulative passive retention per word
            sw_per_word = [0] * n_words
            for w in wids:
                if 0 <= w < n_words:
                    sw_per_word[w] += 1
            for k_w in sw_per_word:
                if k_w > 0:
                    transitions_per_word_all.append(k_w)
                    if is_alif_head:
                        for br in ("fast", "slow"):
                            r_fwd = float(np.mean(beta_vecs[br]["fwd"] ** k_w))
                            r_bwd = float(np.mean(beta_vecs[br]["bwd"] ** k_w))
                            retention_per_word[br]["fwd"].append(r_fwd)
                            retention_per_word[br]["bwd"].append(r_bwd)
                            retention_per_word[br]["bidir"].append(0.5 * (r_fwd + r_bwd))

            # Streaming Phase D word-level drift
            if c_hidden is not None and n_hidden_cpu is not None and c_wids_batch is not None:
                c_wids = c_wids_batch[b]
                c_pos: Dict[int, List[int]] = defaultdict(list)
                n_pos: Dict[int, List[int]] = defaultdict(list)
                for idx_t, w in enumerate(c_wids):
                    if 0 <= w < n_words:
                        c_pos[w].append(idx_t)
                for idx_t, w in enumerate(wids):
                    if 0 <= w < n_words:
                        n_pos[w].append(idx_t)
                for wi in range(n_words):
                    if wi not in c_pos or wi not in n_pos:
                        continue
                    c_first = c_hidden[b, c_pos[wi][0]]
                    n_first = n_hidden_cpu[b, n_pos[wi][0]]
                    c_mean = c_hidden[b, c_pos[wi]].mean(dim=0)
                    n_mean = n_hidden_cpu[b, n_pos[wi]].mean(dim=0)

                    cos_first = float(F.cosine_similarity(c_first.unsqueeze(0), n_first.unsqueeze(0)).item())
                    cos_mean = float(F.cosine_similarity(c_mean.unsqueeze(0), n_mean.unsqueeze(0)).item())
                    l2_first = float(torch.linalg.norm(n_first - c_first).item())
                    l2_mean = float(torch.linalg.norm(n_mean - c_mean).item())
                    c_norm = float(torch.linalg.norm(c_mean).item())
                    n_norm = float(torch.linalg.norm(n_mean).item())
                    word_drift_records.append(
                        {
                            "sent_idx": len(all_pred_spans) - 1,
                            "word_pos": wi,
                            "clean_sw": len(c_pos[wi]),
                            "noisy_sw": len(n_pos[wi]),
                            "delta_sw": len(n_pos[wi]) - len(c_pos[wi]),
                            "cos_first": cos_first,
                            "cos_mean": cos_mean,
                            "l2_first": l2_first,
                            "l2_mean": l2_mean,
                            "norm_ratio": n_norm / max(1e-6, c_norm),
                            "norm_delta": n_norm - c_norm,
                        }
                    )

        if is_alif_head:
            for br in ("fast", "slow"):
                fr = out.get(f"{br}_firing_rate")
                dn = out.get(f"{br}_dead_neuron_pct")
                if fr is not None:
                    acc[br]["firing_rate"].append(float(fr.item() if torch.is_tensor(fr) else fr))
                if dn is not None:
                    acc[br]["dead_neuron_pct"].append(float(dn.item() if torch.is_tensor(dn) else dn))
                diag = out.get(f"{br}_diagnostics") or {}
                post_counts[br] += int(diag.get("post_spike_count", 0))
                for key in (
                    "membrane_mean", "membrane_std", "membrane_min", "membrane_max",
                    "threshold_mean", "threshold_std", "threshold_max",
                    "post_spike_u_mean", "post_spike_u_neg_frac", "activity_weighted_post_u_mean",
                ):
                    val = diag.get(key)
                    if val is not None:
                        acc[br][key].append(float(val))

    neuronal_diag: Optional[Dict[str, Any]] = None
    if is_alif_head:
        n_valid_words = len(transitions_per_word_all)
        neuronal_diag = {
            "total_content_tokens": int(total_content_tokens),
            "n_valid_words": int(n_valid_words),
            "mean_state_transitions_per_word": round(float(np.mean(transitions_per_word_all)), 4) if n_valid_words else 0.0,
            "passive_retention_formula": "mean_{w in valid_words}( mean_{i in neurons}( beta_i ** k_w ) )",
        }
        for br in ("fast", "slow"):
            d = acc[br]
            n_h_fwd = int(beta_vecs[br]["fwd"].size)
            n_h_bwd = int(beta_vecs[br]["bwd"].size)
            neuronal_diag[br] = {
                "firing_rate": round(float(np.mean(d["firing_rate"])), 6) if d["firing_rate"] else None,
                "mean_continuous_activation": round(float(np.mean(d["firing_rate"])), 6) if d["firing_rate"] else None,
                "dead_neuron_pct": round(float(np.mean(d["dead_neuron_pct"])), 4) if d["dead_neuron_pct"] else None,
                "membrane_mean": round(float(np.mean(d["membrane_mean"])), 6) if d["membrane_mean"] else None,
                "membrane_std": round(float(np.mean(d["membrane_std"])), 6) if d["membrane_std"] else None,
                "threshold_mean": round(float(np.mean(d["threshold_mean"])), 6) if d["threshold_mean"] else None,
                "threshold_max": round(float(np.max(d["threshold_max"])), 6) if d["threshold_max"] else None,
                "post_spike_count": int(post_counts[br]),
                "post_spike_u_mean": round(float(np.mean(d["post_spike_u_mean"])), 6) if d["post_spike_u_mean"] else None,
                "post_spike_u_neg_frac": round(float(np.mean(d["post_spike_u_neg_frac"])), 6) if d["post_spike_u_neg_frac"] else None,
                "activity_weighted_post_u_mean": round(float(np.mean(d["activity_weighted_post_u_mean"])), 6) if d["activity_weighted_post_u_mean"] else None,
                "mean_cumulative_passive_retention_per_word": round(float(np.mean(retention_per_word[br]["bidir"])), 6) if n_valid_words else None,
                "passive_retention_fwd_mean": round(float(np.mean(retention_per_word[br]["fwd"])), 6) if n_valid_words else None,
                "passive_retention_bwd_mean": round(float(np.mean(retention_per_word[br]["bwd"])), 6) if n_valid_words else None,
                "passive_retention_denominators": {
                    "n_valid_words": int(n_valid_words),
                    "n_neurons_fwd": n_h_fwd,
                    "n_neurons_bwd": n_h_bwd,
                    "n_neurons_total": n_h_fwd + n_h_bwd,
                },
            }

    return {
        "pred_spans": all_pred_spans,
        "neuronal_diagnostics": neuronal_diag,
        "word_drift_records": word_drift_records,
    }


def build_natural_fragmentation_analysis(
    clean_examples: Sequence[WojoodExample],
    noisy_examples: Sequence[WojoodExample],
    clean_pred_spans: Sequence[Sequence[Span]],
    noisy_pred_spans: Sequence[Sequence[Span]],
    tokenizer: Any,
    max_length: int = 512,
    word_drift_records: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Phase C & D aggregation: word-level fragmentation buckets, regimes A/B/C/D, controls, and drift."""
    gold_all = [ex.gold_spans for ex in clean_examples]
    noisy_err = analyze_ner_errors(gold_all, noisy_pred_spans, [ex.example_id for ex in clean_examples])
    clean_err = analyze_ner_errors(gold_all, clean_pred_spans, [ex.example_id for ex in clean_examples])

    # Index drift records by (sent_idx, word_pos) if provided
    drift_idx: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for rec in (word_drift_records or []):
        drift_idx[(int(rec["sent_idx"]), int(rec["word_pos"]))] = rec

    frag_bucket_stats: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"words": 0, "entity_words": 0, "clean_hit": 0, "noisy_hit": 0, "cos_mean": [], "l2_mean": [], "cos_first": [], "l2_first": [], "norm_ratio": []})
    regime_stats: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"words": 0, "entity_words": 0, "clean_hit": 0, "noisy_hit": 0, "cos_mean": [], "l2_mean": []})
    entity_frag_buckets: Dict[str, Dict[str, int]] = defaultdict(lambda: {"gold": 0, "clean_exact": 0, "noisy_exact": 0, "inner_gold": 0, "inner_noisy_exact": 0})
    control_by_char_edits: Dict[str, Dict[str, int]] = defaultdict(lambda: {"entity_words": 0, "noisy_hit": 0})
    control_by_word_len: Dict[str, Dict[str, int]] = defaultdict(lambda: {"entity_words": 0, "noisy_hit": 0})

    truncated_words_clean = 0
    truncated_words_noisy = 0
    truncated_entities_noisy = 0
    total_words = 0

    for si, (c_ex, n_ex) in enumerate(zip(clean_examples, noisy_examples)):
        c_sw, c_trunc = _subword_counts_and_truncation(c_ex.tokens, tokenizer, max_length)
        n_sw, n_trunc = _subword_counts_and_truncation(n_ex.tokens, tokenizer, max_length)
        w_info = _word_entity_membership(len(c_ex.tokens), c_ex.gold_spans)
        c_pred_set = {(int(s[0]), int(s[1]), str(s[2])) for s in clean_pred_spans[si]}
        n_pred_set = {(int(s[0]), int(s[1]), str(s[2])) for s in noisy_pred_spans[si]}
        inner_gold_set = set(filter_inner_nested_spans(list(c_ex.gold_spans)))

        # Entity-level fragmentation grouping (max word delta_sw within entity)
        for sp in c_ex.gold_spans:
            s, e, _ = int(sp[0]), int(sp[1]), str(sp[2])
            if any(n_trunc[wi] for wi in range(max(0, s), min(len(n_trunc), e))):
                truncated_entities_noisy += 1
                continue
            ent_delta = sum(n_sw[wi] - c_sw[wi] for wi in range(max(0, s), min(len(c_sw), e)))
            eb = frag_delta_bucket(ent_delta)
            entity_frag_buckets[eb]["gold"] += 1
            if sp in c_pred_set:
                entity_frag_buckets[eb]["clean_exact"] += 1
            if sp in n_pred_set:
                entity_frag_buckets[eb]["noisy_exact"] += 1
            if sp in inner_gold_set:
                entity_frag_buckets[eb]["inner_gold"] += 1
                if sp in n_pred_set:
                    entity_frag_buckets[eb]["inner_noisy_exact"] += 1

        # Word-level analysis
        for wi, (cw, nw) in enumerate(zip(c_ex.tokens, n_ex.tokens)):
            total_words += 1
            if c_trunc[wi]:
                truncated_words_clean += 1
            if n_trunc[wi]:
                truncated_words_noisy += 1
                continue
            delta_sw = n_sw[wi] - c_sw[wi]
            corrupted = cw != nw
            fb = frag_delta_bucket(delta_sw)
            rg = corruption_frag_regime(corrupted, delta_sw)
            in_ent = w_info[wi]["in_entity"]
            # Word-level entity recovery: all gold spans covering this word recovered
            c_hit = in_ent and all(sp in c_pred_set for sp in w_info[wi]["spans"])
            n_hit = in_ent and all(sp in n_pred_set for sp in w_info[wi]["spans"])

            for target in (frag_bucket_stats[fb], regime_stats[rg]):
                target["words"] += 1
                if in_ent:
                    target["entity_words"] += 1
                    target["clean_hit"] += int(c_hit)
                    target["noisy_hit"] += int(n_hit)

            dr = drift_idx.get((si, wi))
            if dr is not None:
                frag_bucket_stats[fb]["cos_mean"].append(dr["cos_mean"])
                frag_bucket_stats[fb]["l2_mean"].append(dr["l2_mean"])
                frag_bucket_stats[fb]["cos_first"].append(dr["cos_first"])
                frag_bucket_stats[fb]["l2_first"].append(dr["l2_first"])
                frag_bucket_stats[fb]["norm_ratio"].append(dr["norm_ratio"])
                regime_stats[rg]["cos_mean"].append(dr["cos_mean"])
                regime_stats[rg]["l2_mean"].append(dr["l2_mean"])

            if in_ent:
                ed = _char_edit_distance(cw, nw)
                ed_k = "0" if ed == 0 else ("1" if ed == 1 else ("2" if ed == 2 else "3+"))
                control_by_char_edits[ed_k]["entity_words"] += 1
                control_by_char_edits[ed_k]["noisy_hit"] += int(n_hit)
                wl_k = "1-3" if len(cw) <= 3 else ("4-6" if len(cw) <= 6 else "7+")
                control_by_word_len[wl_k]["entity_words"] += 1
                control_by_word_len[wl_k]["noisy_hit"] += int(n_hit)

    def _summarize_word_group(tbl: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        out = {}
        for k, v in sorted(tbl.items()):
            ew = max(1, v["entity_words"])
            entry: Dict[str, Any] = {
                "word_count": int(v["words"]),
                "entity_word_count": int(v["entity_words"]),
                "clean_entity_word_recall": round(v["clean_hit"] / ew, 6) if v["entity_words"] > 0 else None,
                "noisy_entity_word_recall": round(v["noisy_hit"] / ew, 6) if v["entity_words"] > 0 else None,
            }
            if v.get("cos_mean"):
                entry["mean_cosine_sim"] = round(float(np.mean(v["cos_mean"])), 6)
                entry["mean_l2_dist"] = round(float(np.mean(v["l2_mean"])), 6)
            if v.get("cos_first"):
                entry["first_subword_cosine_sim"] = round(float(np.mean(v["cos_first"])), 6)
                entry["first_subword_l2_dist"] = round(float(np.mean(v["l2_first"])), 6)
                entry["mean_norm_ratio"] = round(float(np.mean(v["norm_ratio"])), 6)
            out[k] = entry
        return out

    ent_bucket_out = {}
    for k, v in sorted(entity_frag_buckets.items()):
        g = max(1, v["gold"])
        ig = max(1, v["inner_gold"])
        ent_bucket_out[k] = {
            "gold_entities": int(v["gold"]),
            "clean_recall": round(v["clean_exact"] / g, 6) if v["gold"] > 0 else None,
            "noisy_recall": round(v["noisy_exact"] / g, 6) if v["gold"] > 0 else None,
            "gold_inner_entities": int(v["inner_gold"]),
            "noisy_inner_span_recall": round(v["inner_noisy_exact"] / ig, 6) if v["inner_gold"] > 0 else None,
        }

    return {
        "note": "Observational stratification only — correlations with fragmentation must not be interpreted as causation without Phase E controlled intervention.",
        "truncation_audit": {
            "total_words": int(total_words),
            "truncated_words_clean": int(truncated_words_clean),
            "truncated_words_noisy": int(truncated_words_noisy),
            "truncated_entities_noisy": int(truncated_entities_noisy),
        },
        "by_fragmentation_delta_word": _summarize_word_group(frag_bucket_stats),
        "by_fragmentation_delta_entity": ent_bucket_out,
        "by_corruption_fragmentation_regime": _summarize_word_group(regime_stats),
        "stratified_controls": {
            "by_corrupted_char_edits": {
                k: {
                    "entity_words": int(v["entity_words"]),
                    "noisy_recall": round(v["noisy_hit"] / max(1, v["entity_words"]), 6),
                }
                for k, v in sorted(control_by_char_edits.items())
            },
            "by_orig_word_length": {
                k: {
                    "entity_words": int(v["entity_words"]),
                    "noisy_recall": round(v["noisy_hit"] / max(1, v["entity_words"]), 6),
                }
                for k, v in sorted(control_by_word_len.items())
            },
        },
        "clean_ner_summary": clean_err["metrics"],
        "noisy_ner_summary": noisy_err["metrics"],
    }
