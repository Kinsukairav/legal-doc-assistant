"""Evaluation metrics for clause tagging, retrieval, and summarization."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import textstat
from rouge_score import rouge_scorer


def tagging_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Sequence[str],
) -> dict[str, Any]:
    """Compute per-tag precision/recall/F1/support plus macro-F1 and micro-F1.

    Args:
        y_true: Binary ground-truth array of shape ``(n_samples, n_labels)``.
        y_pred: Binary prediction array of shape ``(n_samples, n_labels)``.
        labels: Ordered tag names corresponding to columns.

    Returns:
        Dict with ``"per_tag"``, ``"macro_f1"``, and ``"micro_f1"``.
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)

    if yt.ndim == 1:
        yt = yt.reshape(0, len(labels))
    if yp.ndim == 1:
        yp = yp.reshape(0, len(labels))

    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    if yt.shape[1] != len(labels):
        raise ValueError(f"Expected {len(labels)} label columns, got {yt.shape[1]}")

    per_tag: dict[str, dict[str, float | int]] = {}
    f1_scores: list[float] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for idx, label in enumerate(labels):
        col_t = yt[:, idx]
        col_p = yp[:, idx]
        tp = int(np.sum((col_t == 1) & (col_p == 1)))
        fp = int(np.sum((col_t == 0) & (col_p == 1)))
        fn = int(np.sum((col_t == 1) & (col_p == 0)))
        support = int(np.sum(col_t == 1))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

        per_tag[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        f1_scores.append(f1)
        total_tp += tp
        total_fp += fp
        total_fn += fn

    macro_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0
    micro_denom = 2 * total_tp + total_fp + total_fn
    micro_f1 = (2.0 * total_tp) / micro_denom if micro_denom > 0 else 0.0

    return {
        "per_tag": per_tag,
        "macro_f1": round(macro_f1, 4),
        "micro_f1": round(micro_f1, 4),
    }


def retrieval_metrics(
    ranked_ids_per_query: Sequence[Sequence[str]],
    gold_ids_per_query: Sequence[Sequence[str] | set[str]],
    ks: Sequence[int] = (1, 3, 5),
) -> dict[str, float]:
    """Compute Hit@k and Mean Reciprocal Rank (MRR) over ranked clause IDs."""
    if len(ranked_ids_per_query) != len(gold_ids_per_query):
        raise ValueError("ranked_ids_per_query and gold_ids_per_query must have equal length.")

    n_queries = len(ranked_ids_per_query)
    if n_queries == 0:
        out = {f"hit@{k}": 0.0 for k in ks}
        out["mrr"] = 0.0
        return out

    hits: dict[int, float] = {k: 0.0 for k in ks}
    rr_sum = 0.0

    for ranked, gold in zip(ranked_ids_per_query, gold_ids_per_query):
        gold_set = set(gold)
        if not gold_set:
            continue

        for k in ks:
            if any(cid in gold_set for cid in ranked[:k]):
                hits[k] += 1.0

        for rank_idx, cid in enumerate(ranked, start=1):
            if cid in gold_set:
                rr_sum += 1.0 / rank_idx
                break

    metrics: dict[str, float] = {f"hit@{k}": round(hits[k] / n_queries, 4) for k in ks}
    metrics["mrr"] = round(rr_sum / n_queries, 4)
    return metrics


def rouge_l(pred: str, ref: str) -> float:
    """Compute ROUGE-L F-measure between predicted and reference summary."""
    if not pred.strip() or not ref.strip():
        return 0.0
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    score = scorer.score(ref, pred)["rougeL"].fmeasure
    return round(float(score), 4)


def readability(text: str) -> dict[str, float]:
    """Compute Flesch Reading Ease and Flesch-Kincaid Grade Level via textstat."""
    if not text or not text.strip():
        return {"flesch_reading_ease": 0.0, "fk_grade": 0.0}
    return {
        "flesch_reading_ease": round(float(textstat.flesch_reading_ease(text)), 4),
        "fk_grade": round(float(textstat.flesch_kincaid_grade(text)), 4),
    }
