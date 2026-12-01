"""Run 4-fold document-grouped CV for the TF-IDF + LogisticRegression tagging baseline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from legalassist.config import DATA_GOLD, PROJECT_ROOT
from legalassist.evaluation.data import (
    TAGS,
    get_git_commit,
    grouped_folds,
    is_corpus_complete,
    load_gold_clauses,
    utc_timestamp,
    write_results_json,
)
from legalassist.evaluation.metrics import tagging_metrics
from legalassist.tagging.classical import build_model, fit, predict

DEFAULT_RESULTS_PATH = PROJECT_ROOT / "results" / "tagging_tfidf_lr.json"


def _encode_doc_clauses(
    gold_docs: dict[str, dict[str, Any]],
    doc_ids: list[str],
) -> tuple[list[str], np.ndarray]:
    """Flatten clauses and multi-hot binary labels for a list of document IDs."""
    texts: list[str] = []
    rows: list[list[int]] = []
    for doc_id in doc_ids:
        for clause in gold_docs[doc_id]["clauses"]:
            texts.append(clause["text"])
            tag_set = set(clause["tags"])
            rows.append([1 if tag in tag_set else 0 for tag in TAGS])
    if not rows:
        return [], np.zeros((0, len(TAGS)), dtype=int)
    return texts, np.asarray(rows, dtype=int)


def run_tagging_baseline(
    gold_dir: Path = DATA_GOLD,
    output_path: Path = DEFAULT_RESULTS_PATH,
    use_stemming: bool = False,
) -> dict[str, Any]:
    """Run 4-fold document-grouped CV and write JSON results."""
    gold_docs = load_gold_clauses(gold_dir)
    doc_ids = sorted(gold_docs.keys())
    n_docs = len(doc_ids)

    all_texts, all_y = _encode_doc_clauses(gold_docs, doc_ids)
    n_clauses = len(all_texts)
    pos_counts = {tag: int(all_y[:, idx].sum()) if n_clauses else 0 for idx, tag in enumerate(TAGS)}

    partial_reasons: list[str] = []
    if n_docs < 4:
        partial_reasons.append(f"fewer than 4 annotated docs ({n_docs} found)")
    rare_tags = [tag for tag, cnt in pos_counts.items() if cnt < 5]
    if rare_tags:
        detail = ", ".join(f"{tag}={pos_counts[tag]}" for tag in rare_tags)
        partial_reasons.append(f"tags with fewer than 5 positive examples: {detail}")

    partial = len(partial_reasons) > 0
    if partial:
        print(f"WARNING (partial tagging evaluation): {'; '.join(partial_reasons)}", file=sys.stderr)

    folds = grouped_folds(doc_ids, n_folds=4)
    per_fold: list[dict[str, Any]] = []

    for fold_idx, (train_docs, val_docs) in enumerate(folds):
        train_texts, y_train = _encode_doc_clauses(gold_docs, train_docs)
        val_texts, y_val = _encode_doc_clauses(gold_docs, val_docs)
        if not train_texts or not val_texts:
            continue

        model = build_model(use_stemming=use_stemming)
        fit(model, train_texts, y_train)
        y_pred = predict(model, val_texts, threshold=0.5)
        fold_metrics = tagging_metrics(y_val, y_pred, TAGS)
        per_fold.append(
            {
                "fold": fold_idx,
                "train_docs": train_docs,
                "val_docs": val_docs,
                "n_train_clauses": len(train_texts),
                "n_val_clauses": len(val_texts),
                **fold_metrics,
            }
        )

    if per_fold:
        mean_per_tag: dict[str, dict[str, float | int]] = {}
        for tag in TAGS:
            mean_per_tag[tag] = {
                "precision": round(
                    float(np.mean([f["per_tag"][tag]["precision"] for f in per_fold])), 4
                ),
                "recall": round(
                    float(np.mean([f["per_tag"][tag]["recall"] for f in per_fold])), 4
                ),
                "f1": round(float(np.mean([f["per_tag"][tag]["f1"] for f in per_fold])), 4),
                "total_support": pos_counts[tag],
            }
        mean_metrics: dict[str, Any] = {
            "per_tag": mean_per_tag,
            "macro_f1": round(float(np.mean([f["macro_f1"] for f in per_fold])), 4),
            "micro_f1": round(float(np.mean([f["micro_f1"] for f in per_fold])), 4),
        }
    else:
        mean_metrics = {
            "per_tag": {
                tag: {"precision": 0.0, "recall": 0.0, "f1": 0.0, "total_support": pos_counts[tag]}
                for tag in TAGS
            },
            "macro_f1": 0.0,
            "micro_f1": 0.0,
        }

    results: dict[str, Any] = {
        "model": "tfidf_logreg",
        "timestamp": utc_timestamp(),
        "git_commit": get_git_commit(),
        "n_docs": n_docs,
        "n_clauses": n_clauses,
        "per_tag_positives": pos_counts,
        "is_complete_corpus": is_corpus_complete(doc_ids),
        "partial": partial,
        "partial_reason": "; ".join(partial_reasons) if partial_reasons else None,
        "per_fold": per_fold,
        "mean_metrics": mean_metrics,
    }
    write_results_json(output_path, results)
    return results


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Run TF-IDF + LR clause tagging baseline.")
    parser.add_argument("--gold-dir", type=Path, default=DATA_GOLD)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--stem", action="store_true", help="Enable Porter stemming.")
    args = parser.parse_args(argv)

    res = run_tagging_baseline(
        gold_dir=args.gold_dir,
        output_path=args.output,
        use_stemming=args.stem,
    )
    print(f"Docs: {res['n_docs']} | Clauses: {res['n_clauses']} | Complete: {res['is_complete_corpus']}")
    print("Mean per-tag metrics:")
    for tag, stats in res["mean_metrics"]["per_tag"].items():
        print(
            f"  {tag:<10} P={stats['precision']:.4f} R={stats['recall']:.4f} "
            f"F1={stats['f1']:.4f} (positives={stats['total_support']})"
        )
    print(
        f"Macro-F1: {res['mean_metrics']['macro_f1']:.4f} | "
        f"Micro-F1: {res['mean_metrics']['micro_f1']:.4f}"
    )
    print(f"Saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
