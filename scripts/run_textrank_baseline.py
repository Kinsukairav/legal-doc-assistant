"""Run the TextRank extractive summarization baseline on gold reference summaries."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from legalassist.config import DATA_GOLD, DATA_RAW, PROJECT_ROOT
from legalassist.evaluation.data import (
    get_git_commit,
    is_corpus_complete,
    load_cleaned_document_text,
    load_reference_summary,
    utc_timestamp,
    write_results_json,
)
from legalassist.evaluation.metrics import readability, rouge_l
from legalassist.summarization.textrank import textrank_summarize

DEFAULT_RESULTS_PATH = PROJECT_ROOT / "results" / "summarization_textrank.json"


def run_textrank_baseline(
    gold_dir: Path = DATA_GOLD,
    raw_dir: Path = DATA_RAW,
    output_path: Path = DEFAULT_RESULTS_PATH,
    word_budget: int = 200,
) -> dict[str, Any]:
    """Summarize each doc with a non-empty reference summary and report ROUGE-L & readability."""
    refs = load_reference_summary(gold_dir)
    evaluated_docs: list[str] = []
    per_doc: dict[str, Any] = {}

    for doc_id in sorted(refs.keys()):
        source_text = load_cleaned_document_text(doc_id, raw_dir=raw_dir, gold_dir=gold_dir)
        if not source_text.strip():
            continue

        pred_summary = textrank_summarize(source_text, word_budget=word_budget)
        src_read = readability(source_text)
        sum_read = readability(pred_summary)
        rl = rouge_l(pred_summary, refs[doc_id])

        evaluated_docs.append(doc_id)
        per_doc[doc_id] = {
            "source_words": len(source_text.split()),
            "summary_words": len(pred_summary.split()),
            "rouge_l": rl,
            "source_readability": src_read,
            "summary_readability": sum_read,
        }

    n_docs = len(evaluated_docs)
    partial_reasons: list[str] = []
    if n_docs < 4:
        partial_reasons.append(f"fewer than 4 documents with reference summaries ({n_docs} found)")

    partial = len(partial_reasons) > 0
    if partial:
        print(f"WARNING (partial summarization evaluation): {'; '.join(partial_reasons)}", file=sys.stderr)

    if evaluated_docs:
        mean_metrics = {
            "rouge_l": round(float(np.mean([per_doc[d]["rouge_l"] for d in evaluated_docs])), 4),
            "source_fk_grade": round(
                float(np.mean([per_doc[d]["source_readability"]["fk_grade"] for d in evaluated_docs])),
                4,
            ),
            "summary_fk_grade": round(
                float(np.mean([per_doc[d]["summary_readability"]["fk_grade"] for d in evaluated_docs])),
                4,
            ),
            "source_flesch_reading_ease": round(
                float(
                    np.mean(
                        [per_doc[d]["source_readability"]["flesch_reading_ease"] for d in evaluated_docs]
                    )
                ),
                4,
            ),
            "summary_flesch_reading_ease": round(
                float(
                    np.mean(
                        [per_doc[d]["summary_readability"]["flesch_reading_ease"] for d in evaluated_docs]
                    )
                ),
                4,
            ),
        }
    else:
        mean_metrics = {
            "rouge_l": 0.0,
            "source_fk_grade": 0.0,
            "summary_fk_grade": 0.0,
            "source_flesch_reading_ease": 0.0,
            "summary_flesch_reading_ease": 0.0,
        }

    results: dict[str, Any] = {
        "model": "textrank",
        "word_budget": word_budget,
        "timestamp": utc_timestamp(),
        "git_commit": get_git_commit(),
        "n_docs": n_docs,
        "is_complete_corpus": is_corpus_complete(evaluated_docs),
        "partial": partial,
        "partial_reason": "; ".join(partial_reasons) if partial_reasons else None,
        "per_doc": per_doc,
        "mean_metrics": mean_metrics,
    }
    write_results_json(output_path, results)
    return results


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Run TextRank extractive summarization baseline.")
    parser.add_argument("--gold-dir", type=Path, default=DATA_GOLD)
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--word-budget", type=int, default=200)
    args = parser.parse_args(argv)

    res = run_textrank_baseline(
        gold_dir=args.gold_dir,
        raw_dir=args.raw_dir,
        output_path=args.output,
        word_budget=args.word_budget,
    )
    m = res["mean_metrics"]
    print(f"Docs: {res['n_docs']} | Complete: {res['is_complete_corpus']}")
    print(
        f"Mean ROUGE-L: {m['rouge_l']:.4f} | "
        f"FK Grade (src -> sum): {m['source_fk_grade']:.2f} -> {m['summary_fk_grade']:.2f}"
    )
    print(f"Saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
