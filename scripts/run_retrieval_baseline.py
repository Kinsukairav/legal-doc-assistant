"""Evaluate TF-IDF and BM25 clause retrieval baselines on gold QA data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from legalassist.config import DATA_GOLD, PROJECT_ROOT
from legalassist.evaluation.data import (
    get_git_commit,
    is_corpus_complete,
    load_all_clauses,
    load_gold_qa,
    utc_timestamp,
    write_results_json,
)
from legalassist.evaluation.metrics import retrieval_metrics
from legalassist.qa.baselines import BM25Retriever, TfidfRetriever

DEFAULT_RESULTS_PATH = PROJECT_ROOT / "results" / "retrieval_baselines.json"


def run_retrieval_baseline(
    gold_dir: Path = DATA_GOLD,
    output_path: Path = DEFAULT_RESULTS_PATH,
) -> dict[str, Any]:
    """Evaluate TfidfRetriever and BM25Retriever across gold answerable QA."""
    qa_by_doc = load_gold_qa(gold_dir)
    clauses_by_doc = load_all_clauses(gold_dir)

    evaluated_docs: list[str] = []
    per_doc: dict[str, Any] = {}

    all_tfidf_ranked: list[list[str]] = []
    all_bm25_ranked: list[list[str]] = []
    all_gold_ids: list[list[str]] = []

    for doc_id in sorted(qa_by_doc.keys()):
        if doc_id not in clauses_by_doc:
            continue
        clauses = clauses_by_doc[doc_id]["clauses"]
        answerable = [
            item
            for item in qa_by_doc[doc_id]
            if item["answerable"] and item["evidence_clause_ids"]
        ]
        if not clauses or not answerable:
            continue

        tfidf = TfidfRetriever(clauses)
        bm25 = BM25Retriever(clauses)
        max_k = len(clauses)

        doc_tfidf_ranked: list[list[str]] = []
        doc_bm25_ranked: list[list[str]] = []
        doc_gold: list[list[str]] = []

        for item in answerable:
            query = item["q"]
            tfidf_ids = [cid for cid, _ in tfidf.retrieve(query, k=max_k)]
            bm25_ids = [cid for cid, _ in bm25.retrieve(query, k=max_k)]
            doc_tfidf_ranked.append(tfidf_ids)
            doc_bm25_ranked.append(bm25_ids)
            doc_gold.append(item["evidence_clause_ids"])

        evaluated_docs.append(doc_id)
        per_doc[doc_id] = {
            "n_questions": len(answerable),
            "tfidf": retrieval_metrics(doc_tfidf_ranked, doc_gold, ks=(1, 3, 5)),
            "bm25": retrieval_metrics(doc_bm25_ranked, doc_gold, ks=(1, 3, 5)),
        }
        all_tfidf_ranked.extend(doc_tfidf_ranked)
        all_bm25_ranked.extend(doc_bm25_ranked)
        all_gold_ids.extend(doc_gold)

    n_docs = len(evaluated_docs)
    n_questions = len(all_gold_ids)

    partial_reasons: list[str] = []
    if n_docs < 4:
        partial_reasons.append(f"fewer than 4 documents with gold QA ({n_docs} found)")
    if n_questions == 0:
        partial_reasons.append("no answerable gold questions found")

    partial = len(partial_reasons) > 0
    if partial:
        print(f"WARNING (partial retrieval evaluation): {'; '.join(partial_reasons)}", file=sys.stderr)

    overall = {
        "tfidf": retrieval_metrics(all_tfidf_ranked, all_gold_ids, ks=(1, 3, 5)),
        "bm25": retrieval_metrics(all_bm25_ranked, all_gold_ids, ks=(1, 3, 5)),
    }

    results: dict[str, Any] = {
        "timestamp": utc_timestamp(),
        "git_commit": get_git_commit(),
        "n_docs": n_docs,
        "n_questions": n_questions,
        "is_complete_corpus": is_corpus_complete(evaluated_docs),
        "partial": partial,
        "partial_reason": "; ".join(partial_reasons) if partial_reasons else None,
        "per_doc": per_doc,
        "overall": overall,
    }
    write_results_json(output_path, results)
    return results


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Run TF-IDF and BM25 retrieval baselines.")
    parser.add_argument("--gold-dir", type=Path, default=DATA_GOLD)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_PATH)
    args = parser.parse_args(argv)

    res = run_retrieval_baseline(gold_dir=args.gold_dir, output_path=args.output)
    print(
        f"Docs: {res['n_docs']} | Answerable Questions: {res['n_questions']} "
        f"| Complete: {res['is_complete_corpus']}"
    )
    for name in ("tfidf", "bm25"):
        m = res["overall"][name]
        print(
            f"  {name.upper():<6} Hit@1={m['hit@1']:.4f} Hit@3={m['hit@3']:.4f} "
            f"Hit@5={m['hit@5']:.4f} MRR={m['mrr']:.4f}"
        )
    print(f"Saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
