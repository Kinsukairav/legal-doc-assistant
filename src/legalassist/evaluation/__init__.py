"""Evaluation utilities – data loaders, grouped CV folds, and metrics."""

from legalassist.evaluation.data import (
    TAGS,
    TARGET_DOC_IDS,
    doc_type_from_id,
    get_git_commit,
    grouped_folds,
    is_corpus_complete,
    load_all_clauses,
    load_cleaned_document_text,
    load_gold_clauses,
    load_gold_qa,
    load_reference_summary,
    utc_timestamp,
    write_results_json,
)
from legalassist.evaluation.metrics import (
    readability,
    retrieval_metrics,
    rouge_l,
    tagging_metrics,
)

__all__ = [
    "TAGS",
    "TARGET_DOC_IDS",
    "doc_type_from_id",
    "get_git_commit",
    "grouped_folds",
    "is_corpus_complete",
    "load_all_clauses",
    "load_cleaned_document_text",
    "load_gold_clauses",
    "load_gold_qa",
    "load_reference_summary",
    "readability",
    "retrieval_metrics",
    "rouge_l",
    "tagging_metrics",
    "utc_timestamp",
    "write_results_json",
]
