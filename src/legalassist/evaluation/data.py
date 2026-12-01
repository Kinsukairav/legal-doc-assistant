"""Shared gold-data loading, document-grouped CV folds, and reporting helpers."""

from __future__ import annotations

import json
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from legalassist.config import DATA_GOLD, DATA_RAW, PROJECT_ROOT
from legalassist.ingestion.clean import clean_pages
from legalassist.ingestion.extract import SUPPORTED_EXTENSIONS, extract_pages

TAGS: tuple[str, ...] = ("obligation", "right", "deadline", "penalty")

TARGET_DOC_IDS: tuple[str, ...] = (
    "rent_01",
    "rent_02",
    "rent_03",
    "rent_04",
    "tos_01",
    "tos_02",
    "tos_03",
    "tos_04",
    "gov_01",
    "gov_02",
    "gov_03",
    "gov_04",
)

_PREFIX_TO_DOC_TYPE: dict[str, str] = {
    "rent_": "rental_agreement",
    "tos_": "terms_of_service",
    "gov_": "government_notice",
}


def doc_type_from_id(doc_id: str) -> str:
    """Infer document type from a canonical ``doc_id`` prefix."""
    lowered = doc_id.lower()
    for prefix, doc_type in _PREFIX_TO_DOC_TYPE.items():
        if lowered.startswith(prefix):
            return doc_type
    return "unknown"


def _is_clause_annotated(clause: dict[str, Any], file_annotated: bool) -> bool:
    """Return True if a clause has been explicitly annotated or carries tags."""
    if file_annotated or clause.get("annotated") is True:
        return True
    tags = clause.get("tags", [])
    return isinstance(tags, list) and len(tags) > 0


def load_gold_clauses(gold_dir: Path = DATA_GOLD) -> dict[str, dict[str, Any]]:
    """Load annotated clauses from ``*.clauses.json`` files in ``gold_dir``.

    Treats an empty ``tags`` list as *not annotated* unless the clause has
    ``"annotated": true`` or the file has top-level ``"annotated": true``.
    Documents with zero annotated clauses are omitted.

    Returns:
        Mapping ``doc_id -> {"doc_type": str, "clauses": [{"id", "text", "tags"}]}``.
    """
    result: dict[str, dict[str, Any]] = {}
    if not gold_dir.is_dir():
        return result

    for path in sorted(gold_dir.glob("*.clauses.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        doc_id = str(payload.get("doc_id") or path.name.removesuffix(".clauses.json"))
        doc_type = str(payload.get("doc_type") or doc_type_from_id(doc_id))
        if doc_type == "unknown":
            inferred = doc_type_from_id(doc_id)
            if inferred != "unknown":
                doc_type = inferred
        file_annotated = payload.get("annotated") is True

        annotated_clauses: list[dict[str, Any]] = []
        for raw_clause in payload.get("clauses", []):
            if not isinstance(raw_clause, dict):
                continue
            if not _is_clause_annotated(raw_clause, file_annotated):
                continue
            tags = [str(t) for t in raw_clause.get("tags", []) if str(t) in TAGS]
            annotated_clauses.append(
                {
                    "id": str(raw_clause.get("id", "")),
                    "text": str(raw_clause.get("text", "")),
                    "tags": tags,
                }
            )

        if annotated_clauses:
            result[doc_id] = {"doc_type": doc_type, "clauses": annotated_clauses}

    return result


def load_all_clauses(gold_dir: Path = DATA_GOLD) -> dict[str, dict[str, Any]]:
    """Load all segmented clauses (annotated or not) from ``*.clauses.json``."""
    result: dict[str, dict[str, Any]] = {}
    if not gold_dir.is_dir():
        return result

    for path in sorted(gold_dir.glob("*.clauses.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        doc_id = str(payload.get("doc_id") or path.name.removesuffix(".clauses.json"))
        doc_type = str(payload.get("doc_type") or doc_type_from_id(doc_id))
        clauses = [
            {
                "id": str(c.get("id", "")),
                "number": c.get("number"),
                "text": str(c.get("text", "")),
                "tags": [str(t) for t in c.get("tags", [])],
            }
            for c in payload.get("clauses", [])
            if isinstance(c, dict)
        ]
        if clauses:
            result[doc_id] = {"doc_type": doc_type, "clauses": clauses}
    return result


def load_gold_qa(gold_dir: Path = DATA_GOLD) -> dict[str, list[dict[str, Any]]]:
    """Load non-empty gold QA pairs from ``*.qa.json`` files in ``gold_dir``."""
    result: dict[str, list[dict[str, Any]]] = {}
    if not gold_dir.is_dir():
        return result

    for path in sorted(gold_dir.glob("*.qa.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        doc_id = path.name.removesuffix(".qa.json")
        questions = [
            {
                "q": str(item.get("q", "")).strip(),
                "answerable": bool(item.get("answerable", True)),
                "evidence_clause_ids": [str(cid) for cid in item.get("evidence_clause_ids", [])],
                "gold_answer": str(item.get("gold_answer", "")).strip(),
            }
            for item in payload.get("questions", [])
            if isinstance(item, dict) and str(item.get("q", "")).strip()
        ]
        if questions:
            result[doc_id] = questions

    return result


def load_reference_summary(gold_dir: Path = DATA_GOLD) -> dict[str, str]:
    """Load non-empty plain-language summaries from ``*.summary.txt``."""
    result: dict[str, str] = {}
    if not gold_dir.is_dir():
        return result

    for path in sorted(gold_dir.glob("*.summary.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            doc_id = path.name.removesuffix(".summary.txt")
            result[doc_id] = text

    return result


def load_cleaned_document_text(
    doc_id: str,
    raw_dir: Path = DATA_RAW,
    gold_dir: Path = DATA_GOLD,
) -> str:
    """Load cleaned text for ``doc_id`` from ``raw_dir`` or fallback to gold clauses."""
    if raw_dir.is_dir():
        for ext in sorted(SUPPORTED_EXTENSIONS):
            candidate = raw_dir / f"{doc_id}{ext}"
            if candidate.is_file():
                pages = extract_pages(candidate.read_bytes(), candidate.name)
                return clean_pages(pages)

    clauses_path = gold_dir / f"{doc_id}.clauses.json"
    if clauses_path.is_file():
        payload = json.loads(clauses_path.read_text(encoding="utf-8"))
        texts = [
            str(c.get("text", "")).strip()
            for c in payload.get("clauses", [])
            if isinstance(c, dict) and str(c.get("text", "")).strip()
        ]
        return "\n\n".join(texts)

    return ""


def grouped_folds(
    doc_ids: Sequence[str],
    n_folds: int = 4,
) -> list[tuple[list[str], list[str]]]:
    """Build deterministic document-grouped cross-validation folds.

    Fold ``i`` holds out the ``i``-th sorted document of each document type so
    every fold receives one document per type when 4 documents per type exist.
    Handles smaller corpora gracefully (returns ``[]`` when fewer than 2 docs).

    Args:
        doc_ids: Sequence of document IDs.
        n_folds: Target number of CV folds (default 4).

    Returns:
        List of ``(train_doc_ids, val_doc_ids)`` tuples.
    """
    unique_ids = sorted(set(doc_ids))
    if len(unique_ids) < 2 or n_folds < 2:
        return []

    effective_folds = min(n_folds, len(unique_ids))

    by_type: dict[str, list[str]] = defaultdict(list)
    for doc_id in unique_ids:
        by_type[doc_type_from_id(doc_id)].append(doc_id)

    sorted_types = sorted(by_type.keys())
    fold_buckets: list[list[str]] = [[] for _ in range(effective_folds)]

    for dtype in sorted_types:
        for idx, doc_id in enumerate(by_type[dtype]):
            fold_buckets[idx % effective_folds].append(doc_id)

    # If sparse type counts left any fold empty, rebalance round-robin by interleaved type order.
    if any(len(bucket) == 0 for bucket in fold_buckets):
        fold_buckets = [[] for _ in range(effective_folds)]
        interleaved: list[str] = []
        max_len = max(len(by_type[t]) for t in sorted_types)
        for idx in range(max_len):
            for dtype in sorted_types:
                if idx < len(by_type[dtype]):
                    interleaved.append(by_type[dtype][idx])
        for pos, doc_id in enumerate(interleaved):
            fold_buckets[pos % effective_folds].append(doc_id)

    folds: list[tuple[list[str], list[str]]] = []
    for val_docs in fold_buckets:
        val_set = set(val_docs)
        train_docs = [d for d in unique_ids if d not in val_set]
        if train_docs and val_docs:
            folds.append((train_docs, sorted(val_docs)))
    return folds


def is_corpus_complete(doc_ids: Sequence[str]) -> bool:
    """Return True only when all 12 canonical documents are present."""
    present = set(doc_ids)
    return all(target_id in present for target_id in TARGET_DOC_IDS)


def utc_timestamp() -> str:
    """Return current UTC ISO-8601 timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def get_git_commit(repo_root: Path = PROJECT_ROOT) -> str:
    """Return the current git HEAD commit hash, or ``'unknown'`` if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def write_results_json(path: Path, payload: dict[str, Any]) -> None:
    """Ensure parent directory exists and write pretty JSON results."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
