"""Tests for evaluation data loaders, grouped_folds, and metrics (SYNTHETIC test data only)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from legalassist.evaluation.data import (
    TAGS,
    TARGET_DOC_IDS,
    doc_type_from_id,
    grouped_folds,
    load_gold_clauses,
    load_gold_qa,
    load_reference_summary,
)
from legalassist.evaluation.metrics import (
    readability,
    retrieval_metrics,
    rouge_l,
    tagging_metrics,
)


def test_doc_type_from_id() -> None:
    """Canonical doc_id prefixes map to the expected doc types."""
    assert doc_type_from_id("rent_01") == "rental_agreement"
    assert doc_type_from_id("tos_04") == "terms_of_service"
    assert doc_type_from_id("gov_02") == "government_notice"
    assert doc_type_from_id("other_99") == "unknown"


def test_grouped_folds_full_12_docs() -> None:
    """Fold i holds out the i-th doc of each type when 4 docs per type exist."""
    folds = grouped_folds(list(TARGET_DOC_IDS), n_folds=4)
    assert len(folds) == 4

    seen_val: list[str] = []
    for i, (train_ids, val_ids) in enumerate(folds):
        expected_val = [f"gov_0{i + 1}", f"rent_0{i + 1}", f"tos_0{i + 1}"]
        assert val_ids == expected_val
        assert len(train_ids) == 9
        assert set(train_ids).isdisjoint(set(val_ids))
        assert set(train_ids) | set(val_ids) == set(TARGET_DOC_IDS)
        seen_val.extend(val_ids)

    assert sorted(seen_val) == sorted(TARGET_DOC_IDS)


def test_grouped_folds_fewer_docs_graceful() -> None:
    """grouped_folds handles partial corpora (<4 per type, <4 total, <2 total) gracefully."""
    assert grouped_folds([], n_folds=4) == []
    assert grouped_folds(["rent_01"], n_folds=4) == []

    # 3 docs (1 per type) -> 3 non-empty folds
    folds_3 = grouped_folds(["rent_01", "tos_01", "gov_01"], n_folds=4)
    assert len(folds_3) == 3
    for tr, va in folds_3:
        assert len(tr) == 2 and len(va) == 1
        assert set(tr).isdisjoint(set(va))

    # 5 docs uneven -> 4 non-empty disjoint folds covering all 5
    docs_5 = ["rent_01", "rent_02", "tos_01", "tos_02", "gov_01"]
    folds_5 = grouped_folds(docs_5, n_folds=4)
    assert len(folds_5) == 4
    all_val = [d for _, va in folds_5 for d in va]
    assert sorted(all_val) == sorted(docs_5)


def test_load_gold_clauses_annotated_handling(tmp_path: Path) -> None:
    """SYNTHETIC: distinguishes annotated empty-tag clauses from unannotated clauses."""
    # File 1: per-clause annotated boolean allows empty tags as negative example;
    # unannotated clause c3 is excluded.
    (tmp_path / "rent_01.clauses.json").write_text(
        json.dumps(
            {
                "doc_id": "rent_01",
                "doc_type": "rental_agreement",
                "clauses": [
                    {"id": "c1", "text": "Pay rent.", "tags": ["obligation"], "annotated": True},
                    {"id": "c2", "text": "Definitions.", "tags": [], "annotated": True},
                    {"id": "c3", "text": "Not reviewed yet.", "tags": [], "annotated": False},
                ],
            }
        ),
        encoding="utf-8",
    )
    # File 2: top-level "annotated": true includes all clauses even without per-clause flag.
    (tmp_path / "tos_01.clauses.json").write_text(
        json.dumps(
            {
                "doc_id": "tos_01",
                "doc_type": "terms_of_service",
                "annotated": True,
                "clauses": [
                    {"id": "c1", "text": "User owns content.", "tags": ["right"]},
                    {"id": "c2", "text": "General header.", "tags": []},
                ],
            }
        ),
        encoding="utf-8",
    )
    # File 3: unannotated file omitted completely.
    (tmp_path / "gov_01.clauses.json").write_text(
        json.dumps(
            {
                "doc_id": "gov_01",
                "doc_type": "government_notice",
                "clauses": [
                    {"id": "c1", "text": "Unannotated clause.", "tags": [], "annotated": False}
                ],
            }
        ),
        encoding="utf-8",
    )

    loaded = load_gold_clauses(tmp_path)
    assert set(loaded.keys()) == {"rent_01", "tos_01"}
    assert [c["id"] for c in loaded["rent_01"]["clauses"]] == ["c1", "c2"]
    assert loaded["rent_01"]["clauses"][1]["tags"] == []
    assert [c["id"] for c in loaded["tos_01"]["clauses"]] == ["c1", "c2"]


def test_load_gold_qa_and_reference_summary(tmp_path: Path) -> None:
    """SYNTHETIC: loads non-empty QA and reference summaries while skipping blank templates."""
    (tmp_path / "rent_01.qa.json").write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "q": "When is rent due?",
                        "answerable": True,
                        "evidence_clause_ids": ["c1"],
                        "gold_answer": "By the 5th.",
                    },
                    {"q": "", "answerable": True, "evidence_clause_ids": [], "gold_answer": ""},
                ]
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "tos_01.qa.json").write_text(
        json.dumps(
            {
                "questions": [
                    {"q": "", "answerable": True, "evidence_clause_ids": [], "gold_answer": ""}
                ]
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "rent_01.summary.txt").write_text("SYNTHETIC summary text.", encoding="utf-8")
    (tmp_path / "tos_01.summary.txt").write_text("   \n ", encoding="utf-8")

    qa = load_gold_qa(tmp_path)
    assert list(qa.keys()) == ["rent_01"]
    assert len(qa["rent_01"]) == 1

    summaries = load_reference_summary(tmp_path)
    assert summaries == {"rent_01": "SYNTHETIC summary text."}


def test_tagging_metrics_hand_computed() -> None:
    """Verify multi-label precision, recall, F1, macro-F1, and micro-F1 against hand math."""
    # Labels: A, B, C
    # Sample 0: true=[1,0,1], pred=[1,1,0]
    # Sample 1: true=[0,1,1], pred=[0,1,1]
    # Sample 2: true=[1,0,0], pred=[1,0,0]
    # Tag A: TP=2, FP=0, FN=0 -> P=1.0, R=1.0, F1=1.0, support=2
    # Tag B: TP=1, FP=1, FN=0 -> P=0.5, R=1.0, F1=2/3, support=1
    # Tag C: TP=1, FP=0, FN=1 -> P=1.0, R=0.5, F1=2/3, support=2
    # Macro F1 = (1 + 2/3 + 2/3)/3 = 7/9 = 0.7778
    # Micro: TP=4, FP=1, FN=1 -> 2*4 / (8+1+1) = 0.8
    y_true = np.array([[1, 0, 1], [0, 1, 1], [1, 0, 0]])
    y_pred = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 0]])

    m = tagging_metrics(y_true, y_pred, ["A", "B", "C"])
    assert m["per_tag"]["A"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 2}
    assert m["per_tag"]["B"] == {
        "precision": 0.5,
        "recall": 1.0,
        "f1": pytest.approx(0.6667, abs=1e-4),
        "support": 1,
    }
    assert m["per_tag"]["C"] == {
        "precision": 1.0,
        "recall": 0.5,
        "f1": pytest.approx(0.6667, abs=1e-4),
        "support": 2,
    }
    assert m["macro_f1"] == pytest.approx(0.7778, abs=1e-4)
    assert m["micro_f1"] == pytest.approx(0.8, abs=1e-4)
    assert len(TAGS) == 4


def test_retrieval_metrics_hand_computed() -> None:
    """Verify Hit@1, Hit@3, Hit@5, and MRR against hand-computed values."""
    ranked = [
        ["c1", "c2", "c3", "c4", "c5"],  # gold=["c1"] -> rank 1 -> rr=1.0
        ["c1", "c2", "c3", "c4", "c5"],  # gold=["c3"] -> rank 3 -> rr=1/3
        ["c1", "c2", "c3", "c4", "c5"],  # gold=["c6"] -> miss  -> rr=0.0
    ]
    gold = [["c1"], ["c3"], ["c6"]]
    m = retrieval_metrics(ranked, gold, ks=(1, 3, 5))
    assert m["hit@1"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["hit@3"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["hit@5"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["mrr"] == pytest.approx((1.0 + 1 / 3 + 0.0) / 3, abs=1e-4)


def test_rouge_l_and_readability() -> None:
    """Verify rouge_l and readability return expected ranges."""
    assert rouge_l("Tenant must pay rent on the fifth day.", "Tenant must pay rent on the fifth day.") == 1.0
    assert rouge_l("", "reference") == 0.0
    partial = rouge_l("Tenant pays rent on the fifth.", "Tenant must pay rent on the fifth day.")
    assert 0.0 < partial < 1.0

    r = readability("The tenant pays rent every month. Keep the room clean and safe.")
    assert set(r.keys()) == {"flesch_reading_ease", "fk_grade"}
    assert r["fk_grade"] >= 0.0
