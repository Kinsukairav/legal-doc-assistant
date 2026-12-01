"""Tests for Step 3 classical baselines (SYNTHETIC fixtures only)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from legalassist.evaluation.data import TAGS
from legalassist.qa.baselines import BM25Retriever, TfidfRetriever
from legalassist.summarization.textrank import textrank_summarize
from legalassist.tagging.classical import (
    build_model,
    fit,
    predict,
    predict_proba,
    preprocess_text,
)
from scripts.run_retrieval_baseline import run_retrieval_baseline
from scripts.run_tagging_baseline import run_tagging_baseline
from scripts.run_textrank_baseline import run_textrank_baseline


def test_preprocess_text_and_stemming() -> None:
    """Classical preprocessing lowercases, drops stopwords, and supports optional stemming."""
    tokens = preprocess_text("The Tenant SHALL NOT sublet the premises!", use_stemming=False).split()
    assert "the" not in tokens
    assert "tenant" in tokens
    assert "sublet" in tokens

    stemmed = preprocess_text("Penalties for late payments", use_stemming=True).split()
    assert "penalti" in stemmed or "payment" in stemmed


def test_tfidf_lr_learns_separable_synthetic_set() -> None:
    """SYNTHETIC: TF-IDF + LR separates obvious obligation/right/deadline/penalty clauses."""
    train_data = [
        ("Tenant shall maintain the apartment in clean condition.", [1, 0, 0, 0]),
        ("Lessee must keep the premises tidy and free of damage.", [1, 0, 0, 0]),
        ("User agrees to provide accurate registration details.", [1, 0, 0, 0]),
        ("Tenant may renew the lease for another term upon request.", [0, 1, 0, 0]),
        ("User is entitled to download and export personal content.", [0, 1, 0, 0]),
        ("Landlord has the right to inspect after prior notice.", [0, 1, 0, 0]),
        ("Payment is due within 30 days of the invoice date.", [0, 0, 1, 0]),
        ("Notice must be submitted before 15 January 2027.", [0, 0, 1, 0]),
        ("Appeals expire after a 14 day grace window.", [0, 0, 1, 0]),
        ("Late payment incurs a fine of Rs. 500 per day.", [0, 0, 0, 1]),
        ("Breach triggers forfeiture of the security deposit and eviction.", [0, 0, 0, 1]),
        ("Default carries an interest penalty of 12 percent.", [0, 0, 0, 1]),
        # Multi-label examples
        ("Tenant must pay rent within 5 days or incur a late fee fine.", [1, 0, 1, 1]),
        ("User may cancel within 14 days.", [0, 1, 1, 0]),
    ]
    texts = [t for t, _ in train_data]
    y = np.array([lbl for _, lbl in train_data], dtype=int)

    model = build_model()
    fit(model, texts, y)

    test_texts = [
        "Lessee must keep the apartment clean.",
        "User is entitled to export personal content.",
        "Submit response within 30 days.",
        "Forfeiture and fine apply upon default.",
    ]
    probs = predict_proba(model, test_texts)
    preds = predict(model, test_texts, threshold=0.5)

    assert probs.shape == (4, len(TAGS))
    assert preds[0, 0] == 1  # obligation
    assert preds[1, 1] == 1  # right
    assert preds[2, 2] == 1  # deadline
    assert preds[3, 3] == 1  # penalty


def test_retrievers_rank_matching_synthetic_clause_first() -> None:
    """SYNTHETIC: both TF-IDF and BM25 rank the exact relevant clause first."""
    clauses = [
        {"id": "c1", "text": "The landlord owns the building structure and external walls."},
        {"id": "c2", "text": "Monthly rent of Rs. 22,000 is payable by bank transfer."},
        {"id": "c3", "text": "Subletting or assigning the apartment without written consent is prohibited."},
        {"id": "c4", "text": "Late rent beyond ten days attracts a daily penalty fee of Rs. 500."},
        {"id": "c5", "text": "Water and electricity utility bills are paid directly by the tenant."},
    ]

    tfidf = TfidfRetriever(clauses)
    bm25 = BM25Retriever(clauses)

    query = "What is the penalty fee for late rent?"
    assert tfidf.retrieve(query, k=3)[0][0] == "c4"
    assert bm25.retrieve(query, k=3)[0][0] == "c4"
    assert "Rs. 500" in tfidf.top1_answer(query)
    assert "Rs. 500" in bm25.top1_answer(query)

    # Second query targeting subletting
    q2 = "Can I sublet the apartment?"
    assert tfidf.retrieve(q2, k=2)[0][0] == "c3"
    assert bm25.retrieve(q2, k=2)[0][0] == "c3"


def test_textrank_respects_word_budget_and_original_order() -> None:
    """SYNTHETIC: TextRank stays within word budget and preserves sentence order."""
    sentences = [
        "1. The tenant must pay monthly rent of twenty thousand rupees on the fifth day.",
        "2. Security deposit equals two months of monthly rent and covers unpaid rent.",
        "3. Decorative garden pots on the balcony remain optional for residents.",
        "4. Late monthly rent triggers a penalty charge after a five day grace window.",
        "5. Either party may terminate after giving thirty days written notice.",
        "6. Unpaid rent and structural damage may be deducted from the security deposit.",
    ]
    doc_text = " ".join(sentences)

    budget = 45
    summary = textrank_summarize(doc_text, word_budget=budget)
    words = summary.split()
    assert 0 < len(words) <= budget

    # Verify extracted sentences appear in original document order.
    selected_positions: list[int] = []
    for sent in sentences:
        if sent in summary:
            selected_positions.append(doc_text.index(sent))
    assert len(selected_positions) >= 2
    assert selected_positions == sorted(selected_positions)


def test_baseline_runners_end_to_end_synthetic_partial(tmp_path: Path) -> None:
    """SYNTHETIC: runner scripts handle partial data cleanly and mark partial=True."""
    gold_dir = tmp_path / "gold"
    raw_dir = tmp_path / "raw"
    results_dir = tmp_path / "results"
    gold_dir.mkdir()
    raw_dir.mkdir()

    # 2 synthetic annotated docs -> triggers < 4 docs partial warning
    for doc_id, doc_type in (("rent_01", "rental_agreement"), ("tos_01", "terms_of_service")):
        (gold_dir / f"{doc_id}.clauses.json").write_text(
            json.dumps(
                {
                    "doc_id": doc_id,
                    "doc_type": doc_type,
                    "annotated": True,
                    "clauses": [
                        {"id": "c1", "text": "Party must pay fee within 10 days.", "tags": ["obligation", "deadline"]},
                        {"id": "c2", "text": "Party may cancel anytime.", "tags": ["right"]},
                        {"id": "c3", "text": "Breach causes a fine penalty.", "tags": ["penalty"]},
                    ],
                }
            ),
            encoding="utf-8",
        )
        (gold_dir / f"{doc_id}.qa.json").write_text(
            json.dumps(
                {
                    "questions": [
                        {
                            "q": "What is the penalty for breach?",
                            "answerable": True,
                            "evidence_clause_ids": ["c3"],
                            "gold_answer": "A fine penalty.",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        (gold_dir / f"{doc_id}.summary.txt").write_text(
            "Party must pay within ten days and may cancel anytime; breach brings a fine.",
            encoding="utf-8",
        )

    tag_res = run_tagging_baseline(gold_dir=gold_dir, output_path=results_dir / "tag.json")
    assert tag_res["n_docs"] == 2
    assert tag_res["is_complete_corpus"] is False
    assert tag_res["partial"] is True
    assert len(tag_res["per_fold"]) == 2

    ret_res = run_retrieval_baseline(gold_dir=gold_dir, output_path=results_dir / "ret.json")
    assert ret_res["n_docs"] == 2
    assert ret_res["n_questions"] == 2
    assert ret_res["partial"] is True
    assert ret_res["overall"]["tfidf"]["hit@1"] == 1.0
    assert ret_res["overall"]["bm25"]["hit@1"] == 1.0

    sum_res = run_textrank_baseline(
        gold_dir=gold_dir, raw_dir=raw_dir, output_path=results_dir / "sum.json"
    )
    assert sum_res["n_docs"] == 2
    assert sum_res["partial"] is True
    assert sum_res["mean_metrics"]["rouge_l"] > 0.0
