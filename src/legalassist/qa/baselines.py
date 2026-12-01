"""Classical lexical retrieval baselines (TF-IDF and BM25) over document clauses."""

from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _extract_id_text(item: Any) -> tuple[str, str]:
    """Read (id, text) from either a dict or a Clause-like object."""
    if isinstance(item, dict):
        return str(item["id"]), str(item["text"])
    return str(getattr(item, "id")), str(getattr(item, "text"))


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization for BM25."""
    return _TOKEN_RE.findall(text.lower())


class _BaseClauseRetriever:
    """Shared clause storage and top-1 extractive helper."""

    def __init__(self, clauses: Sequence[Any]) -> None:
        pairs = [_extract_id_text(c) for c in clauses]
        self._ids: list[str] = [cid for cid, _ in pairs]
        self._texts: list[str] = [txt for _, txt in pairs]
        self._id_to_text: dict[str, str] = dict(pairs)

    def retrieve(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        """Return top-k ``(clause_id, score)`` pairs sorted descending by score."""
        raise NotImplementedError

    def top1_answer(self, query: str) -> str:
        """Return the highest-ranked clause text (Q1 extractive baseline)."""
        hits = self.retrieve(query, k=1)
        if not hits:
            return ""
        return self._id_to_text.get(hits[0][0], "")


class TfidfRetriever(_BaseClauseRetriever):
    """TF-IDF cosine-similarity retriever over a document's clauses."""

    def __init__(self, clauses: Sequence[Any]) -> None:
        super().__init__(clauses)
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        if self._texts:
            try:
                vec = TfidfVectorizer(
                    ngram_range=(1, 2),
                    lowercase=True,
                    stop_words="english",
                )
                mat = vec.fit_transform(self._texts)
            except ValueError:
                vec = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b")
                try:
                    mat = vec.fit_transform(self._texts)
                except ValueError:
                    return
            self._vectorizer = vec
            self._matrix = mat

    def retrieve(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        if not self._ids or k <= 0:
            return []
        if self._vectorizer is None or self._matrix is None:
            return [(cid, 0.0) for cid in self._ids[:k]]

        q_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self._matrix).ravel()
        ranked_indices = sorted(
            range(len(self._ids)),
            key=lambda idx: (-float(scores[idx]), idx),
        )
        return [(self._ids[idx], round(float(scores[idx]), 6)) for idx in ranked_indices[:k]]


class BM25Retriever(_BaseClauseRetriever):
    """Okapi BM25 retriever (via rank_bm25) over a document's clauses."""

    def __init__(self, clauses: Sequence[Any]) -> None:
        super().__init__(clauses)
        self._tokenized_corpus = [_tokenize(text) for text in self._texts]
        has_tokens = any(tokens for tokens in self._tokenized_corpus)
        self._bm25 = BM25Okapi(self._tokenized_corpus) if (self._texts and has_tokens) else None

    def retrieve(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        if not self._ids or k <= 0:
            return []
        if self._bm25 is None:
            return [(cid, 0.0) for cid in self._ids[:k]]

        q_tokens = _tokenize(query)
        if not q_tokens:
            return [(cid, 0.0) for cid in self._ids[:k]]

        scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=float)
        ranked_indices = sorted(
            range(len(self._ids)),
            key=lambda idx: (-float(scores[idx]), idx),
        )
        return [(self._ids[idx], round(float(scores[idx]), 6)) for idx in ranked_indices[:k]]
