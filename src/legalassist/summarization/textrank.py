"""Pure-NumPy TextRank extractive summarizer."""

from __future__ import annotations

import re

import numpy as np

_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "mr",
        "ms",
        "mrs",
        "dr",
        "rs",
        "no",
        "vs",
        "st",
        "co",
        "sr",
        "jr",
        "lt",
        "eg",
        "ie",
        "sec",
        "art",
        "ltd",
        "inc",
        "pvt",
        "etc",
        "cl",
    }
)

_BASIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)

_SENT_END_RE = re.compile(r"[.!?]+(?=\s+[A-Z0-9\"'(\[])")
_WORD_RE = re.compile(r"[a-z0-9]+")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences while respecting common legal abbreviations."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    split_points = [0]
    for match in _SENT_END_RE.finditer(cleaned):
        if match.group(0).startswith("."):
            prefix = cleaned[: match.start()]
            tok_match = re.search(r"([A-Za-z0-9]+)$", prefix)
            if tok_match:
                tok = tok_match.group(1)
                if tok.isdigit() or tok.lower() in _ABBREVIATIONS:
                    continue
        split_points.append(match.end())
    split_points.append(len(cleaned))

    sentences: list[str] = []
    for idx in range(len(split_points) - 1):
        sent = cleaned[split_points[idx] : split_points[idx + 1]].strip()
        if sent:
            sentences.append(sent)
    return sentences


def _tfidf_matrix(sentences: list[str]) -> np.ndarray:
    """Build L2-normalized TF-IDF sentence vectors using NumPy only."""
    tokenized: list[list[str]] = []
    vocab_set: set[str] = set()
    for sent in sentences:
        toks = [w for w in _WORD_RE.findall(sent.lower()) if w not in _BASIC_STOPWORDS]
        if not toks:
            toks = _WORD_RE.findall(sent.lower())
        tokenized.append(toks)
        vocab_set.update(toks)

    if not vocab_set:
        return np.zeros((len(sentences), 0), dtype=float)

    vocab = {word: idx for idx, word in enumerate(sorted(vocab_set))}
    n_sents = len(sentences)
    n_vocab = len(vocab)

    tf = np.zeros((n_sents, n_vocab), dtype=float)
    df = np.zeros(n_vocab, dtype=float)

    for row_idx, toks in enumerate(tokenized):
        if not toks:
            continue
        seen_cols: set[int] = set()
        for tok in toks:
            col = vocab[tok]
            tf[row_idx, col] += 1.0
            seen_cols.add(col)
        tf[row_idx] /= len(toks)
        for col in seen_cols:
            df[col] += 1.0

    idf = np.log((n_sents + 1.0) / (df + 1.0)) + 1.0
    tfidf = tf * idf

    norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
    nonzero = norms[:, 0] > 0
    tfidf[nonzero] = tfidf[nonzero] / norms[nonzero]
    return tfidf


def _pagerank(sim_matrix: np.ndarray, damping: float = 0.85, max_iter: int = 100, tol: float = 1e-6) -> np.ndarray:
    """Compute PageRank scores via power iteration."""
    n = sim_matrix.shape[0]
    if n == 0:
        return np.zeros(0, dtype=float)
    if n == 1:
        return np.ones(1, dtype=float)

    graph = np.array(sim_matrix, dtype=float, copy=True)
    np.fill_diagonal(graph, 0.0)
    graph = np.clip(graph, 0.0, None)

    row_sums = graph.sum(axis=1, keepdims=True)
    transition = np.empty_like(graph)
    dangling = (row_sums[:, 0] == 0.0)
    transition[~dangling] = graph[~dangling] / row_sums[~dangling]
    transition[dangling] = 1.0 / n

    scores = np.full(n, 1.0 / n, dtype=float)
    teleport = (1.0 - damping) / n
    for _ in range(max_iter):
        next_scores = teleport + damping * (transition.T @ scores)
        if np.abs(next_scores - scores).sum() < tol:
            scores = next_scores
            break
        scores = next_scores
    return scores


def textrank_summarize(
    text: str,
    word_budget: int = 200,
    damping: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> str:
    """Extractive TextRank summarizer returning top sentences in original order.

    Args:
        text: Input document text.
        word_budget: Maximum word budget for the output summary (default 200).
        damping: PageRank damping factor (default 0.85).
        max_iter: Maximum power-iteration steps.
        tol: L1 convergence tolerance.

    Returns:
        Extractive summary string within ``word_budget`` words.
    """
    if word_budget <= 0:
        return ""
    sentences = split_sentences(text)
    if not sentences:
        return ""

    tfidf = _tfidf_matrix(sentences)
    sim = tfidf @ tfidf.T if tfidf.shape[1] > 0 else np.zeros((len(sentences), len(sentences)))
    scores = _pagerank(sim, damping=damping, max_iter=max_iter, tol=tol)

    ranked_indices = sorted(
        range(len(sentences)),
        key=lambda idx: (-float(scores[idx]), idx),
    )

    selected_indices: list[int] = []
    used_words = 0
    for idx in ranked_indices:
        n_words = len(sentences[idx].split())
        if used_words + n_words <= word_budget:
            selected_indices.append(idx)
            used_words += n_words

    if not selected_indices:
        # Even the shortest/top sentence exceeded word_budget; truncate top sentence safely.
        top_words = sentences[ranked_indices[0]].split()[:word_budget]
        return " ".join(top_words)

    selected_indices.sort()
    return " ".join(sentences[idx] for idx in selected_indices)
