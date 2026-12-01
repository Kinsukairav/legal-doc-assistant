"""Classical multi-label clause tagging baseline: TF-IDF + LogisticRegression."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from legalassist.evaluation.data import TAGS

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _load_stopwords() -> frozenset[str]:
    """Use NLTK English stopwords if available, else sklearn built-in stopwords."""
    try:
        from nltk.corpus import stopwords

        return frozenset(stopwords.words("english"))
    except (LookupError, ImportError):
        return frozenset(ENGLISH_STOP_WORDS)


_STOPWORDS: frozenset[str] = _load_stopwords()
_STEMMER = PorterStemmer()


def preprocess_text(text: str, use_stemming: bool = False) -> str:
    """Tokenize, lowercase, remove stopwords, and optionally stem for TF-IDF."""
    tokens = _TOKEN_RE.findall(text.lower())
    filtered = [tok for tok in tokens if tok not in _STOPWORDS]
    if use_stemming:
        filtered = [_STEMMER.stem(tok) for tok in filtered]
    return " ".join(filtered)


@dataclass
class ClassicalClauseTagger:
    """TF-IDF (word 1-2 grams) + OneVsRest LogisticRegression clause tagger."""

    vectorizer: TfidfVectorizer
    classifier: OneVsRestClassifier
    labels: tuple[str, ...] = TAGS
    use_stemming: bool = False
    is_fitted: bool = field(default=False, init=False)

    def _transform_texts(self, texts: Sequence[str]) -> list[str]:
        processed = [preprocess_text(t, use_stemming=self.use_stemming) for t in texts]
        # Avoid empty-vocabulary errors when an isolated snippet contains only stopwords.
        return [p if p else "empty" for p in processed]


def build_model(
    use_stemming: bool = False,
    max_features: int | None = 10000,
    C: float = 1.0,
) -> ClassicalClauseTagger:
    """Create an unfitted TF-IDF + OneVsRest LogisticRegression clause tagger."""
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features,
        token_pattern=r"(?u)\b\w+\b",
    )
    base_lr = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        C=C,
        random_state=42,
    )
    classifier = OneVsRestClassifier(base_lr)
    return ClassicalClauseTagger(
        vectorizer=vectorizer,
        classifier=classifier,
        labels=TAGS,
        use_stemming=use_stemming,
    )


def fit(
    model: ClassicalClauseTagger,
    texts: Sequence[str],
    y: np.ndarray,
) -> ClassicalClauseTagger:
    """Fit vectorizer and multi-label LogisticRegression on clause texts and binary matrix."""
    y_arr = np.asarray(y, dtype=int)
    if y_arr.ndim != 2 or y_arr.shape[1] != len(model.labels):
        raise ValueError(f"Expected y of shape (n_samples, {len(model.labels)}), got {y_arr.shape}")
    if len(texts) != y_arr.shape[0]:
        raise ValueError(f"Length mismatch: {len(texts)} texts vs {y_arr.shape[0]} rows in y")

    prepared = model._transform_texts(texts)
    features = model.vectorizer.fit_transform(prepared)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        model.classifier.fit(features, y_arr)
    model.is_fitted = True
    return model


def predict_proba(model: ClassicalClauseTagger, texts: Sequence[str]) -> np.ndarray:
    """Predict per-tag probabilities of shape ``(n_samples, len(labels))``."""
    if not model.is_fitted:
        raise RuntimeError("Model must be fitted before calling predict_proba.")
    if len(texts) == 0:
        return np.zeros((0, len(model.labels)), dtype=float)

    prepared = model._transform_texts(texts)
    features = model.vectorizer.transform(prepared)
    probs = np.asarray(model.classifier.predict_proba(features), dtype=float)
    return probs


def predict(
    model: ClassicalClauseTagger,
    texts: Sequence[str],
    threshold: float = 0.5,
) -> np.ndarray:
    """Predict binary tag matrix using the given probability threshold (default 0.5)."""
    probs = predict_proba(model, texts)
    return (probs >= threshold).astype(int)
