"""Multi-label clause tagging (obligation / right / deadline / penalty)."""

from legalassist.tagging.classical import (
    ClassicalClauseTagger,
    build_model,
    fit,
    predict,
    predict_proba,
    preprocess_text,
)

__all__ = [
    "ClassicalClauseTagger",
    "build_model",
    "fit",
    "predict",
    "predict_proba",
    "preprocess_text",
]
