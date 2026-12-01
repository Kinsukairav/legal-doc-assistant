"""Hybrid RAG Q&A – BM25 + dense retrieval via FAISS."""

from legalassist.qa.baselines import BM25Retriever, TfidfRetriever

__all__ = ["BM25Retriever", "TfidfRetriever"]
