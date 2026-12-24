"""Embedding and reranking models, loaded once per process."""

import logging
from functools import lru_cache

import numpy as np

from app.config import EMBEDDING_MODEL, RERANK_MODEL

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _embedding_model():
    from fastembed import TextEmbedding

    return TextEmbedding(EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def _rerank_model():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(RERANK_MODEL)


def _normalize(vectors) -> np.ndarray:
    matrix = np.asarray(list(vectors), dtype="float32")
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def embed_passages(texts: list[str]) -> np.ndarray:
    return _normalize(_embedding_model().embed(texts, batch_size=32))


def embed_query(text: str) -> np.ndarray:
    return _normalize(_embedding_model().query_embed(text))


def rerank(query: str, texts: list[str]) -> list[float] | None:
    """Score each text against the query, or return None if reranking is unavailable."""
    if not RERANK_MODEL:
        return None
    try:
        return [float(score) for score in _rerank_model().rerank(query, texts)]
    except Exception:
        log.exception("Reranker unavailable, using the hybrid search order instead")
        return None
