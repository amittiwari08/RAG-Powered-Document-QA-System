import zlib

import numpy as np
import pytest

from app.embeddings import embedder
from app.retrieval.vector_store import tokenize


def fake_embed(texts):
    """Bag-of-words vectors: texts that share words end up close together."""
    vectors = np.zeros((len(texts), 256), dtype="float32")
    for row, text in enumerate(texts):
        for token in tokenize(text):
            vectors[row, zlib.crc32(token.encode()) % 256] += 1
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


@pytest.fixture
def fake_models(monkeypatch):
    """Replace the downloaded models, so tests run offline."""
    monkeypatch.setattr(embedder, "embed_passages", fake_embed)
    monkeypatch.setattr(embedder, "embed_query", lambda text: fake_embed([text]))
    monkeypatch.setattr(embedder, "rerank", lambda query, texts: None)


class FakeLLM:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def stream(self, messages):
        self.calls.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        yield from reply.split(" ") if " " not in reply else [w + " " for w in reply.split(" ")]
