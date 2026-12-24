"""In-memory hybrid index: FAISS for meaning, BM25 for exact words.

Each browser session owns one index, so visitors to a shared deployment never
see each other's documents.
"""

import re

import bm25s
import faiss
import numpy as np
from langchain_core.documents import Document

from app.config import CANDIDATES, TOP_K
from app.embeddings import embedder

RRF_K = 60


def tokenize(text: str) -> list[str]:
    # \w leaves out Devanagari vowel signs, so that block is listed as well
    return re.findall(r"[\w\u0900-\u097F]+", text.lower())


class HybridIndex:
    def __init__(self):
        self.passages: list[Document] = []
        self._vectors: np.ndarray | None = None
        self._faiss = None
        self._bm25 = None

    def __len__(self) -> int:
        return len(self.passages)

    def add(self, passages: list[Document]) -> None:
        if not passages:
            return
        vectors = embedder.embed_passages([p.page_content for p in passages])
        self._vectors = vectors if self._vectors is None else np.vstack([self._vectors, vectors])
        self.passages = self.passages + passages
        self._rebuild()

    def remove(self, doc_id: str) -> None:
        keep = [i for i, p in enumerate(self.passages) if p.metadata["doc_id"] != doc_id]
        self.passages = [self.passages[i] for i in keep]
        self._vectors = self._vectors[keep] if keep else None
        self._rebuild()

    def _rebuild(self) -> None:
        self._faiss = self._bm25 = None
        if not self.passages:
            return
        self._faiss = faiss.IndexFlatIP(self._vectors.shape[1])
        self._faiss.add(self._vectors)
        tokens = [tokenize(p.page_content) for p in self.passages]
        if any(tokens):
            self._bm25 = bm25s.BM25()
            self._bm25.index(tokens, show_progress=False)

    def search(
        self, query: str, doc_ids: list[str] | None = None, top_k: int = TOP_K
    ) -> list[Document]:
        """Return the best passages, optionally only from the given documents."""
        allowed = [
            i for i, p in enumerate(self.passages) if not doc_ids or p.metadata["doc_id"] in doc_ids
        ]
        if not allowed:
            return []

        params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(allowed))
        limit = min(CANDIDATES, len(allowed))
        _, found = self._faiss.search(embedder.embed_query(query), limit, params=params)
        rankings = [[int(i) for i in found[0] if i >= 0]]

        query_tokens = tokenize(query)
        if self._bm25 is not None and query_tokens:
            scores = self._bm25.get_scores(query_tokens)
            by_score = sorted((i for i in allowed if scores[i] > 0), key=lambda i: -scores[i])
            rankings.append(by_score[:limit])

        # Reciprocal rank fusion merges the two lists without comparing raw scores
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, i in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1 / (RRF_K + rank + 1)
        candidates = sorted(fused, key=lambda i: -fused[i])[:CANDIDATES]

        scores = embedder.rerank(query, [self.passages[i].page_content for i in candidates])
        if scores is not None:
            order = sorted(range(len(candidates)), key=lambda n: -scores[n])
            candidates = [candidates[n] for n in order]
        return [self.passages[i] for i in candidates[:top_k]]
