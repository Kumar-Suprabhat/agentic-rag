"""Tests for the dense, hybrid and reranked retrievers, with small in-memory stand-ins."""

from __future__ import annotations

import numpy as np
import pytest

from agentic_rag.domain.document import Chunk, DatasetSource
from agentic_rag.domain.retrieval import RetrievalResult, RetrievalStrategy, ScoredChunk
from agentic_rag.retrieval.base import Retriever
from agentic_rag.retrieval.dense_retriever import DenseRetriever
from agentic_rag.retrieval.hybrid_retriever import HybridRetriever
from agentic_rag.retrieval.reranked_retriever import RerankedRetriever
from agentic_rag.storage.vector_index.base import VectorIndex, VectorSearchHit


def _chunk(document_id: str, position: int = 0) -> Chunk:
    chunk_id = f"{document_id}::chunk{position}"
    return Chunk(chunk_id, document_id, DatasetSource.SCIFACT, f"text of {chunk_id}", position)


class _InMemoryIndex(VectorIndex):
    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self._vectors = {chunk_id: np.array(v, np.float32) for chunk_id, v in vectors.items()}

    def upsert(self, chunk_ids, embeddings) -> None:
        raise NotImplementedError

    def search(self, query_embedding, top_k):
        hits = [VectorSearchHit(i, float(v @ query_embedding)) for i, v in self._vectors.items()]
        return sorted(hits, key=lambda hit: -hit.score)[:top_k]

    def get_vectors(self, chunk_ids):
        return np.stack([self._vectors[chunk_id] for chunk_id in chunk_ids])

    def count(self) -> int:
        return len(self._vectors)


class _Chunks:
    """Stands in for `ChunkRepository`."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = {chunk.chunk_id: chunk for chunk in chunks}

    def get_many(self, chunk_ids: list[str]) -> list[Chunk]:
        return [self._chunks[i] for i in chunk_ids if i in self._chunks]


class _Embedder:
    dimensions = 2

    def encode(self, texts, batch_size=1, show_progress=False):
        return np.array([[1.0, 0.0]] * len(texts), np.float32)

    def encode_one(self, text):
        return self.encode([text])[0]


class _FixedRetriever(Retriever):
    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        self.requested_depths: list[int] = []

    def retrieve(self, query_text: str, query_id: str, top_k: int) -> RetrievalResult:
        self.requested_depths.append(top_k)
        ranked = [ScoredChunk(c, 1.0 / (i + 1), i) for i, c in enumerate(self._chunks[:top_k])]
        return RetrievalResult(query_id, RetrievalStrategy.SPARSE_BM25, ranked, 0.0)


class _ReverseReranker:
    """Puts the last candidate first, so its effect is easy to see."""

    def __init__(self) -> None:
        self.pool_sizes: list[int] = []

    def rerank(self, query_text, candidates, top_k):
        self.pool_sizes.append(len(candidates))
        reordered = [
            ScoredChunk(c.chunk, float(len(candidates) - i), i)
            for i, c in enumerate(reversed(candidates))
        ]
        return reordered[:top_k]


@pytest.fixture
def dense() -> DenseRetriever:
    # "long" has 30 chunks that all match better than anything else.
    chunks = [_chunk("long", i) for i in range(30)] + [_chunk("b"), _chunk("c")]
    vectors = {c.chunk_id: [1.0 - i / 1000, 0.0] for i, c in enumerate(chunks)}
    return DenseRetriever(_Embedder(), _InMemoryIndex(vectors), _Chunks(chunks))  # type: ignore[arg-type]


def test_dense_returns_distinct_documents_even_if_one_has_many_close_chunks(dense):
    result = dense.retrieve("question", "q1", top_k=3)

    assert result.top_k_document_ids(3) == ["long", "b", "c"]
    assert [scored.rank for scored in result.ranked_chunks] == [0, 1, 2]


def test_dense_keeps_the_best_chunk_of_each_document(dense):
    result = dense.retrieve("question", "q1", top_k=1)

    assert result.ranked_chunks[0].chunk.chunk_id == "long::chunk0"


def test_hybrid_counts_a_document_found_by_both_searches_even_through_different_chunks():
    sparse = _FixedRetriever([_chunk("a", 0), _chunk("both", 1)])
    dense = _FixedRetriever([_chunk("b", 0), _chunk("both", 7)])

    result = HybridRetriever(sparse, dense).retrieve("question", "q1", top_k=3)

    assert result.top_k_document_ids(3) == ["both", "a", "b"]


def test_hybrid_searches_equally_deep_whatever_the_caller_asks_for():
    # The candidates must not depend on top_k, or "Hybrid" would mean something else inside the
    # reranked pipeline than it does on its own.
    sparse, dense = _FixedRetriever([_chunk("a")]), _FixedRetriever([_chunk("b")])
    hybrid = HybridRetriever(sparse, dense)

    hybrid.retrieve("question", "q1", top_k=10)
    hybrid.retrieve("question", "q1", top_k=30)

    assert sparse.requested_depths == dense.requested_depths == [50, 50]


def test_reranked_reads_thirty_documents_and_returns_top_k():
    base = _FixedRetriever([_chunk(f"d{i}") for i in range(50)])
    reranker = _ReverseReranker()

    result = RerankedRetriever(base, reranker).retrieve("question", "q1", top_k=10)

    assert reranker.pool_sizes == [30]
    assert result.top_k_document_ids(10)[0] == "d29"
    assert len(result.ranked_chunks) == 10
