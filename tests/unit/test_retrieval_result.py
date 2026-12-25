"""Tests for how a ranked list of chunks is turned into the ranked documents that are scored."""

from __future__ import annotations

from agentic_rag.domain.document import Chunk, DatasetSource
from agentic_rag.domain.retrieval import RetrievalResult, RetrievalStrategy, ScoredChunk


def _result(document_ids: list[str]) -> RetrievalResult:
    chunks = [
        Chunk(f"{doc}::chunk{i}", doc, DatasetSource.SCIFACT, "text", i)
        for i, doc in enumerate(document_ids)
    ]
    return RetrievalResult(
        query_id="q1",
        strategy=RetrievalStrategy.SPARSE_BM25,
        ranked_chunks=[ScoredChunk(chunk, 1.0, rank) for rank, chunk in enumerate(chunks)],
        latency_seconds=0.0,
    )


def test_a_long_document_does_not_use_up_several_of_the_top_k_places():
    result = _result(["long", "long", "long", "b", "c"])

    assert result.top_k_document_ids(3) == ["long", "b", "c"]


def test_returns_fewer_documents_only_when_fewer_were_found():
    assert _result(["a", "a", "b"]).top_k_document_ids(10) == ["a", "b"]
