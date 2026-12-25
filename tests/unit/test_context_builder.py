"""Tests for the text the answer writer gets to read."""

from __future__ import annotations

from agentic_rag.domain.document import Chunk, DatasetSource
from agentic_rag.domain.retrieval import RetrievalResult, RetrievalStrategy, ScoredChunk
from agentic_rag.pipelines.context_builder import ContextBuilder


def _chunk(document: str, position: int, words: int = 10) -> Chunk:
    return Chunk(
        chunk_id=f"{document}::chunk{position}",
        document_id=document,
        source=DatasetSource.MULTIHOP_RAG,
        text=f"{document}-{position} " + "word " * (words - 1),
        position=position,
    )


CORPUS = {document: [_chunk(document, i) for i in range(6)] for document in "abcdefg"}


def _result(*chunks: Chunk) -> RetrievalResult:
    scored = [ScoredChunk(chunk=c, score=1.0 - i / 10, rank=i) for i, c in enumerate(chunks)]
    return RetrievalResult("q", RetrievalStrategy.DENSE, scored, latency_seconds=0.0)


def _names(passage: str) -> list[str]:
    return [word for word in passage.split() if "-" in word]


def test_the_best_document_is_read_around_its_best_passage():
    builder = ContextBuilder(CORPUS.__getitem__, best_document_words=30)

    context = builder.build(_result(CORPUS["a"][3], CORPUS["b"][0]))

    assert _names(context[0]) == ["a-2", "a-3", "a-4"]
    assert _names(context[1]) == ["b-0"]


def test_a_short_best_document_is_given_in_full():
    builder = ContextBuilder(CORPUS.__getitem__, best_document_words=900)

    context = builder.build(_result(CORPUS["a"][5]))

    assert _names(context[0]) == [f"a-{i}" for i in range(6)]


def test_five_different_documents_are_given_even_if_one_fills_the_first_places():
    ranked = [CORPUS["a"][0], CORPUS["a"][1], *(CORPUS[d][0] for d in "bcdefg")]

    context = ContextBuilder(CORPUS.__getitem__, best_document_words=10).build(_result(*ranked))

    assert [_names(passage) for passage in context] == [["a-0"], ["b-0"], ["c-0"], ["d-0"], ["e-0"]]


def test_nothing_found_means_no_context():
    assert ContextBuilder(CORPUS.__getitem__).build(_result()) == []
