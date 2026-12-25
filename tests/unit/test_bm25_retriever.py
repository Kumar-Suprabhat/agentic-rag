"""Tests for the pure in-memory BM25 retriever (no DB/network required)."""

from __future__ import annotations

import pytest

from agentic_rag.domain.document import Chunk, DatasetSource
from agentic_rag.domain.retrieval import RetrievalStrategy
from agentic_rag.retrieval.bm25_retriever import Bm25Retriever, tokenize


def _chunk(chunk_id: str, text: str, document_id: str | None = None) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id or chunk_id,
        source=DatasetSource.SCIFACT,
        text=text,
        position=0,
    )


def _ids(scored_chunks) -> list[str]:
    return [scored.chunk.chunk_id for scored in scored_chunks]


def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("Hello, World! 123") == ["hello", "world", "123"]


def test_tokenize_matches_different_forms_of_a_word():
    assert tokenize("connected") == tokenize("connecting") == tokenize("connections")


def test_tokenize_drops_filler_words():
    assert tokenize("What is the capital of France?") == tokenize("capital France")


def test_bm25_retriever_ranks_exact_keyword_match_first():
    chunks = [
        _chunk("c1", "The mitochondria is the powerhouse of the cell."),
        _chunk("c2", "Paris is the capital of France."),
        _chunk("c3", "Photosynthesis converts light into chemical energy."),
    ]
    retriever = Bm25Retriever(chunks)

    result = retriever.retrieve("What is the capital of France?", query_id="q1", top_k=2)

    assert result.strategy == RetrievalStrategy.SPARSE_BM25
    assert result.ranked_chunks[0].chunk.chunk_id == "c2"
    assert result.ranked_chunks[0].rank == 0


def test_scores_follow_the_bm25_formula():
    # One matching word, two chunks of equal length, so length normalisation is 1:
    # idf = ln(1 + (2 - 1 + 0.5) / (1 + 0.5)) = ln 2, and tf part = 1 * 2.2 / (1 + 1.2) = 1.
    retriever = Bm25Retriever([_chunk("a", "apple pie"), _chunk("b", "plum cake")])

    top = retriever.search("apple", depth=5)

    assert _ids(top) == ["a"]
    assert top[0].score == pytest.approx(0.693147, abs=1e-5)


def test_bm25_retriever_rejects_empty_corpus():
    with pytest.raises(ValueError):
        Bm25Retriever([])


def test_bm25_retriever_respects_top_k():
    chunks = [_chunk(f"c{i}", f"document number {i} about topic {i}") for i in range(10)]
    retriever = Bm25Retriever(chunks)

    result = retriever.retrieve("topic 3", query_id="q1", top_k=3)

    assert len(result.ranked_chunks) == 3


def test_returns_one_chunk_per_document_so_top_k_means_k_documents():
    chunks = [_chunk(f"long{i}", f"gold price {i}", document_id="long") for i in range(20)]
    chunks += [_chunk("b", "gold price today and other news"), _chunk("c", "a long gold story")]
    retriever = Bm25Retriever(chunks)

    result = retriever.retrieve("gold price", query_id="q1", top_k=3)

    assert result.top_k_document_ids(3) == ["long", "b", "c"]
    assert [scored.rank for scored in result.ranked_chunks] == [0, 1, 2]


def test_search_can_be_limited_to_some_documents():
    chunks = [_chunk("a", "gold gold gold"), _chunk("b", "gold ring"), _chunk("c", "silver ring")]
    retriever = Bm25Retriever(chunks)

    assert _ids(retriever.search("gold", depth=5, document_ids=["b", "c"])) == ["b"]


def test_expansion_finds_documents_that_share_no_word_with_the_question():
    chunks = [
        _chunk("a", "heart attack also called myocardial infarction"),
        _chunk("b", "myocardial infarction treatment"),
        _chunk("c", "garden flowers"),
    ]
    retriever = Bm25Retriever(chunks)
    question = "heart attack"

    first = retriever.search(question, depth=5)
    expanded = retriever.expanded_search(question, first, depth=5)

    assert _ids(first) == ["a"]
    assert set(_ids(expanded)) == {"a", "b"}


def test_a_question_without_known_words_returns_nothing():
    retriever = Bm25Retriever([_chunk("a", "gold")])

    assert retriever.search("zzz", depth=5) == []
    assert retriever.expanded_search("zzz", [], depth=5) == []
