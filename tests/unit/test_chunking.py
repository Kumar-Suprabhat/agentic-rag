"""Tests for the document chunking strategies."""

from __future__ import annotations

import pytest

from agentic_rag.data.chunking import SentenceWindowChunker, build_chunker_for_source
from agentic_rag.domain.document import DatasetSource, Document


def _make_document(text: str, title: str = "") -> Document:
    return Document(
        document_id="doc1", source=DatasetSource.SCIFACT, title=title, text=text, metadata={}
    )


def test_sentence_window_chunker_splits_long_document_into_multiple_chunks():
    long_text = " ".join(f"This is sentence number {i} with some words." for i in range(40))
    document = _make_document(long_text)
    chunks = SentenceWindowChunker(target_words=50, overlap_sentences=1).chunk(document)

    assert len(chunks) > 1
    assert [chunk.position for chunk in chunks] == list(range(len(chunks)))


def test_sentence_window_chunker_keeps_short_document_as_one_chunk():
    document = _make_document("Only one short sentence here.")
    chunks = SentenceWindowChunker(target_words=180).chunk(document)
    assert len(chunks) == 1


def test_sentence_window_chunker_rejects_invalid_arguments():
    with pytest.raises(ValueError):
        SentenceWindowChunker(target_words=0)
    with pytest.raises(ValueError):
        SentenceWindowChunker(overlap_sentences=-1)


def test_long_finance_pages_are_split_so_the_models_can_read_all_of_them():
    # The embedding model reads 256 tokens. A whole page is several times longer, so indexing it
    # as one chunk would leave most of its table unsearchable.
    rows = "\n".join(f"Item {i} | {i * 1000} | {i * 1100} | {i * 1200}" for i in range(120))
    page = Document(
        document_id="doc1",
        source=DatasetSource.T2_RAGBENCH,
        title="Acme annual report 2018",
        text=rows,
    )

    chunks = build_chunker_for_source(DatasetSource.T2_RAGBENCH).chunk(page)

    assert len(chunks) > 3
    assert all(len(chunk.text.split()) <= 160 for chunk in chunks)
    assert all(chunk.text.startswith("Acme annual report 2018\n") for chunk in chunks)
    assert "Item 119 |" in chunks[-1].text


def test_table_rows_stay_on_separate_lines():
    page = Document(
        document_id="doc1", source=DatasetSource.T2_RAGBENCH, title="", text="Revenue | 5\nCost | 3"
    )

    chunks = build_chunker_for_source(DatasetSource.T2_RAGBENCH).chunk(page)

    assert chunks[0].text == "Revenue | 5\nCost | 3"


def test_news_chunks_name_their_publisher_and_year():
    article = Document(
        document_id="doc1",
        source=DatasetSource.MULTIHOP_RAG,
        title="Big match",
        text="They won.",
        metadata={"entity": "Sporting News", "year": "2023"},
    )

    chunks = build_chunker_for_source(DatasetSource.MULTIHOP_RAG).chunk(article)

    assert chunks[0].text == "Big match\nSporting News, 2023\nThey won."


def test_no_extra_chunk_that_only_repeats_the_overlap():
    document = _make_document("One two three. Four five six.")

    chunks = SentenceWindowChunker(target_words=3, overlap_sentences=1).chunk(document)

    assert [chunk.text for chunk in chunks] == ["One two three.", "One two three. Four five six."]


def test_empty_document_produces_no_chunks():
    assert SentenceWindowChunker().chunk(_make_document("")) == []
