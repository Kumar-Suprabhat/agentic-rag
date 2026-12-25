"""Tests for the ingestion path's protection against mixing two versions of the corpus."""

from __future__ import annotations

import numpy as np
import pytest

from agentic_rag.data.base_loader import LoadedDataset
from agentic_rag.domain.document import DatasetSource, Document
from agentic_rag.indexing import IndexingService, StaleIndexError


class _Store:
    """Stands in for the repositories and the vector index, and remembers what was written."""

    def __init__(self, existing_chunk_ids: set[str], existing_vectors: int = 0) -> None:
        self.chunk_ids = set(existing_chunk_ids)
        self.vectors = existing_vectors
        self.writes = 0

    def list_ids(self) -> set[str]:
        return set(self.chunk_ids)

    def bulk_upsert(self, items) -> None:
        self.writes += 1

    bulk_upsert_queries = bulk_upsert_judgments = bulk_upsert

    def upsert(self, chunk_ids, embeddings) -> None:
        self.vectors += len(chunk_ids)

    def count(self) -> int:
        return self.vectors


class _Embedder:
    dimensions = 2

    def encode(self, texts, batch_size=1, show_progress=False):
        return np.zeros((len(texts), 2), np.float32)

    def encode_one(self, text):
        return self.encode([text])[0]


def _index(store: _Store) -> int:
    documents = [Document("scifact::1", DatasetSource.SCIFACT, "Title", "One sentence.")]
    service = IndexingService(store, store, store, _Embedder(), store)  # type: ignore[arg-type]
    return service.index_dataset(LoadedDataset(documents=documents, queries=[], judgments=[]))


def test_indexes_into_an_empty_store():
    store = _Store(set())

    assert _index(store) == 1
    assert store.vectors == 1


def test_refuses_to_add_to_chunks_from_another_version_before_writing_anything():
    store = _Store({"scifact::1::chunk0", "t2_ragbench::old_page::chunk0"})

    with pytest.raises(StaleIndexError, match="1 chunk"):
        _index(store)

    assert store.writes == 0


def test_reports_a_vector_index_that_holds_more_than_this_corpus():
    with pytest.raises(StaleIndexError, match="vector index"):
        _index(_Store(set(), existing_vectors=5))
