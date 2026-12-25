"""Tests for protecting an existing Qdrant collection."""

from __future__ import annotations

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from agentic_rag.storage.vector_index.qdrant_index import QdrantVectorIndex


def _client_with_collection(size: int) -> QdrantClient:
    client = QdrantClient(":memory:")
    client.create_collection(
        "chunks", vectors_config=VectorParams(size=size, distance=Distance.COSINE)
    )
    return client


def test_an_index_of_another_embedding_model_is_never_deleted():
    client = _client_with_collection(size=4)

    with pytest.raises(RuntimeError, match="QDRANT_COLLECTION_NAME"):
        QdrantVectorIndex(client, "chunks", embedding_dimensions=8)

    assert client.collection_exists("chunks")


def test_a_missing_collection_is_created():
    client = QdrantClient(":memory:")

    assert QdrantVectorIndex(client, "chunks", embedding_dimensions=8).count() == 0
