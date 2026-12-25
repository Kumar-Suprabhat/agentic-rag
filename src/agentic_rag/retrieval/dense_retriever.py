"""Dense bi-encoder retriever (P2): semantic-only baseline backed by a `VectorIndex`."""

from __future__ import annotations

import time

import numpy as np

from agentic_rag.domain.document import document_id_of_chunk
from agentic_rag.domain.retrieval import RetrievalResult, RetrievalStrategy, ScoredChunk
from agentic_rag.retrieval.base import Retriever
from agentic_rag.retrieval.embedding_model import EmbeddingModelProtocol
from agentic_rag.storage.postgres.repository import ChunkRepository
from agentic_rag.storage.vector_index.base import VectorIndex, VectorSearchHit

# How many chunks to request per wanted document, since several can share one document.
_CHUNKS_PER_DOCUMENT = 4


class DenseRetriever(Retriever):
    """Encodes the query, ANN-searches a `VectorIndex`, then hydrates full chunks.

    Every search returns distinct documents, each with its best-matching chunk.
    """

    def __init__(
        self,
        embedding_model: EmbeddingModelProtocol,
        vector_index: VectorIndex,
        chunk_repository: ChunkRepository,
    ) -> None:
        self._embedding_model = embedding_model
        self._vector_index = vector_index
        self._chunk_repository = chunk_repository

    def retrieve(self, query_text: str, query_id: str, top_k: int) -> RetrievalResult:
        start_time = time.perf_counter()
        ranked_chunks = self.search(self.embed(query_text), top_k)
        return RetrievalResult(
            query_id=query_id,
            strategy=RetrievalStrategy.DENSE,
            ranked_chunks=ranked_chunks,
            latency_seconds=time.perf_counter() - start_time,
            trace=[f"Dense ANN search returned {len(ranked_chunks)} documents"],
        )

    def embed(self, text: str) -> np.ndarray:
        return self._embedding_model.encode_one(text)

    def vectors_of(self, chunks: list[ScoredChunk]) -> np.ndarray:
        """Return the stored embeddings of `chunks`, one row each."""
        return self._vector_index.get_vectors([scored.chunk.chunk_id for scored in chunks])

    def search(self, query_vector: np.ndarray, depth: int) -> list[ScoredChunk]:
        """Return the closest chunk of each of the `depth` closest documents."""
        hits = self._closest_hit_per_document(query_vector, depth)
        chunks_by_id = {
            chunk.chunk_id: chunk
            for chunk in self._chunk_repository.get_many([hit.chunk_id for hit in hits])
        }
        found = [hit for hit in hits if hit.chunk_id in chunks_by_id]
        return [
            ScoredChunk(chunk=chunks_by_id[hit.chunk_id], score=hit.score, rank=rank)
            for rank, hit in enumerate(found)
        ]

    def _closest_hit_per_document(
        self, query_vector: np.ndarray, depth: int
    ) -> list[VectorSearchHit]:
        limit = depth * _CHUNKS_PER_DOCUMENT
        while True:
            hits = self._vector_index.search(query_vector, top_k=limit)
            closest: dict[str, VectorSearchHit] = {}
            for hit in hits:
                closest.setdefault(document_id_of_chunk(hit.chunk_id), hit)
            if len(closest) >= depth or len(hits) < limit:
                return list(closest.values())[:depth]
            limit *= 4
