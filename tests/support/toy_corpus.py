"""A tiny corpus with working in-memory search, for testing the agent end to end."""

from __future__ import annotations

import numpy as np

from agentic_rag.agent.evidence import EvidenceTools
from agentic_rag.agent.question_planner import QuestionPlanner
from agentic_rag.domain.document import Chunk, DatasetSource
from agentic_rag.domain.retrieval import ScoredChunk
from agentic_rag.retrieval.bm25_retriever import Bm25Retriever, tokenize
from agentic_rag.retrieval.cross_encoder_reranker import order_by_score
from agentic_rag.retrieval.dense_retriever import DenseRetriever
from agentic_rag.storage.vector_index.base import VectorIndex, VectorSearchHit

TOPICS = ("gold", "rain", "chess", "bread", "opera", "tides", "bees", "paint")


def make_chunk(document_id: str, text: str, entity: str = "", year: str = "") -> Chunk:
    return Chunk(
        f"{document_id}::chunk0",
        document_id,
        DatasetSource.MULTIHOP_RAG,
        text,
        0,
        {"entity": entity, "year": year},
    )


def toy_chunks() -> list[Chunk]:
    """Eight topics, each covered by three publishers."""
    return [
        make_chunk(
            f"{publisher.lower()}-{topic}", f"{publisher} story about {topic} news", publisher
        )
        for topic in TOPICS
        for publisher in ("Wired", "Polygon", "Mashable")
    ]


class WordEmbedder:
    """Embeds a text as the set of its words, so equal words mean close vectors."""

    dimensions = 64

    def encode(self, texts, batch_size=1, show_progress=False):
        vectors = np.full((len(texts), self.dimensions), 1e-3, np.float32)
        for row, text in enumerate(texts):
            for word in tokenize(text):
                vectors[row, sum(map(ord, word)) % self.dimensions] += 1.0
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def encode_one(self, text):
        return self.encode([text])[0]


class InMemoryIndex(VectorIndex):
    def __init__(self, chunks: list[Chunk], embedder: WordEmbedder) -> None:
        self._ids = [chunk.chunk_id for chunk in chunks]
        self._vectors = embedder.encode([chunk.text for chunk in chunks])

    def upsert(self, chunk_ids, embeddings) -> None:
        raise NotImplementedError

    def search(self, query_embedding, top_k):
        scores = self._vectors @ query_embedding
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [VectorSearchHit(self._ids[i], float(scores[i])) for i in order]

    def get_vectors(self, chunk_ids):
        return self._vectors[[self._ids.index(chunk_id) for chunk_id in chunk_ids]]

    def count(self) -> int:
        return len(self._ids)


class ChunkStore:
    """Stands in for `ChunkRepository`."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = {chunk.chunk_id: chunk for chunk in chunks}

    def get_many(self, chunk_ids: list[str]) -> list[Chunk]:
        return [self._chunks[chunk_id] for chunk_id in chunk_ids]


class WordOverlapReranker:
    """Scores a passage by how many of the question's words it contains."""

    def __init__(self) -> None:
        self.read: list[str] = []

    def rerank(
        self, query_text: str, candidates: list[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]:
        question = set(tokenize(query_text))
        self.read += [candidate.chunk.document_id for candidate in candidates]
        scores = [float(len(question & set(tokenize(c.chunk.text)))) for c in candidates]
        return order_by_score(candidates, scores, top_k)


def build_tools(chunks: list[Chunk], reranker: WordOverlapReranker | None = None) -> EvidenceTools:
    embedder = WordEmbedder()
    dense = DenseRetriever(embedder, InMemoryIndex(chunks, embedder), ChunkStore(chunks))  # type: ignore[arg-type]
    return EvidenceTools(
        Bm25Retriever(chunks), dense, reranker or WordOverlapReranker(), QuestionPlanner(chunks)
    )
