"""Behavioral tests for the `heuristic_router` agentic mode.

Assert that per-query routing goes to the right retriever and that the
abstention path still fires when the chosen pool is confidently irrelevant.
"""

from __future__ import annotations

from agentic_rag.agent.heuristic_query_router import HeuristicQueryRouter
from agentic_rag.agent.relevance_grader import RelevanceGrader
from agentic_rag.agent.router_agentic_retriever import RouterAgenticRetriever
from agentic_rag.domain.document import Chunk, DatasetSource
from agentic_rag.domain.retrieval import RetrievalResult, RetrievalStrategy, ScoredChunk
from agentic_rag.retrieval.base import Retriever


def _scored_chunk(chunk_id: str, score: float) -> ScoredChunk:
    chunk = Chunk(
        chunk_id=chunk_id,
        document_id=chunk_id,
        source=DatasetSource.SCIFACT,
        text=f"text for {chunk_id}",
        position=0,
    )
    return ScoredChunk(chunk=chunk, score=score, rank=0)


class _StubRetriever(Retriever):
    """Returns a fixed, labelled candidate list regardless of query text."""

    def __init__(self, label: str, candidates: list[ScoredChunk]) -> None:
        self._label = label
        self._candidates = candidates
        self.call_count = 0

    def retrieve(self, query_text: str, query_id: str, top_k: int) -> RetrievalResult:
        self.call_count += 1
        return RetrievalResult(
            query_id=query_id,
            strategy=RetrievalStrategy.SPARSE_BM25,  # label irrelevant for this test
            ranked_chunks=self._candidates[:top_k],
            latency_seconds=0.0,
        )


class _StubReranker:
    """Keeps the order, and gives every candidate a fixed cross-encoder score."""

    def __init__(self, score: float = 10.0) -> None:
        self.score = score
        self.call_count = 0

    def rerank(
        self, query_text: str, candidates: list[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]:
        self.call_count += 1
        return [ScoredChunk(c.chunk, self.score, c.rank) for c in candidates[:top_k]]


def _build(
    sparse: Retriever, hybrid: Retriever, reranker: _StubReranker,
    relevant_t: float = 0.0, irrelevant_t: float = -5.0,
) -> RouterAgenticRetriever:
    return RouterAgenticRetriever(
        sparse_retriever=sparse,
        hybrid_retriever=hybrid,
        reranker=reranker,  # type: ignore[arg-type]  # duck-typed test double
        query_router=HeuristicQueryRouter(),
        relevance_grader=RelevanceGrader(relevant_t, irrelevant_t),
    )


def test_identifier_heavy_query_keeps_the_bm25_order():
    """A query with numbers/years/entities should hit the sparse retriever, in its own order."""
    good = [_scored_chunk("c1", 10.0), _scored_chunk("c2", 9.0)]
    sparse = _StubRetriever("sparse", good)
    hybrid = _StubRetriever("hybrid", [])

    result = _build(sparse, hybrid, _StubReranker()).retrieve("Apple revenue 2024 $100B", "q1", 5)

    assert sparse.call_count == 1
    assert hybrid.call_count == 0
    assert any("BM25" in line for line in result.trace)
    ranked = [(c.chunk.chunk_id, c.score) for c in result.ranked_chunks]
    assert ranked == [("c1", 10.0), ("c2", 9.0)]


def test_bm25_results_are_graded_by_the_cross_encoder_not_by_their_bm25_score():
    """BM25 scores are always positive, so comparing them with cross-encoder thresholds
    would call every BM25 result relevant and never abstain."""
    sparse = _StubRetriever("sparse", [_scored_chunk("c1", 25.0)])
    hybrid = _StubRetriever("hybrid", [])

    result = _build(sparse, hybrid, _StubReranker(score=-10.0)).retrieve("Apple 2024", "q1", 5)

    assert result.ranked_chunks == []
    assert any("ABSTAIN" in line for line in result.trace)


def test_semantic_query_routes_to_hybrid_plus_rerank():
    """A natural-language why/how question goes through the hybrid pool + rerank.

    Hybrid (RRF) dominates dense on every dataset where the reranker helps,
    so there is no reason to feed the reranker a strictly weaker pool.
    """
    good = [_scored_chunk("c1", 10.0)]
    sparse = _StubRetriever("sparse", [])
    hybrid = _StubRetriever("hybrid", good)
    reranker = _StubReranker()

    agent = _build(sparse, hybrid, reranker)
    result = agent.retrieve("why does inflation hurt my savings", "q1", top_k=5)

    assert hybrid.call_count == 1
    assert sparse.call_count == 0
    assert reranker.call_count == 1, "semantic route should rerank"
    assert any("Semantic" in line for line in result.trace), (
        "trace should still label the routing decision as 'Semantic'"
    )


def test_hybrid_fallback_routes_to_hybrid_plus_rerank():
    """A short declarative query with no identifier or semantic signal falls back to hybrid."""
    good = [_scored_chunk("c1", 10.0)]
    sparse = _StubRetriever("sparse", [])
    hybrid = _StubRetriever("hybrid", good)
    reranker = _StubReranker()

    agent = _build(sparse, hybrid, reranker)
    result = agent.retrieve("inflation and interest rates", "q1", top_k=5)

    assert hybrid.call_count == 1
    assert sparse.call_count == 0
    assert reranker.call_count == 1
    assert any("Hybrid" in line for line in result.trace)


def test_abstains_when_the_reranked_pool_is_confidently_irrelevant():
    hybrid = _StubRetriever("hybrid", [_scored_chunk("c1", 1.0)])
    agent = _build(_StubRetriever("sparse", []), hybrid, _StubReranker(score=-10.0))

    result = agent.retrieve("why does inflation hurt my savings", "q1", top_k=5)

    assert result.ranked_chunks == []
    assert any("ABSTAIN" in line for line in result.trace)


def test_proceeds_when_the_pool_is_only_ambiguous():
    """This mode has no retry step, so an uncertain result is returned, not thrown away."""
    hybrid = _StubRetriever("hybrid", [_scored_chunk("c1", 1.0)])
    agent = _build(_StubRetriever("sparse", []), hybrid, _StubReranker(score=-2.0))

    result = agent.retrieve("why does inflation hurt my savings", "q1", top_k=5)

    assert [c.chunk.chunk_id for c in result.ranked_chunks] == ["c1"]
