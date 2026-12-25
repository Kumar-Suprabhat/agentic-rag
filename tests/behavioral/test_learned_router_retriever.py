"""Behavioral tests for `LearnedRouterRetriever` (the agentic learned_router mode).

Uses a stub router, so no trained XGBoost artifact is required, but real search
over a tiny corpus. They pin the control flow: which steps run for which
question, and that the router's order is what comes back.
"""

from __future__ import annotations

from agentic_rag.agent.evidence import Evidence
from agentic_rag.agent.learned_router_retriever import LearnedRouterRetriever
from agentic_rag.domain.retrieval import RetrievalStrategy, ScoredChunk
from tests.support.toy_corpus import build_tools, toy_chunks


class _StubLearnedRouter:
    """Ranks the candidates alphabetically, so the expected order is easy to state."""

    trained_on: frozenset[str] = frozenset()

    def __init__(self) -> None:
        self.evidence: Evidence | None = None

    def rank(self, evidence: Evidence) -> list[ScoredChunk]:
        self.evidence = evidence
        ordered = sorted(evidence.candidates, key=lambda scored: scored.chunk.document_id)
        return [ScoredChunk(scored.chunk, 1.0, rank) for rank, scored in enumerate(ordered)]


def _build() -> tuple[LearnedRouterRetriever, _StubLearnedRouter]:
    router = _StubLearnedRouter()
    return LearnedRouterRetriever(build_tools(toy_chunks()), router), router  # type: ignore[arg-type]


def test_returns_the_routers_order_cut_to_top_k():
    retriever, _ = _build()

    result = retriever.retrieve("news about gold", "q1", top_k=2)

    assert result.strategy == RetrievalStrategy.LEARNED_ROUTER
    assert len(result.ranked_chunks) == 2
    documents = [scored.chunk.document_id for scored in result.ranked_chunks]
    assert documents == sorted(documents)


def test_looks_inside_a_publisher_only_if_the_question_names_one():
    retriever, _ = _build()

    named = retriever.retrieve("What did Polygon say about gold?", "q1", top_k=5)
    unnamed = retriever.retrieve("news about gold", "q2", top_k=5)

    assert any("Looked inside Polygon" in line for line in named.trace)
    assert not any("Looked inside" in line for line in unnamed.trace)


def test_the_router_decides_after_reading_and_following_up():
    retriever, router = _build()

    retriever.retrieve("news about gold", "q1", top_k=5)

    assert router.evidence is not None
    assert router.evidence.read
    assert router.evidence.follow_up


def test_the_trace_explains_every_step():
    retriever, _ = _build()

    trace = " | ".join(retriever.retrieve("Polygon on gold", "q1", top_k=5).trace)

    for step in ("Plan", "Searched", "Looked inside", "Read", "Followed up", "Learned router"):
        assert step in trace
