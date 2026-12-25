"""Tests for how reranker scores are turned into a new order."""

from __future__ import annotations

from agentic_rag.domain.document import Chunk, DatasetSource
from agentic_rag.domain.retrieval import ScoredChunk
from agentic_rag.retrieval.cross_encoder_reranker import order_by_score


def _candidate(name: str, bm25: float) -> ScoredChunk:
    chunk = Chunk(name, name, DatasetSource.SCIFACT, name, 0)
    return ScoredChunk(chunk, bm25, 0, {"stage_0": bm25})


def test_candidates_are_sorted_by_the_new_score_and_ranked_from_zero():
    candidates = [_candidate("a", 9.0), _candidate("b", 5.0), _candidate("c", 1.0)]

    ordered = order_by_score(candidates, [-3.0, 4.0, 0.5], top_k=2)

    assert [(c.chunk.chunk_id, c.score, c.rank) for c in ordered] == [("b", 4.0, 0), ("c", 0.5, 1)]


def test_earlier_scores_are_kept_next_to_the_cross_encoder_score():
    ordered = order_by_score([_candidate("a", 9.0)], [2.0], top_k=1)

    assert ordered[0].stage_scores == {"stage_0": 9.0, "cross_encoder": 2.0}
