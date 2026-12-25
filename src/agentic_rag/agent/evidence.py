"""The learned-router agent's tools, and the evidence they collect for one question.

The agent runs several searches, reads the most promising documents with the
cross-encoder, searches once more for documents like the best ones, and leaves
the final decision to the learned router (`agent/learned_router.py`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from agentic_rag.agent.question_planner import Lookup, QuestionPlanner, SearchPlan
from agentic_rag.domain.retrieval import ScoredChunk
from agentic_rag.retrieval.bm25_retriever import Bm25Retriever
from agentic_rag.retrieval.cross_encoder_reranker import RerankerProtocol
from agentic_rag.retrieval.dense_retriever import DenseRetriever
from agentic_rag.retrieval.fusion import reciprocal_rank_fusion
from agentic_rag.retrieval.hybrid_retriever import SEARCH_DEPTH
from agentic_rag.retrieval.reranked_retriever import RERANK_DEPTH

# How many documents each tool contributes, besides the hybrid candidates.
_LOOKUP_DEPTH = 5
_EXPANSION_DEPTH = 10
_FOLLOW_UP_DEPTH = 20
_FOLLOW_UP_SEEDS = 5


@dataclass(slots=True)
class Evidence:
    """Everything the tools found for one question. Each list holds distinct documents."""

    plan: SearchPlan
    keyword: list[ScoredChunk]
    semantic: list[ScoredChunk]
    expanded: list[ScoredChunk]
    lookups: list[list[ScoredChunk]] = field(default_factory=list)
    read: list[ScoredChunk] = field(default_factory=list)  # with cross-encoder scores, best first
    follow_up: list[ScoredChunk] = field(default_factory=list)
    question_vector: np.ndarray | None = None

    @property
    def fused(self) -> list[ScoredChunk]:
        """Keyword and semantic results merged: the same ranking as the hybrid pipeline."""
        return reciprocal_rank_fusion([self.keyword, self.semantic])

    @property
    def to_read(self) -> list[ScoredChunk]:
        """The documents worth reading with the cross-encoder."""
        found = [*self.fused[:RERANK_DEPTH], *self.expanded[:_EXPANSION_DEPTH]]
        for results in self.lookups:
            found += results[:_LOOKUP_DEPTH]
        return self._best_chunk_of_each_document(found)

    @property
    def candidates(self) -> list[ScoredChunk]:
        """Every document the learned router ranks, including those found after reading."""
        return self._best_chunk_of_each_document(
            [*self.to_read, *self.follow_up[:_FOLLOW_UP_DEPTH]]
        )

    def _best_chunk_of_each_document(self, found: list[ScoredChunk]) -> list[ScoredChunk]:
        """Represent each document by the chunk that any search ranked highest."""
        best: dict[str, ScoredChunk] = {}
        for results in (
            self.keyword,
            self.semantic,
            *self.lookups,
            self.expanded,
            self.follow_up,
        ):
            for scored in results:
                current = best.get(scored.chunk.document_id)
                if current is None or scored.rank < current.rank:
                    best[scored.chunk.document_id] = scored
        return [best[doc] for doc in dict.fromkeys(s.chunk.document_id for s in found)]


class EvidenceTools:
    """The searches and the reading step, built on the same parts as the classic pipelines."""

    def __init__(
        self,
        sparse_retriever: Bm25Retriever,
        dense_retriever: DenseRetriever,
        reranker: RerankerProtocol,
        planner: QuestionPlanner,
    ) -> None:
        self._sparse_retriever = sparse_retriever
        self._dense_retriever = dense_retriever
        self._reranker = reranker
        self._planner = planner

    def gather(self, question: str) -> Evidence:
        """Run every step for one question."""
        evidence = self.search(self.plan(question))
        self.look_up(evidence)
        self.read(evidence)
        self.follow_up(evidence)
        return evidence

    def plan(self, question: str) -> SearchPlan:
        return self._planner.plan(question)

    def search(self, plan: SearchPlan) -> Evidence:
        """Search the whole corpus by keyword, by meaning, and with added keywords."""
        question_vector = self._dense_retriever.embed(plan.question)
        keyword = self._sparse_retriever.search(plan.question, SEARCH_DEPTH)
        return Evidence(
            plan=plan,
            keyword=keyword,
            semantic=self._dense_retriever.search(question_vector, SEARCH_DEPTH),
            expanded=self._sparse_retriever.expanded_search(plan.question, keyword, SEARCH_DEPTH),
            question_vector=question_vector,
        )

    def look_up(self, evidence: Evidence) -> None:
        """Search inside the documents of each publisher or company the question names."""
        evidence.lookups = [
            self._look_up_one(lookup, evidence.plan.question) for lookup in evidence.plan.lookups
        ]

    def _look_up_one(self, lookup: Lookup, question: str) -> list[ScoredChunk]:
        document_ids = self._planner.document_ids_of(lookup.entity)
        whole = self._sparse_retriever.search(question, _LOOKUP_DEPTH * 2, document_ids)
        if lookup.query == question:
            return whole[:_LOOKUP_DEPTH]
        # The question is about several sources: also search for the part about this one.
        part = self._sparse_retriever.search(lookup.query, _LOOKUP_DEPTH * 2, document_ids)
        return reciprocal_rank_fusion([whole, part])[:_LOOKUP_DEPTH]

    def read(self, evidence: Evidence) -> None:
        """Score the promising documents with the cross-encoder."""
        to_read = evidence.to_read
        evidence.read = self._reranker.rerank(evidence.plan.question, to_read, len(to_read))

    def follow_up(self, evidence: Evidence) -> None:
        """Search for more documents like the best ones that were just read.

        Helps when many documents are correct, or when the question is short.
        The new results are not read, so this takes only milliseconds.
        """
        seeds = evidence.read[:_FOLLOW_UP_SEEDS]
        if not seeds or evidence.question_vector is None:
            return
        combined = evidence.question_vector + self._dense_retriever.vectors_of(seeds).mean(axis=0)
        evidence.follow_up = self._dense_retriever.search(
            combined / np.linalg.norm(combined), SEARCH_DEPTH
        )
