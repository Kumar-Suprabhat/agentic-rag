"""The learned-router mode of the agentic pipeline, orchestrated as a LangGraph `StateGraph`.

This is the retriever behind `AGENTIC_MODE=learned_router` (the agentic
pipeline's recommended default). The agentic sub-strategy `LEARNED_ROUTER`
(historically "P6") in `RetrievalStrategy` names this same retriever for the
evaluation ledger; both references share this implementation.

    plan -> search -(the question names a source)-> look_up -> read -> follow_up -> decide -> END
                   \\-(it does not)------------------------------^

- plan: find publishers, companies and years in the question.
- search: BM25, dense, and BM25 with added keywords.
- look_up: search again, only inside the documents of each named source.
- read: score the promising documents with the cross-encoder.
- follow_up: search for more documents like the best ones just read.
- decide: the trained XGBoost router puts everything found in one order.
"""

from __future__ import annotations

import time
from typing import TypedDict

from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agentic_rag.agent.evidence import Evidence, EvidenceTools
from agentic_rag.agent.learned_router import LearnedRouter
from agentic_rag.agent.question_planner import SearchPlan
from agentic_rag.domain.retrieval import RetrievalResult, RetrievalStrategy, ScoredChunk
from agentic_rag.retrieval.base import Retriever


class _RouterState(TypedDict, total=False):
    """LangGraph state threaded through every node of the graph."""

    question: str
    plan: SearchPlan
    evidence: Evidence
    ranked: list[ScoredChunk]
    trace: list[str]


class LearnedRouterRetriever(Retriever):
    """Plans, searches, reads, follows up, and lets a trained XGBoost model decide the order."""

    def __init__(self, tools: EvidenceTools, learned_router: LearnedRouter) -> None:
        self._tools = tools
        self._learned_router = learned_router
        self._graph: CompiledStateGraph = self._build_graph()

    def retrieve(self, query_text: str, query_id: str, top_k: int) -> RetrievalResult:
        start_time = time.perf_counter()
        final_state = self._graph.invoke({"question": query_text, "trace": []})
        return RetrievalResult(
            query_id=query_id,
            strategy=RetrievalStrategy.LEARNED_ROUTER,
            ranked_chunks=final_state["ranked"][:top_k],
            latency_seconds=time.perf_counter() - start_time,
            trace=final_state["trace"],
        )

    def _build_graph(self) -> CompiledStateGraph:
        graph: StateGraph = StateGraph(_RouterState)
        graph.add_node("make_plan", self._plan_node)
        graph.add_node("search", self._search_node)
        graph.add_node("look_up", self._look_up_node)
        graph.add_node("read", self._read_node)
        graph.add_node("follow_up", self._follow_up_node)
        graph.add_node("decide", self._decide_node)

        graph.set_entry_point("make_plan")
        graph.add_edge("make_plan", "search")
        graph.add_conditional_edges(
            "search", self._route_after_search, {"look_up": "look_up", "read": "read"}
        )
        graph.add_edge("look_up", "read")
        graph.add_edge("read", "follow_up")
        graph.add_edge("follow_up", "decide")
        graph.add_edge("decide", END)
        return graph.compile()

    def _plan_node(self, state: _RouterState) -> _RouterState:
        plan = self._tools.plan(state["question"])
        sources = ", ".join(dict.fromkeys(lookup.entity for lookup in plan.lookups))
        return {
            "plan": plan,
            "trace": [*state["trace"], f"Plan: search everywhere; sources named: {sources or '-'}"],
        }

    def _search_node(self, state: _RouterState) -> _RouterState:
        evidence = self._tools.search(state["plan"])
        summary = (
            f"Searched: {len(evidence.keyword)} by keyword, {len(evidence.semantic)} by meaning, "
            f"{len(evidence.expanded)} with added keywords"
        )
        return {"evidence": evidence, "trace": [*state["trace"], summary]}

    @staticmethod
    def _route_after_search(state: _RouterState) -> str:
        """Conditional-edge path function: only look inside sources the question names."""
        return "look_up" if state["plan"].lookups else "read"

    def _look_up_node(self, state: _RouterState) -> _RouterState:
        evidence = state["evidence"]
        self._tools.look_up(evidence)
        steps = [
            f"Looked inside {lookup.entity}: {len(found)} documents for '{lookup.query[:60]}'"
            for lookup, found in zip(evidence.plan.lookups, evidence.lookups, strict=True)
        ]
        return {"evidence": evidence, "trace": [*state["trace"], *steps]}

    def _read_node(self, state: _RouterState) -> _RouterState:
        evidence = state["evidence"]
        self._tools.read(evidence)
        summary = f"Read {len(evidence.read)} documents with the cross-encoder"
        return {"evidence": evidence, "trace": [*state["trace"], summary]}

    def _follow_up_node(self, state: _RouterState) -> _RouterState:
        evidence = state["evidence"]
        self._tools.follow_up(evidence)
        added = len(evidence.candidates) - len(evidence.read)
        summary = f"Followed up on the best documents: {added} new candidates"
        return {"evidence": evidence, "trace": [*state["trace"], summary]}

    def _decide_node(self, state: _RouterState) -> _RouterState:
        ranked = self._learned_router.rank(state["evidence"])
        summary = f"Learned router ranked {len(ranked)} candidates"
        return {"ranked": ranked, "trace": [*state["trace"], summary]}
