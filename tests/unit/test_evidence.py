"""Tests for the agent's tools: what each one finds, and what gets read."""

from __future__ import annotations

from agentic_rag.agent.evidence import Evidence
from agentic_rag.agent.question_planner import SearchPlan
from agentic_rag.domain.retrieval import ScoredChunk
from tests.support.toy_corpus import WordOverlapReranker, build_tools, make_chunk, toy_chunks


def _documents(scored_chunks: list[ScoredChunk]) -> list[str]:
    return [scored.chunk.document_id for scored in scored_chunks]


def _ranked(*document_ids: str) -> list[ScoredChunk]:
    return [ScoredChunk(make_chunk(d, d), 1.0, rank) for rank, d in enumerate(document_ids)]


def test_a_lookup_searches_only_the_named_publisher():
    tools = build_tools(toy_chunks())

    evidence = tools.gather("What did Polygon say about gold?")

    assert len(evidence.lookups) == 1
    assert _documents(evidence.lookups[0])[0] == "polygon-gold"
    assert all(document.startswith("polygon-") for document in _documents(evidence.lookups[0]))


def test_no_lookup_when_the_question_names_nobody():
    assert build_tools(toy_chunks()).gather("news about chess").lookups == []


def test_every_document_is_read_once():
    reranker = WordOverlapReranker()

    evidence = build_tools(toy_chunks(), reranker).gather("What did Wired say about rain?")

    assert len(reranker.read) == len(set(reranker.read))
    assert set(reranker.read) == set(_documents(evidence.read))


def test_the_follow_up_search_starts_from_the_best_documents_that_were_read():
    # "metal" is not in the question, but it is in the best document. Only the follow-up search
    # can connect the question to the other document about metal.
    chunks = [
        make_chunk("best", "gold metal alloy"),
        make_chunk("related", "metal alloy forging"),
        make_chunk("other", "opera singer voice"),
    ]

    evidence = build_tools(chunks).gather("gold")

    assert _documents(evidence.follow_up)[:2] == ["best", "related"]


def test_candidates_are_everything_found_without_duplicates():
    evidence = Evidence(
        plan=SearchPlan("question"),
        keyword=_ranked("a", "b"),
        semantic=_ranked("b", "c"),
        expanded=_ranked("a", "d"),
        lookups=[_ranked("e")],
        follow_up=_ranked("c", "f"),
    )

    assert set(_documents(evidence.to_read)) == {"a", "b", "c", "d", "e"}
    assert _documents(evidence.candidates) == [*_documents(evidence.to_read), "f"]


def test_a_document_is_represented_by_the_chunk_that_was_ranked_highest():
    weak = ScoredChunk(make_chunk("a", "weak"), 1.0, rank=4)
    strong = ScoredChunk(make_chunk("a", "strong"), 1.0, rank=0)

    evidence = Evidence(
        plan=SearchPlan("question"), keyword=[weak], semantic=[], expanded=[], lookups=[[strong]]
    )

    assert [scored.chunk.text for scored in evidence.to_read] == ["strong"]
