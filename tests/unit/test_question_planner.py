"""Tests for finding publishers and companies in a question."""

from __future__ import annotations

from agentic_rag.agent.question_planner import QuestionPlanner
from agentic_rag.domain.document import Chunk, DatasetSource


def _chunk(document_id: str, entity: str) -> Chunk:
    return Chunk(
        f"{document_id}::chunk0", document_id, DatasetSource.MULTIHOP_RAG, "text", 0,
        {"entity": entity, "year": "2023"},
    )


_PLANNER = QuestionPlanner(
    [
        _chunk("wired1", "Wired"),
        _chunk("verge1", "The Verge"),
        _chunk("age1", "The Age"),
        _chunk("intel1", "Intel"),
        _chunk("intel2", "INTEL CORP"),
        _chunk("target1", "Target Corp"),
        _chunk("none", ""),
    ]
)


def _entities(question: str) -> list[str]:
    return [lookup.entity for lookup in _PLANNER.plan(question).lookups]


def test_each_named_publisher_gets_its_own_lookup_with_its_own_part_of_the_question():
    plan = _PLANNER.plan("Does the Wired article on chips agree with the Verge article on phones?")

    assert [(lookup.entity, lookup.query) for lookup in plan.lookups] == [
        ("Wired", "Wired article on chips agree with"),
        ("The Verge", "the Verge article on phones?"),
    ]


def test_a_company_is_found_without_its_legal_suffix_and_under_all_its_spellings():
    assert _entities("What was the revenue of Target in 2018?") == ["Target Corp"]
    assert _PLANNER.document_ids_of("Intel") == ["intel1", "intel2"]


def test_an_ordinary_lowercase_word_is_not_mistaken_for_a_company():
    assert _entities("What is a good target price?") == []


def test_a_short_name_keeps_its_article_so_it_is_not_confused_with_a_common_word():
    assert _entities("Did The Age report it?") == ["The Age"]
    assert _entities("Does Age matter?") == []


def test_years_are_extracted_once_each():
    assert _PLANNER.plan("Change from 2017 to 2018 and 2017?").years == ("2017", "2018")


def test_a_question_that_names_nothing_needs_no_lookup():
    assert _PLANNER.plan("why does inflation hurt savings").lookups == ()
