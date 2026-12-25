"""Tests for choosing which test questions get a written answer."""

from __future__ import annotations

from collections import Counter

from agentic_rag.domain.document import DatasetSource
from agentic_rag.domain.query import Query, QueryType
from agentic_rag.evaluation.sampling import sample_for_answers


def _questions(source: DatasetSource, kind: QueryType, count: int, gold: str | None):
    return [Query(f"{source}-{kind}-{i}", source, "q", kind, gold) for i in range(count)]


QUESTIONS = [
    *_questions(DatasetSource.T2_RAGBENCH, QueryType.SIMPLE, 40, "1"),
    *_questions(DatasetSource.MULTIHOP_RAG, QueryType.COMPARISON, 30, "yes"),
    *_questions(DatasetSource.MULTIHOP_RAG, QueryType.NULL, 25, "Insufficient information."),
    *_questions(DatasetSource.SCIFACT, QueryType.SIMPLE, 30, None),
    *_questions(DatasetSource.FIQA, QueryType.SIMPLE, 3, None),
]


def test_each_kind_of_question_gets_its_own_number():
    sample = sample_for_answers(QUESTIONS, with_gold=10, unanswerable=8, without_gold=5)

    counts = Counter((q.source.value, q.query_type.value) for q in sample)
    assert counts == {
        ("t2_ragbench", "simple"): 10,
        ("multihop_rag", "comparison"): 10,
        ("multihop_rag", "null"): 8,
        ("scifact", "simple"): 5,
        ("fiqa", "simple"): 3,
    }


def test_the_same_questions_are_chosen_every_time_and_a_bigger_sample_contains_them():
    small = sample_for_answers(QUESTIONS, with_gold=5, unanswerable=5, without_gold=5)
    large = sample_for_answers(QUESTIONS, with_gold=9, unanswerable=9, without_gold=9)

    assert small == sample_for_answers(QUESTIONS, with_gold=5, unanswerable=5, without_gold=5)
    assert {q.query_id for q in small} <= {q.query_id for q in large}
