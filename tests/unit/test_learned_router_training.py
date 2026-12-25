"""Tests for training the learned router: above all, that it never sees a test question."""

from __future__ import annotations

import pytest

from agentic_rag.agent.learned_router import LearnedRouter
from agentic_rag.agent.learned_router_training import (
    collect_training_table,
    cross_validate,
    fit_and_save,
)
from agentic_rag.data.base_loader import LoadedDataset
from agentic_rag.domain.document import DatasetSource
from agentic_rag.domain.evaluation import RelevanceJudgment
from agentic_rag.domain.query import Query
from tests.support.toy_corpus import TOPICS, build_tools, toy_chunks


def _dataset() -> LoadedDataset:
    """Half of the topics are for training, the others for testing."""

    def questions(topics, prefix):
        queries = [
            Query(
                f"{prefix}-{topic}",
                DatasetSource.MULTIHOP_RAG,
                f"What did Polygon say on {topic}?",
            )
            for topic in topics
        ]
        judgments = [
            RelevanceJudgment(f"{prefix}-{topic}", f"polygon-{topic}", 1) for topic in topics
        ]
        return queries, judgments

    training_queries, training_judgments = questions(TOPICS[:5], "train")
    queries, judgments = questions(TOPICS[5:], "test")
    return LoadedDataset([], queries, judgments, training_queries, training_judgments)


def test_refuses_to_train_on_a_question_that_is_also_a_test_question():
    dataset = _dataset()
    dataset.training_queries.append(dataset.queries[0])
    dataset.training_judgments.append(dataset.judgments[0])

    with pytest.raises(ValueError, match="test question"):
        collect_training_table(build_tools(toy_chunks()), dataset)


def test_only_the_training_questions_are_searched():
    dataset = _dataset()

    table = collect_training_table(build_tools(toy_chunks()), dataset)

    assert table.query_ids == [query.query_id for query in dataset.training_queries]


def test_labels_mark_the_correct_documents():
    table = collect_training_table(build_tools(toy_chunks()), _dataset())

    assert table.labels.sum() == len(table.query_ids)  # one correct document per question
    assert len(table.labels) == sum(table.group_sizes) == len(table.features)


def test_the_saved_model_ranks_the_named_publisher_first_and_remembers_its_questions(tmp_path):
    dataset, tools = _dataset(), build_tools(toy_chunks())

    summary = fit_and_save(collect_training_table(tools, dataset), tmp_path)
    router = LearnedRouter.load(tmp_path)

    assert summary.num_queries == 5
    assert router.trained_on == {query.query_id for query in dataset.training_queries}
    for query in dataset.queries:
        ranked = router.rank(tools.gather(query.text))
        topic = query.query_id.removeprefix("test-")
        assert ranked[0].chunk.document_id == f"polygon-{topic}"
        assert [scored.rank for scored in ranked] == list(range(len(ranked)))


def test_cross_validation_scores_every_question_with_a_model_that_did_not_see_it():
    table = collect_training_table(build_tools(toy_chunks()), _dataset())

    scores = cross_validate(table, folds=5)

    assert set(scores) == set(table.query_ids)
    assert all(0.0 <= score <= 1.0 for score in scores.values())
