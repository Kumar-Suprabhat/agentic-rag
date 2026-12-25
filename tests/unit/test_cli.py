"""Tests for the command line's own decisions, without a database or models."""

from __future__ import annotations

import pytest
import typer

from agentic_rag.cli import (
    mean_by_dataset,
    reject_missing_writer,
    reject_seen_questions,
    split_by_cost,
)
from agentic_rag.domain.document import DatasetSource
from agentic_rag.domain.query import Query
from agentic_rag.domain.retrieval import RetrievalStrategy
from agentic_rag.generation.llm_client import NullLLMClient

_QUERIES = [Query("q1", DatasetSource.SCIFACT, "one"), Query("q2", DatasetSource.SCIFACT, "two")]


def test_evaluation_stops_if_the_router_was_trained_on_a_test_question():
    with pytest.raises(typer.BadParameter, match="1 of the questions"):
        reject_seen_questions(_QUERIES, trained_on=frozenset({"q2", "other"}))


def test_evaluation_continues_if_the_router_saw_only_other_questions():
    reject_seen_questions(_QUERIES, trained_on=frozenset({"other"}))


def test_no_strategy_is_dropped_when_pipelines_are_split_by_cost():
    # `evaluate --only-strategy learned_router` must not run nothing and report success.
    pipelines = {strategy: object() for strategy in RetrievalStrategy}

    cheap, expensive = split_by_cost(pipelines)  # type: ignore[arg-type]

    assert set(cheap) | set(expensive) == set(RetrievalStrategy)
    assert RetrievalStrategy.LEARNED_ROUTER in expensive


def test_answers_are_not_scored_if_the_configured_writer_could_not_be_loaded():
    with pytest.raises(typer.BadParameter, match="LLM_BACKEND=openai"):
        reject_missing_writer(NullLLMClient(), "openai")


def test_the_placeholder_writer_can_be_chosen_on_purpose():
    reject_missing_writer(NullLLMClient(), "null")


def test_cross_validation_scores_are_averaged_per_dataset_in_any_order():
    dataset_of = {"a1": "a", "a2": "a", "b1": "b"}

    assert mean_by_dataset(dataset_of, {"b1": 0.2, "a2": 1.0, "a1": 0.0}) == {"a": 0.5, "b": 0.2}
