"""Tests for the live run summary of the API."""

from __future__ import annotations

from unittest.mock import MagicMock

from agentic_rag.api.routers.evaluation_router import get_run_summary
from agentic_rag.storage.postgres.models import PipelineRunRecordRow


def _summary(rows: list[PipelineRunRecordRow]) -> dict:
    session = MagicMock()
    session.execute.return_value.scalars.return_value.all.return_value = rows
    [group] = get_run_summary("run-1", session)["summary"]
    return group


def _row(query_id: str, metrics: dict) -> PipelineRunRecordRow:
    return PipelineRunRecordRow(
        run_id="run-1",
        query_id=query_id,
        dataset="scifact",
        strategy="dense",
        retrieval_latency_seconds=0.5,
        metrics=metrics,
    )


def test_a_dataset_without_gold_answers_has_no_answer_score_instead_of_zero():
    assert _summary([_row("q1", {}), _row("q2", {})])["mean_answer_score"] is None


def test_a_question_with_a_retrieval_and_an_answer_record_is_counted_once():
    group = _summary([_row("q1", {}), _row("q1", {"answer_score": 1.0}), _row("q2", {})])

    assert group["num_queries"] == 2
    assert group["mean_answer_score"] == 1.0
