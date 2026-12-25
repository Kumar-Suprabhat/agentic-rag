"""Tests for the tables computed from the evaluation ledger."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agentic_rag.reporting import ReportGenerator, render_report_markdown

AGENT, BASELINE = "agentic_corrective", "dense"


def _row(query, strategy, documents, dataset="fiqa", **changes):
    values = {
        "query_id": query,
        "dataset": dataset,
        "strategy": strategy,
        "retrieved_document_ids": documents,
        "retrieval_latency_seconds": 0.5,
        "answer_text": None,
        "abstained": None,
        "generation_latency_seconds": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "metrics": {},
    }
    return SimpleNamespace(**(values | changes))


def _answer(query, strategy, score, *, refused=False, answerable=True, dataset="multihop_rag"):
    return _row(
        query,
        strategy,
        ["right"],
        dataset,
        answer_text="text",
        abstained=refused,
        generation_latency_seconds=1.0,
        prompt_tokens=1_000_000,
        completion_tokens=0,
        metrics={"answer_score": score, "answerable": answerable},
    )


def _report(rows, judgments=None, config=None, other_runs=None, **options):
    runs = {"run1": rows} | (other_runs or {})
    ledger = SimpleNamespace(
        fetch_run_records=runs.__getitem__,
        run_config=lambda run_id: config or {},
    )
    queries = SimpleNamespace(judgments_by_query=lambda: judgments or {})
    return ReportGenerator(ledger, queries).build("run1", **options)


def _retrieval_rows(questions, dataset="fiqa"):
    """The agent always finds the document, the baseline never does."""
    return [
        _row(f"{dataset}-{i}", strategy, documents, dataset)
        for i in range(questions)
        for strategy, documents in ((AGENT, ["right"]), (BASELINE, ["wrong"]))
    ]


def _judgments(rows):
    return {row.query_id: {"right": 1} for row in rows}


def test_retrieval_table_ignores_questions_without_relevant_documents():
    rows = [*_retrieval_rows(3), _row("unanswerable", AGENT, ["wrong"])]

    report = _report(rows, _judgments(_retrieval_rows(3)))

    agent = next(row for row in report["retrieval"] if row["strategy"] == AGENT)
    assert (agent["dataset"], agent["num_queries"], agent["ndcg_at_k"]) == ("fiqa", 3, 1.0)


def test_the_mean_gives_every_dataset_the_same_weight():
    rows = [*_retrieval_rows(6, "fiqa"), *_retrieval_rows(2, "scifact")]
    judgments = _judgments(rows) | {f"scifact-{i}": {"other": 1} for i in range(2)}

    report = _report(rows, judgments)

    assert report["mean_ndcg"] == {AGENT: 0.5, BASELINE: 0.0}


def test_the_comparison_uses_ranking_quality_and_corrects_for_the_number_of_tests():
    rows = [*_retrieval_rows(30, "fiqa"), *_retrieval_rows(30, "scifact")]

    comparisons = _report(rows, _judgments(rows))["retrieval_comparisons"]

    assert [(c["dataset"], c["baseline"], c["n"]) for c in comparisons] == [
        ("fiqa", BASELINE, 30),
        ("scifact", BASELINE, 30),
        ("mean of datasets", BASELINE, 60),
    ]
    assert all(c["mean_difference"] == 1.0 and c["ci_low"] == 1.0 for c in comparisons)
    assert comparisons[0]["p_corrected"] == pytest.approx(3 * comparisons[0]["p_value"])


def test_answers_to_answerable_and_unanswerable_questions_are_counted_apart():
    rows = [
        _answer("a1", AGENT, 1.0),
        _answer("a2", AGENT, 0.0),
        _answer("a3", AGENT, 0.0, refused=True),
        _answer("a4", AGENT, 1.0),
        _answer("u1", AGENT, 1.0, refused=True, answerable=False),
        _answer("u2", AGENT, 0.0, answerable=False),
    ]

    (answers,) = _report(rows)["answers"]

    assert answers["answerable"] == 4
    assert answers["correct"] == 0.5
    assert answers["wrongly_refused"] == 0.25
    assert answers["unanswerable"] == 2
    assert answers["correctly_refused"] == 0.5
    assert answers["judged"] == 0
    assert answers["judge_score"] is None


def test_the_judge_table_says_how_many_answers_were_judged():
    judged = _answer("q1", AGENT, 0.0, dataset="fiqa")
    judged.metrics = {"judge_score": 0.5}
    not_judged = _answer("q2", AGENT, 0.0, dataset="fiqa")
    not_judged.metrics = {}

    (answers,) = _report([judged, not_judged])["answers"]

    assert (answers["judge_score"], answers["judged"], answers["written"]) == (0.5, 1, 2)
    assert answers["correct"] is None


def test_costs_use_the_models_of_the_run_and_include_the_judge():
    row = _answer("q1", AGENT, 0.0, dataset="fiqa")
    row.metrics = {
        "judge_score": 1.0,
        "judge_prompt_tokens": 1_000_000,
        "judge_completion_tokens": 0,
    }
    config = {
        "llm_backend": "openai",
        "openai_model": "gpt-4o-mini",
        "judge_model": "gpt-4.1-mini",
    }

    (cost,) = _report([row], config=config)["cost"]

    assert cost["writer_cost_usd"] == pytest.approx(0.15)
    assert cost["judge_cost_usd"] == pytest.approx(0.40)


def test_the_report_can_be_saved_and_rendered():
    rows = _retrieval_rows(5)
    report = _report(rows, _judgments(rows))

    text = render_report_markdown(json.loads(json.dumps(report)))

    assert "run1" in text
    assert "| fiqa | agentic_corrective | 1.000 |" in text


def test_the_agent_modes_are_compared_on_the_same_questions():
    rows = _retrieval_rows(10)
    worse_mode = [_row(f"fiqa-{i}", AGENT, ["wrong"] if i < 5 else ["right"]) for i in range(10)]

    modes = _report(
        rows,
        _judgments(rows),
        config={"agentic_mode": "learned_router"},
        other_runs={"run2": worse_mode},
        mode_runs=["run2"],
    )["agentic_modes"]

    assert modes["run_ids"] == {"learned_router": "run1", "learned_router (run2)": "run2"}
    assert modes["ndcg"] == [
        {"dataset": "fiqa", "learned_router": 1.0, "learned_router (run2)": 0.5},
        {"dataset": "mean of datasets", "learned_router": 1.0, "learned_router (run2)": 0.5},
    ]
    assert modes["comparisons"][0]["mean_difference"] == 0.5


def test_latency_can_come_from_a_separate_undisturbed_run():
    rows = _retrieval_rows(3)
    quiet = [_row("fiqa-0", AGENT, ["right"], retrieval_latency_seconds=0.1)]

    latency = _report(
        rows, _judgments(rows), other_runs={"quiet": quiet}, latency_run="quiet"
    )["latency"]

    assert latency["run_id"] == "quiet"
    assert latency["strategies"] == [
        {"strategy": AGENT, "questions": 1, "median_s": 0.1, "mean_s": 0.1, "p95_s": 0.1}
    ]


def test_scores_by_question_line_up_between_strategies():
    rows = [
        _row("q2", AGENT, ["right"]),
        _row("q1", AGENT, ["wrong"]),
        _row("q1", BASELINE, ["right"]),
        _row("q2", BASELINE, ["wrong"]),
        _row("q3", BASELINE, ["wrong"]),
    ]

    scores = _report(rows, _judgments(rows))["ndcg_by_question"]

    assert scores == {"fiqa": {AGENT: [0.0, 1.0], BASELINE: [1.0, 0.0]}}
