"""Tests for EvaluationRunner's retrieval-only vs. retrieve+generate passes.

This distinction exists purely for tractability (see README, "Experimental
design"): retrieval metrics never need a generated answer, so the expensive
LLM call must only happen for the smaller subsample passed with
`generate_answers=True`.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from agentic_rag.domain.document import Chunk, DatasetSource
from agentic_rag.domain.evaluation import GenerationResult
from agentic_rag.domain.query import Query, QueryType
from agentic_rag.domain.retrieval import RetrievalResult, RetrievalStrategy, ScoredChunk
from agentic_rag.evaluation.evaluation_runner import EvaluationRunner
from agentic_rag.generation.llm_client import LLMClient, LlmCompletion
from agentic_rag.pipelines.base import RagPipeline
from agentic_rag.storage.postgres.repository import EvaluationRepository


class _FakePipeline(RagPipeline):
    """Records whether `answer` (the generation path) was ever invoked."""

    def __init__(self, answer_text: str = "42", refused: bool = False) -> None:
        self._answer_text = answer_text
        self._refused = refused
        self.generation_call_count = 0
        self.strategy = RetrievalStrategy.SPARSE_BM25

    def answer(self, query_id: str, question: str, top_k: int, dataset: str | None = None):
        self.generation_call_count += 1
        generation_result = GenerationResult(
            query_id=query_id,
            strategy=self.strategy,
            answer_text=self._answer_text,
            abstained=self._refused,
            prompt_tokens=1,
            completion_tokens=1,
            latency_seconds=0.0,
        )
        return self._build_retrieval_result(query_id), generation_result

    def retrieve_only(self, query_id: str, question: str, top_k: int) -> RetrievalResult:
        return self._build_retrieval_result(query_id)

    def _build_retrieval_result(self, query_id: str) -> RetrievalResult:
        chunk = Chunk(
            chunk_id="c1", document_id="d1", source=DatasetSource.SCIFACT, text="x", position=0
        )
        return RetrievalResult(
            query_id=query_id,
            strategy=self.strategy,
            ranked_chunks=[ScoredChunk(chunk=chunk, score=1.0, rank=0)],
            latency_seconds=0.0,
        )


def _query(query_id: str) -> Query:
    return Query(
        query_id=query_id,
        source=DatasetSource.T2_RAGBENCH,
        text="q",
        query_type=QueryType.SIMPLE,
        gold_answer="42",
    )


def test_retrieval_only_pass_never_calls_generation():
    pipeline = _FakePipeline()
    runner = EvaluationRunner(MagicMock(), judgments_by_query={})

    reports = runner.run_pass(
        "run1",
        {RetrievalStrategy.SPARSE_BM25: pipeline},
        [_query("q1"), _query("q2")],
        generate_answers=False,
    )

    assert pipeline.generation_call_count == 0
    assert reports[0].mean_answer_score is None


def test_generation_pass_calls_generation_and_scores_answers():
    pipeline = _FakePipeline()
    runner = EvaluationRunner(MagicMock(), judgments_by_query={})

    reports = runner.run_pass(
        "run1", {RetrievalStrategy.SPARSE_BM25: pipeline}, [_query("q1")], generate_answers=True
    )

    assert pipeline.generation_call_count == 1
    assert reports[0].mean_answer_score == 1.0  # predicted "42" is the gold "42"


class _Judge(LLMClient):
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(self, prompt, system_prompt=None, max_new_tokens=256):
        self.prompts.append(prompt)
        return LlmCompletion("1", prompt_tokens=100, completion_tokens=1)


def _saved_metrics(query: Query, pipeline: _FakePipeline, judge: _Judge) -> dict:
    ledger = MagicMock()
    runner = EvaluationRunner(
        ledger,
        judgments_by_query={"q1": {"d-low": 1, "d-high": 2, "d-no": 0}},
        judge_llm_client=judge,
        document_texts={"d-low": "low text", "d-high": "high text", "d-no": "wrong text"},
    )
    runner.run_pass("run1", {RetrievalStrategy.SPARSE_BM25: pipeline}, [query])
    return ledger.save_record.call_args.args[1].metrics


def test_a_question_without_gold_answer_is_judged_against_its_relevant_documents():
    judge = _Judge()
    query = Query("q1", DatasetSource.NFCORPUS, "q")

    metrics = _saved_metrics(query, _FakePipeline("Milk is fine."), judge)

    assert metrics["judge_score"] == 1.0
    assert "answer_score" not in metrics
    assert judge.prompts[0].index("high text") < judge.prompts[0].index("low text")
    assert "wrong text" not in judge.prompts[0]


def test_refusing_a_question_the_corpus_answers_scores_zero_without_asking_the_judge():
    judge = _Judge()
    query = Query("q1", DatasetSource.NFCORPUS, "q")

    metrics = _saved_metrics(query, _FakePipeline("refusal", refused=True), judge)

    assert metrics["judge_score"] == 0.0
    assert judge.prompts == []


def test_a_question_with_a_gold_answer_is_checked_against_it_and_not_judged():
    judge = _Judge()

    metrics = _saved_metrics(_query("q1"), _FakePipeline("ANSWER: 41"), judge)

    assert metrics == {"answer_score": 0.0, "answerable": True}
    assert judge.prompts == []


def test_refusing_an_unanswerable_question_is_correct():
    query = Query(
        "q1", DatasetSource.MULTIHOP_RAG, "q", QueryType.NULL, "Insufficient information."
    )

    assert _saved_metrics(query, _FakePipeline("refusal", refused=True), _Judge()) == {
        "answer_score": 1.0,
        "answerable": False,
    }


def test_questions_without_any_relevant_document_do_not_lower_the_retrieval_scores():
    runner = EvaluationRunner(MagicMock(), judgments_by_query={"q1": {"d1": 1}})

    reports = runner.run_pass(
        "run1",
        {RetrievalStrategy.SPARSE_BM25: _FakePipeline()},
        [_query("q1"), _query("no-relevant-document")],
        generate_answers=False,
    )

    assert reports[0].retrieval.ndcg_at_k == 1.0
    assert reports[0].retrieval.num_queries == 1


def test_an_interrupted_answer_pass_can_continue_after_a_retrieval_pass():
    ledger = EvaluationRepository(MagicMock())
    rows = [("dense", "q1", None), ("dense", "q2", None), ("dense", "q2", "an answer")]
    ledger._session.execute.return_value.all.return_value = rows

    assert ledger.completed_keys("run1") == {("dense", "q1"), ("dense", "q2")}
    assert ledger.answered_keys("run1") == {("dense", "q2")}


def test_a_resumed_run_does_not_report_a_score_when_nothing_was_left_to_do():
    """Printing nDCG 0.000 would look like a terrible result."""
    runner = EvaluationRunner(MagicMock(), judgments_by_query={})

    reports = runner.run_pass(
        "run1",
        {RetrievalStrategy.SPARSE_BM25: _FakePipeline()},
        [_query("q1")],
        skip_keys={("sparse_bm25", "q1")},
    )

    assert reports == []
