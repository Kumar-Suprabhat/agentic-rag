"""Orchestrates a full evaluation run: every pipeline, over every query,
persisted to the Postgres ledger and summarized into per-dataset metrics.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass

from agentic_rag.domain.evaluation import GenerationResult, PipelineRunRecord
from agentic_rag.domain.query import Query, QueryType
from agentic_rag.domain.retrieval import RetrievalStrategy
from agentic_rag.evaluation.generation_metrics import judge_answer, score_answer
from agentic_rag.evaluation.retrieval_metrics import (
    RetrievalMetricsSummary,
    summarize_retrieval_metrics,
)
from agentic_rag.generation.llm_client import LLMClient
from agentic_rag.pipelines.base import RagPipeline
from agentic_rag.storage.postgres.repository import EvaluationRepository

logger = logging.getLogger(__name__)

_RETRIEVAL_CUTOFF_K = 10
_JUDGE_MAX_DOCUMENTS = 3
_JUDGE_MAX_WORDS_PER_DOCUMENT = 300


@dataclass(frozen=True, slots=True)
class DatasetEvaluationReport:
    """Everything computed for one (dataset, strategy) pair in a run."""

    dataset: str
    strategy: RetrievalStrategy
    retrieval: RetrievalMetricsSummary
    mean_answer_score: float | None
    mean_judge_score: float | None
    num_queries: int


class EvaluationRunner:
    """Runs every configured pipeline over every query and aggregates metrics."""

    def __init__(
        self,
        evaluation_repository: EvaluationRepository,
        judgments_by_query: dict[str, dict[str, int]],
        run_top_k: int = _RETRIEVAL_CUTOFF_K,
        judge_llm_client: LLMClient | None = None,
        document_texts: dict[str, str] | None = None,
    ) -> None:
        """
        Args:
            judge_llm_client: scores the answers that have no gold answer. Should not be
                the model that wrote them.
            document_texts: text of the judged documents, which the judge compares with.
        """
        self._evaluation_repository = evaluation_repository
        self._judgments_by_query = judgments_by_query
        self._run_top_k = run_top_k
        self._judge_llm_client = judge_llm_client
        self._document_texts = document_texts or {}

    def run(
        self,
        run_id: str,
        pipelines: dict[RetrievalStrategy, RagPipeline],
        queries: list[Query],
        config_snapshot: dict,
    ) -> list[DatasetEvaluationReport]:
        """Start a new run, execute `pipelines` over `queries`, and finish it.

        For a single-pass evaluation. To run different pipelines over
        different query sets under one run id (see README, "Experimental
        Design" -- full query set for the cheap pipelines, a stratified
        subsample for the rerank/agentic ones), call `start`, `run_pass`
        (possibly more than once), and `finish` directly instead.
        """
        self.start(run_id, config_snapshot)
        reports = self.run_pass(run_id, pipelines, queries)
        self.finish(run_id)
        return reports

    def start(self, run_id: str, config_snapshot: dict) -> None:
        """Create the evaluation run's ledger entry. Call once per run id."""
        self._evaluation_repository.start_run(run_id, config_snapshot)

    def finish(self, run_id: str) -> None:
        """Mark the evaluation run's ledger entry as finished. Call once per run id."""
        self._evaluation_repository.finish_run(run_id)

    def run_pass(
        self,
        run_id: str,
        pipelines: dict[RetrievalStrategy, RagPipeline],
        queries: list[Query],
        generate_answers: bool = True,
        skip_keys: set[tuple[str, str]] | None = None,
    ) -> list[DatasetEvaluationReport]:
        """Execute `pipelines` over `queries` and persist every record.

        Does not start or finish the run; callers doing a multi-pass
        evaluation (different pipelines/queries per pass) call this once per
        pass, between their own `start`/`finish` calls.

        Args:
            generate_answers: if `False`, only retrieval runs -- the LLM is
                never called and generation-quality metrics are omitted from
                the resulting report. Use this for large query sets where
                only Recall/nDCG/MRR/MAP are needed (see README, "Experimental
                design"): retrieval metrics don't require a generated answer.
            skip_keys: set of `(strategy_value, query_id)` pairs already in
                the DB for this run; those pairs are skipped. Used by the
                CLI's resume path (`--append-to`) so a long eval can be split
                across multiple background runs without redoing work.
        """
        skip = skip_keys or set()
        reports = []
        for strategy, pipeline in pipelines.items():
            remaining = [q for q in queries if (strategy.value, q.query_id) not in skip]
            if len(remaining) < len(queries):
                logger.info(
                    "%s: skipping %d already recorded queries",
                    strategy.value, len(queries) - len(remaining),
                )
            for dataset_name, dataset_queries in self._group_by_dataset(remaining).items():
                reports.append(
                    self._run_one_pipeline_on_one_dataset(
                        run_id, strategy, pipeline, dataset_name, dataset_queries, generate_answers
                    )
                )
        return reports

    def _run_one_pipeline_on_one_dataset(
        self,
        run_id: str,
        strategy: RetrievalStrategy,
        pipeline: RagPipeline,
        dataset_name: str,
        queries: list[Query],
        generate_answers: bool,
    ) -> DatasetEvaluationReport:
        retrieved_document_ids_by_query: dict[str, list[str]] = {}
        answer_scores: list[float] = []
        judge_scores: list[float] = []

        for query in queries:
            if generate_answers:
                retrieval_result, generation_result = pipeline.answer(
                    query.query_id, query.text, self._run_top_k, dataset=dataset_name
                )
            else:
                retrieval_result = pipeline.retrieve_only(
                    query.query_id, query.text, self._run_top_k
                )
                generation_result = None

            retrieved_document_ids_by_query[query.query_id] = retrieval_result.top_k_document_ids(
                self._run_top_k
            )

            metrics: dict = {}
            if generation_result is not None:
                metrics = self._score(dataset_name, query, generation_result)
                if "answer_score" in metrics:
                    answer_scores.append(metrics["answer_score"])
                if "judge_score" in metrics:
                    judge_scores.append(metrics["judge_score"])

            self._evaluation_repository.save_record(
                run_id,
                PipelineRunRecord(
                    query_id=query.query_id,
                    dataset=dataset_name,
                    strategy=strategy,
                    retrieval=retrieval_result,
                    generation=generation_result,
                    metrics=metrics,
                ),
                generation_result,
            )

        # When resuming, this covers only the queries of this call; the `report` command
        # reads all of them from the database.
        retrieval_summary = summarize_retrieval_metrics(
            retrieved_document_ids_by_query,
            {q.query_id: self._judgments_by_query.get(q.query_id, {}) for q in queries},
            k=self._run_top_k,
        )
        logger.info("Evaluated %s on %s: %s", strategy.value, dataset_name, retrieval_summary)

        return DatasetEvaluationReport(
            dataset=dataset_name,
            strategy=strategy,
            retrieval=retrieval_summary,
            mean_answer_score=_safe_mean(answer_scores) if answer_scores else None,
            mean_judge_score=_safe_mean(judge_scores) if judge_scores else None,
            num_queries=len(queries),
        )

    def _score(self, dataset: str, query: Query, generation: GenerationResult) -> dict:
        """Compare the answer with the gold answer, or let the judge score it if there is none."""
        answerable = query.query_type != QueryType.NULL
        score = score_answer(
            dataset,
            generation.answer_text,
            refused=generation.abstained,
            gold=query.gold_answer,
            answerable=answerable,
        )
        if score is not None:
            return {"answer_score": score, "answerable": answerable}
        if self._judge_llm_client is None:
            return {}
        if generation.abstained:
            # Every one of these questions has documents that answer it.
            return {"judge_score": 0.0}
        verdict = judge_answer(
            query.text,
            generation.answer_text,
            self._relevant_documents(query.query_id),
            self._judge_llm_client,
        )
        if verdict is None:
            return {}
        return {
            "judge_score": verdict.score,
            "judge_prompt_tokens": verdict.prompt_tokens,
            "judge_completion_tokens": verdict.completion_tokens,
        }

    def _relevant_documents(self, query_id: str) -> list[str]:
        """Return the start of the documents that people judged most relevant."""
        judgments = self._judgments_by_query.get(query_id, {})
        relevant = sorted((d for d in judgments if judgments[d] > 0), key=lambda d: -judgments[d])
        return [
            " ".join(self._document_texts[document_id].split()[:_JUDGE_MAX_WORDS_PER_DOCUMENT])
            for document_id in relevant[:_JUDGE_MAX_DOCUMENTS]
        ]

    @staticmethod
    def _group_by_dataset(queries: list[Query]) -> dict[str, list[Query]]:
        grouped: dict[str, list[Query]] = {}
        for query in queries:
            grouped.setdefault(query.source.value, []).append(query)
        return grouped


def _safe_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def new_run_id() -> str:
    """Generate a fresh, sortable evaluation run id."""
    return f"run-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
