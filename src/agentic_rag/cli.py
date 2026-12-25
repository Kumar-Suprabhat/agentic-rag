"""Command-line entry point: the composition root for every offline workflow
(build the golden dataset, initialize the DB, index, calibrate, evaluate,
report, serve). Each command wires together already-tested building blocks
from `data/`, `storage/`, `pipelines/`, `evaluation/`, and `agent/`.
"""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from collections.abc import Collection
from pathlib import Path

import typer

from agentic_rag.agent.calibration import calibrate_relevance_thresholds
from agentic_rag.agent.learned_router import artifact_dir_from_settings
from agentic_rag.agent.learned_router_training import (
    collect_training_table,
    cross_validate,
    cross_validate_unseen_datasets,
    fit_and_save,
)
from agentic_rag.config import get_settings
from agentic_rag.data.base_loader import DatasetLoader
from agentic_rag.data.beir_loader import BeirDatasetLoader
from agentic_rag.data.dataset_io import load_dataset_jsonl, save_dataset_jsonl
from agentic_rag.data.golden_dataset_builder import GoldenDatasetBuilder
from agentic_rag.data.multihop_rag_loader import MultiHopRagLoader
from agentic_rag.data.t2_ragbench_loader import T2RagBenchLoader
from agentic_rag.domain.document import DatasetSource
from agentic_rag.domain.query import Query
from agentic_rag.domain.retrieval import RetrievalStrategy
from agentic_rag.evaluation.evaluation_runner import EvaluationRunner, new_run_id
from agentic_rag.evaluation.sampling import sample_for_answers, stratified_sample
from agentic_rag.generation.factory import build_judge_client
from agentic_rag.generation.llm_client import LLMClient, NullLLMClient
from agentic_rag.indexing import IndexingService
from agentic_rag.logging_config import configure_logging
from agentic_rag.pipelines.base import RagPipeline
from agentic_rag.pipelines.factory import PipelineFactory
from agentic_rag.reporting import ReportGenerator, render_report_markdown
from agentic_rag.retrieval.cross_encoder_reranker import build_reranker
from agentic_rag.retrieval.embedding_model import build_embedding_model
from agentic_rag.storage.postgres.repository import (
    ChunkRepository,
    DocumentRepository,
    EvaluationRepository,
    QueryRepository,
)
from agentic_rag.storage.postgres.session import (
    build_engine,
    build_session_factory,
    init_db_schema,
    session_scope,
)
from agentic_rag.storage.vector_index.factory import build_vector_index

logger = logging.getLogger(__name__)
app = typer.Typer(help="Agentic RAG comparison project: build data, index, evaluate, serve.")

_ALL_LOADERS: dict[DatasetSource, DatasetLoader] = {
    DatasetSource.SCIFACT: BeirDatasetLoader("scifact", DatasetSource.SCIFACT),
    DatasetSource.NFCORPUS: BeirDatasetLoader("nfcorpus", DatasetSource.NFCORPUS),
    DatasetSource.FIQA: BeirDatasetLoader("fiqa", DatasetSource.FIQA),
    DatasetSource.MULTIHOP_RAG: MultiHopRagLoader(),
    DatasetSource.T2_RAGBENCH: T2RagBenchLoader(),
}

_CHEAP_STRATEGIES = (
    RetrievalStrategy.SPARSE_BM25,
    RetrievalStrategy.DENSE,
    RetrievalStrategy.HYBRID_RRF,
)


@app.command("build-dataset")
def build_dataset(
    output_dir: Path = typer.Option(None, help="Defaults to <data_dir>/golden."),
) -> None:
    """Download BEIR + MultiHop-RAG + T2-RAGBench and freeze them into one golden dataset."""
    settings = get_settings()
    configure_logging(settings.log_level)
    target_dir = output_dir or (settings.data_dir / "golden")

    builder = GoldenDatasetBuilder(_ALL_LOADERS, random_seed=settings.random_seed)
    dataset = builder.build()
    save_dataset_jsonl(dataset, target_dir)
    typer.echo(
        f"Wrote golden dataset to {target_dir}: {len(dataset.documents)} docs, "
        f"{len(dataset.queries)} queries, {len(dataset.judgments)} qrels"
    )


@app.command("init-db")
def init_db() -> None:
    """Create every Postgres table if it doesn't already exist (idempotent)."""
    settings = get_settings()
    configure_logging(settings.log_level)
    init_db_schema(build_engine(settings))
    typer.echo("Postgres schema ready.")


@app.command("index")
def index_golden_dataset(golden_dir: Path = typer.Option(None)) -> None:
    """Persist the golden dataset to Postgres and populate the dense vector index."""
    settings = get_settings()
    configure_logging(settings.log_level)
    dataset = load_dataset_jsonl(golden_dir or (settings.data_dir / "golden"))

    engine = build_engine(settings)
    init_db_schema(engine)
    session_factory = build_session_factory(engine)
    embedding_model = build_embedding_model(
        settings.embedding_model_name, settings.remote_embedding_url
    )

    with session_scope(session_factory) as session:
        vector_index = build_vector_index(settings, embedding_model, session)
        indexing_service = IndexingService(
            DocumentRepository(session),
            ChunkRepository(session),
            QueryRepository(session),
            embedding_model,
            vector_index,
        )
        num_chunks = indexing_service.index_dataset(dataset)
    typer.echo(f"Indexed {num_chunks} chunks.")


@app.command("calibrate")
def calibrate(
    golden_dir: Path = typer.Option(None),
    sample_size: int = typer.Option(300, help="Number of queries sampled per score distribution."),
) -> None:
    """Calibrate the agentic pipeline's relevance-grading thresholds on training questions."""
    settings = get_settings()
    configure_logging(settings.log_level)
    dataset = load_dataset_jsonl(golden_dir or (settings.data_dir / "golden"))

    reranker = build_reranker(settings.cross_encoder_model_name, settings.remote_rerank_url)
    thresholds = calibrate_relevance_thresholds(
        dataset, reranker, sample_size, settings.random_seed
    )
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    thresholds_path = settings.artifacts_dir / "agentic_thresholds.json"
    thresholds_path.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    typer.echo(f"Wrote calibrated thresholds to {thresholds_path}: {thresholds}")


@app.command("evaluate")
def evaluate(
    golden_dir: Path = typer.Option(None),
    top_k: int = typer.Option(
        10, help="Retrieval cutoff used for both ranking metrics and context size."
    ),
    rerank_sample_size: int = typer.Option(
        0,
        help=(
            "The hybrid_reranked and agentic_corrective pipelines read 30-50 documents per "
            "query with a cross-encoder, which takes about a second on a laptop CPU. By default "
            "they still run over the FULL query set, like the cheap pipelines. Pass a number to "
            "run them on a stratified subsample of this size (by dataset) for a quick look."
        ),
    ),
    generation_sample_size: int = typer.Option(
        150,
        help=(
            "Every written answer costs money, so all five pipelines answer the same smaller "
            "sample: this many questions per dataset with gold answers, two thirds as many "
            "unanswerable ones, and a third as many per dataset that only the judge can score."
        ),
    ),
    generation_only: bool = typer.Option(
        False,
        "--generation-only",
        help=(
            "Skip Tiers 1 and 2 (retrieval-only passes) and run only Tier 3 "
            "(retrieve+generate). Use this when only the LLM backend changed and "
            "retrieval scores from a previous run are still valid."
        ),
    ),
    retrieval_only: bool = typer.Option(
        False,
        "--retrieval-only",
        help=(
            "Run all RETRIEVAL tiers (Tier 1 cheap pipelines + Tier 2 reranked/agentic) and "
            "skip the generation Tier 3, so no LLM is used."
        ),
    ),
    append_to: str = typer.Option(
        "",
        "--append-to",
        help=(
            "Resume an existing run instead of starting a new one. Reuses the given run_id, "
            "skips any (pipeline, query) pair already recorded under it, and processes only "
            "the missing ones. Lets a long full-corpus eval be split across multiple background "
            "chunks without redoing work on restart. The run_id must already exist."
        ),
    ),
    only_strategy: str = typer.Option(
        "",
        "--only-strategy",
        help=(
            "Run only one of the five pipelines (e.g. 'agentic_corrective'). Use when only one "
            "pipeline's code changed and the other four would produce identical results to a "
            "previous run - avoids wasting hours re-running untouched pipelines. The excluded "
            "pipelines are still built (shared infra) but not evaluated."
        ),
    ),
) -> None:
    """Run all five pipelines over the golden dataset and persist results.

    Three-tier evaluation, all under one run id (see README, "Experimental design"):
      1. sparse_bm25/dense/hybrid_rrf: retrieval metrics over every query, no LLM call.
      2. hybrid_reranked/agentic_corrective: the same over every query, or over a stratified
         subsample with --rerank-sample-size (the cross-encoder is the slow part), no LLM call.
      3. All five pipelines: full retrieve+generate over a much smaller stratified
         subsample, to get answer-quality and abstention metrics without paying for an
         LLM call on every one of the thousands of queries in tiers 1-2.

    Pass --generation-only to skip Tiers 1 and 2 (e.g. when only the LLM backend changed).
    """
    settings = get_settings()
    configure_logging(settings.log_level)
    dataset = load_dataset_jsonl(golden_dir or (settings.data_dir / "golden"))

    engine = build_engine(settings)
    session_factory = build_session_factory(engine)
    run_id = append_to or new_run_id()

    with session_scope(session_factory) as session:
        chunk_repository = ChunkRepository(session)
        factory = PipelineFactory(settings, chunk_repository, session)
        if not retrieval_only:
            reject_missing_writer(factory.llm_client, settings.llm_backend)
        vector_index = factory.build_vector_index()
        pipelines = factory.build_all_pipelines(chunk_repository.list_all(), vector_index)
        reject_seen_questions(dataset.queries, factory.trained_on)

        query_repository = QueryRepository(session)
        evaluation_repository = EvaluationRepository(session)
        runner = EvaluationRunner(
            evaluation_repository,
            query_repository.judgments_by_query(),
            run_top_k=top_k,
            judge_llm_client=None if retrieval_only else build_judge_client(settings),
            document_texts={d.document_id: f"{d.title}\n{d.text}" for d in dataset.documents},
        )

        skip_keys: set[tuple[str, str]] = set()
        answered_keys: set[tuple[str, str]] = set()
        if append_to:
            if not evaluation_repository.run_exists(append_to):
                raise typer.BadParameter(f"--append-to run_id '{append_to}' does not exist.")
            skip_keys = evaluation_repository.completed_keys(append_to)
            answered_keys = evaluation_repository.answered_keys(append_to)
            typer.echo(
                f"Resuming run {append_to}: {len(skip_keys)} (pipeline, query) pairs already "
                f"recorded will be skipped ({len(answered_keys)} of them have an answer)."
            )

        if only_strategy:
            try:
                only = RetrievalStrategy(only_strategy)
            except ValueError:
                allowed = ", ".join(s.value for s in RetrievalStrategy)
                raise typer.BadParameter(
                    f"--only-strategy '{only_strategy}' is not a valid strategy. "
                    f"Choose one of: {allowed}"
                ) from None
            if only not in pipelines:
                raise typer.BadParameter(
                    f"'{only.value}' is not available. Run `agentic-rag train-router` first."
                )
            pipelines = {only: pipelines[only]}
            typer.echo(f"--only-strategy: evaluating ONLY {only.value}")
        else:
            # Default evaluation runs only the five top-level pipelines. The
            # agentic sub-strategy LEARNED_ROUTER shares its retriever with the
            # agentic pipeline's learned_router mode, so including it by default
            # would repeat hours of work and write identical rows under two
            # names. Pass `--only-strategy learned_router` to record it
            # separately.
            pipelines = {
                s: p for s, p in pipelines.items() if s.is_top_level_pipeline
            }

        cheap_pipelines, expensive_pipelines = split_by_cost(pipelines)
        rerank_subsample = (
            dataset.queries
            if rerank_sample_size == 0
            else stratified_sample(
                dataset.queries,
                max_total=rerank_sample_size,
                group_key=lambda q: q.source.value,
                random_seed=settings.random_seed,
            )
        )
        generation_subsample = sample_for_answers(
            dataset.queries,
            with_gold=generation_sample_size,
            unanswerable=math.ceil(generation_sample_size * 2 / 3),
            without_gold=math.ceil(generation_sample_size / 3),
            random_seed=settings.random_seed,
        )

        if not append_to:
            runner.start(run_id, config_snapshot=_redacted_config(settings))
        reports: list = []

        if generation_only and retrieval_only:
            raise typer.BadParameter(
                "--generation-only and --retrieval-only are mutually exclusive."
            )

        if retrieval_only:
            # All five pipelines on ONE shared query set (no LLM), for a clean,
            # apples-to-apples retrieval comparison including reranked + agentic.
            eval_set = rerank_subsample
            n_pipelines = len(cheap_pipelines) + len(expensive_pipelines)
            typer.echo(
                f"Retrieval-only: {n_pipelines} pipeline(s) on {len(eval_set)} "
                "shared queries (no LLM)"
            )
            reports += runner.run_pass(
                run_id, cheap_pipelines, eval_set, generate_answers=False, skip_keys=skip_keys,
            )
            reports += runner.run_pass(
                run_id, expensive_pipelines, eval_set, generate_answers=False, skip_keys=skip_keys,
            )
        else:
            if not generation_only:
                typer.echo(f"Tier 1 (retrieval-only, full set): {len(dataset.queries)} queries")
                reports += runner.run_pass(
                    run_id, cheap_pipelines, dataset.queries, generate_answers=False,
                    skip_keys=skip_keys,
                )
                typer.echo(
                    f"Tier 2 (retrieval-only, reranked + agentic): {len(rerank_subsample)} queries"
                )
                reports += runner.run_pass(
                    run_id, expensive_pipelines, rerank_subsample, generate_answers=False,
                    skip_keys=skip_keys,
                )
            else:
                typer.echo("Skipping Tiers 1 & 2 (--generation-only).")

            typer.echo(
                f"Tier 3 (retrieve+generate, all 5 pipelines): {len(generation_subsample)} queries"
            )
            reports += runner.run_pass(
                run_id, pipelines, generation_subsample, generate_answers=True,
                skip_keys=answered_keys,
            )
        runner.finish(run_id)

    typer.echo(f"Run {run_id} complete.")
    for report in reports:
        answer_score_display = (
            f"{report.mean_answer_score:.3f}" if report.mean_answer_score is not None else "n/a"
        )
        judge_score_display = (
            f"{report.mean_judge_score:.3f}" if report.mean_judge_score is not None else "n/a"
        )
        typer.echo(
            f"  {report.dataset:15s} {report.strategy.value:20s} "
            f"nDCG@{top_k}={report.retrieval.ndcg_at_k:.3f} "
            f"answer_score={answer_score_display} "
            f"judge_score={judge_score_display}"
        )


@app.command("report")
def report(
    run_id: str,
    output: Path = typer.Option(Path("report/results.md")),
    mode_run: list[str] = typer.Option(
        [],
        help="A run of the agentic pipeline in another AGENTIC_MODE, to compare. Repeatable.",
    ),
    latency_run: str = typer.Option(
        "", help="Take retrieval times from this run, made without other work on the machine."
    ),
) -> None:
    """Write the results tables of a completed `run_id`, as Markdown and (for the charts) JSON."""
    settings = get_settings()
    configure_logging(settings.log_level)
    engine = build_engine(settings)
    session_factory = build_session_factory(engine)

    with session_scope(session_factory) as session:
        generator = ReportGenerator(EvaluationRepository(session), QueryRepository(session))
        results = generator.build(
            run_id, mode_runs=mode_run, latency_run=latency_run or None
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_report_markdown(results), encoding="utf-8")
    output.with_suffix(".json").write_text(json.dumps(results), encoding="utf-8")
    typer.echo(f"Wrote report to {output}")


@app.command("train-router")
def train_router(golden_dir: Path = typer.Option(None)) -> None:
    """Train the learned router on the golden dataset's training questions and save it.

    Runs the agent's searches for each training question (about a second each),
    prints cross-validated scores, then trains the final model on all of them.
    The test questions are never touched.
    """
    settings = get_settings()
    configure_logging(settings.log_level)
    dataset = load_dataset_jsonl(golden_dir or (settings.data_dir / "golden"))
    session_factory = build_session_factory(build_engine(settings))

    with session_scope(session_factory) as session:
        chunk_repository = ChunkRepository(session)
        factory = PipelineFactory(settings, chunk_repository, session)
        tools = factory.build_evidence_tools(
            chunk_repository.list_all(), factory.build_vector_index()
        )
        table = collect_training_table(tools, dataset)

    dataset_of = dict(zip(table.query_ids, table.datasets, strict=True))
    seen = mean_by_dataset(dataset_of, cross_validate(table))
    unseen = mean_by_dataset(dataset_of, cross_validate_unseen_datasets(table))
    typer.echo("nDCG@10 on training questions the model did not see (5-fold), and when the whole")
    typer.echo("dataset was left out of training:")
    for name in seen:
        typer.echo(f"  {name:15s} {seen[name]:.3f}   dataset left out: {unseen[name]:.3f}")

    out_dir = artifact_dir_from_settings(settings)
    summary = fit_and_save(table, out_dir, random_seed=settings.random_seed)
    top_features = ", ".join(f"{n} {g:.0%}" for n, g in list(summary.feature_gain.items())[:5])
    typer.echo(f"Most useful features: {top_features}")
    typer.echo(f"Trained learned router on {summary.num_queries} questions; wrote it to {out_dir}")


def mean_by_dataset(dataset_of: dict[str, str], scores: dict[str, float]) -> dict[str, float]:
    """Average the scores by question id within each dataset, in the order of `dataset_of`."""
    grouped: dict[str, list[float]] = defaultdict(list)
    for query_id, dataset in dataset_of.items():
        grouped[dataset].append(scores[query_id])
    return {dataset: sum(values) / len(values) for dataset, values in grouped.items()}


def reject_seen_questions(queries: list[Query], trained_on: Collection[str]) -> None:
    """Stop an evaluation that would measure the learned router on its own training questions."""
    seen = [query.query_id for query in queries if query.query_id in trained_on]
    if seen:
        raise typer.BadParameter(
            f"The learned router was trained on {len(seen)} of the questions in this evaluation "
            f"(e.g. {seen[0]}), so its scores would be too good to be true. "
            "Run `agentic-rag train-router` again."
        )


def reject_missing_writer(writer: LLMClient, backend: str) -> None:
    """Stop before thousands of placeholder answers are recorded and scored."""
    if isinstance(writer, NullLLMClient) and backend.lower() != "null":
        raise typer.BadParameter(
            f"LLM_BACKEND={backend} could not be loaded (see the warning above), "
            "so there is no model to write answers."
        )


def split_by_cost(
    pipelines: dict[RetrievalStrategy, RagPipeline],
) -> tuple[dict[RetrievalStrategy, RagPipeline], dict[RetrievalStrategy, RagPipeline]]:
    """Separate the pipelines that take milliseconds from those that use the cross-encoder."""
    cheap = {
        strategy: pipeline
        for strategy, pipeline in pipelines.items()
        if strategy in _CHEAP_STRATEGIES
    }
    return cheap, {s: p for s, p in pipelines.items() if s not in cheap}


@app.command("serve")
def serve(
    host: str = typer.Option(None),
    port: int = typer.Option(None),
) -> None:
    """Run the FastAPI app with uvicorn."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "agentic_rag.api.main:create_app",
        factory=True,
        host=host or settings.api_host,
        port=port or settings.api_port,
    )


def _redacted_config(settings) -> dict:
    """Build a config snapshot safe to persist: never store API keys/passwords at rest."""
    return {
        "llm_backend": settings.llm_backend,
        "openai_model": settings.openai_model if settings.llm_backend == "openai" else None,
        "judge_model": settings.judge_model,
        "gemma_model": settings.gemma_model if settings.llm_backend == "gemma" else None,
        "local_generation_model": settings.local_generation_model,
        "embedding_model_name": settings.embedding_model_name,
        "cross_encoder_model_name": settings.cross_encoder_model_name,
        "agentic_mode": settings.agentic_mode,
        "vector_backend": settings.vector_backend,
        "random_seed": settings.random_seed,
    }


if __name__ == "__main__":
    app()
