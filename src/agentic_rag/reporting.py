"""Computes the final results tables from a persisted evaluation run.

Reads directly from the Postgres ledger (`PipelineRunRecordRow`) rather than
re-running any pipeline, so the report can be regenerated cheaply at any time.
The same numbers are written as Markdown (`report/results.md`, to read) and as
JSON (`report/results.json`, which `report/figures/make_figures.py` draws).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from statistics import mean, median, quantiles

from agentic_rag.evaluation.cost_tracking import cost_in_usd
from agentic_rag.evaluation.retrieval_metrics import ndcg_at_k, summarize_retrieval_metrics
from agentic_rag.evaluation.statistics import (
    BootstrapComparison,
    bonferroni_correct,
    compare_mean_of_groups,
)
from agentic_rag.storage.postgres.models import PipelineRunRecordRow
from agentic_rag.storage.postgres.repository import EvaluationRepository, QueryRepository

_AGENT = "agentic_corrective"
_BASELINES = ("sparse_bm25", "dense", "hybrid_rrf", "hybrid_reranked")
_MEAN_OF_DATASETS = "mean of datasets"

# {(dataset, strategy): {query_id: score}}
_Scores = dict[tuple[str, str], dict[str, float]]
_Groups = dict[tuple[str, str], list[PipelineRunRecordRow]]


class ReportGenerator:
    """Recomputes retrieval metrics and pipeline comparisons from a run's ledger rows."""

    def __init__(
        self, evaluation_repository: EvaluationRepository, query_repository: QueryRepository
    ) -> None:
        self._evaluation_repository = evaluation_repository
        self._query_repository = query_repository

    def build(
        self,
        run_id: str,
        *,
        mode_runs: Sequence[str] = (),
        latency_run: str | None = None,
        k: int = 10,
    ) -> dict:
        """Return every table of the report, as plain lists and dicts.

        Args:
            mode_runs: runs of the agentic pipeline in its other modes, to compare with.
            latency_run: a run without other work on the machine; `run_id` if not given.
        """
        judgments = self._query_repository.judgments_by_query()
        rows = self._evaluation_repository.fetch_run_records(run_id)
        groups = _group(rows)
        ndcg = _ndcg(groups, judgments, k)
        latency_rows = (
            self._evaluation_repository.fetch_run_records(latency_run) if latency_run else rows
        )
        report = {
            "run_id": run_id,
            "retrieval": _retrieval_table(groups, judgments, k),
            "mean_ndcg": _mean_of_datasets(ndcg),
            "retrieval_comparisons": _compare(ndcg, _AGENT, _BASELINES),
            "answers": _answer_table(groups),
            "answer_comparisons": _compare(_metric(groups, "answer_score"), _AGENT, _BASELINES),
            "judge_comparisons": _compare(_metric(groups, "judge_score"), _AGENT, _BASELINES),
            "cost": _cost_table(groups, self._evaluation_repository.run_config(run_id)),
            "latency": {
                "run_id": latency_run or run_id,
                "strategies": _latency_table(latency_rows),
            },
            "ndcg_by_question": _by_question(ndcg),
        }
        if mode_runs:
            report["agentic_modes"] = self._compare_modes([run_id, *mode_runs], judgments, k)
        return report

    def _compare_modes(self, run_ids: list[str], judgments: dict, k: int) -> dict:
        """Put the agentic pipeline's nDCG from several runs side by side, first run first."""
        names: dict[str, str] = {}
        scores: _Scores = {}
        for run_id in run_ids:
            name = self._evaluation_repository.run_config(run_id).get("agentic_mode", run_id)
            if name in names:
                name = f"{name} ({run_id})"
            names[name] = run_id
            groups = _group(self._evaluation_repository.fetch_run_records(run_id))
            for (dataset, strategy), by_query in _ndcg(groups, judgments, k).items():
                if strategy == _AGENT:
                    scores[(dataset, name)] = by_query

        table: list[dict] = [
            {"dataset": dataset, **{n: _mean(scores[(dataset, n)].values()) for n in names}}
            for dataset in sorted({dataset for dataset, _ in scores})
        ]
        table.append({"dataset": _MEAN_OF_DATASETS, **_mean_of_datasets(scores)})
        first, *others = names
        return {
            "run_ids": names,
            "ndcg": table,
            "comparisons": _compare(scores, first, others),
        }


def _group(rows: Iterable[PipelineRunRecordRow]) -> _Groups:
    groups: _Groups = defaultdict(list)
    for row in rows:
        groups[(row.dataset, row.strategy)].append(row)
    return dict(sorted(groups.items()))


def _ndcg(groups: _Groups, judgments: dict[str, dict[str, int]], k: int) -> _Scores:
    """nDCG of every question that has a relevant document."""
    return {
        key: {
            row.query_id: ndcg_at_k(row.retrieved_document_ids, judgments[row.query_id], k)
            for row in group
            if any(judgments.get(row.query_id, {}).values())
        }
        for key, group in groups.items()
    }


def _metric(groups: _Groups, name: str) -> _Scores:
    """Scores by question. Rows without this metric (retrieval only) are left out, not zero."""
    return {
        key: {row.query_id: row.metrics[name] for row in group if name in row.metrics}
        for key, group in groups.items()
    }


def _by_question(scores: _Scores) -> dict[str, dict[str, list[float]]]:
    """Per dataset, one list per strategy. The same position is the same question in each."""
    table: dict[str, dict[str, list[float]]] = {}
    for dataset in sorted({dataset for dataset, _ in scores}):
        by_strategy = {s: by_query for (d, s), by_query in scores.items() if d == dataset}
        shared = sorted(set.intersection(*(set(by_query) for by_query in by_strategy.values())))
        table[dataset] = {
            strategy: [round(by_query[q], 4) for q in shared]
            for strategy, by_query in by_strategy.items()
        }
    return table


def _retrieval_table(groups: _Groups, judgments_by_query: dict, k: int) -> list[dict]:
    table = []
    for (dataset, strategy), group in groups.items():
        summary = summarize_retrieval_metrics(
            {row.query_id: row.retrieved_document_ids for row in group},
            {row.query_id: judgments_by_query.get(row.query_id, {}) for row in group},
            k,
        )
        if summary.num_queries:
            table.append(
                {
                    "dataset": dataset,
                    "strategy": strategy,
                    "ndcg_at_k": summary.ndcg_at_k,
                    "recall_at_k": summary.recall_at_k,
                    "mrr_at_k": summary.mrr_at_k,
                    "map_at_k": summary.map_at_k,
                    "num_queries": summary.num_queries,
                }
            )
    return table


def _mean_of_datasets(scores: _Scores) -> dict[str, float]:
    """The headline number: every dataset has the same weight, whatever its size."""
    means = defaultdict(list)
    for (_, strategy), by_query in scores.items():
        if by_query:
            means[strategy].append(sum(by_query.values()) / len(by_query))
    return {strategy: sum(values) / len(values) for strategy, values in means.items()}


def _compare(scores: _Scores, candidate: str, baselines: Sequence[str]) -> list[dict]:
    """Paired bootstrap of `candidate` against each baseline.

    One comparison per dataset, and one over the mean of the datasets. The
    corrected p-value accounts for the number of comparisons in the table.
    """
    comparisons = []
    datasets = sorted({dataset for dataset, _ in scores})
    pairs: dict[str, list[tuple[list[float], list[float]]]] = defaultdict(list)
    for dataset in datasets:
        for baseline in baselines:
            ours = scores.get((dataset, candidate), {})
            other = scores.get((dataset, baseline), {})
            shared = sorted(ours.keys() & other.keys())
            if shared:
                pair = [ours[q] for q in shared], [other[q] for q in shared]
                pairs[baseline].append(pair)
                comparisons.append(_comparison(dataset, baseline, [pair]))
    comparisons += [
        _comparison(_MEAN_OF_DATASETS, baseline, groups)
        for baseline, groups in pairs.items()
        if len(groups) > 1
    ]
    corrected = bonferroni_correct([row["p_value"] for row in comparisons])
    return [row | {"p_corrected": p} for row, p in zip(comparisons, corrected, strict=True)]


def _comparison(dataset: str, baseline: str, groups: list) -> dict:
    result: BootstrapComparison = compare_mean_of_groups(groups)
    return {
        "dataset": dataset,
        "baseline": baseline,
        "n": sum(len(ours) for ours, _ in groups),
        "mean_difference": result.mean_difference,
        "ci_low": result.confidence_interval_low,
        "ci_high": result.confidence_interval_high,
        "p_value": result.p_value,
    }


def _answer_table(groups: _Groups) -> list[dict]:
    """Answerable and unanswerable questions side by side.

    Refusing everything would look perfect on the unanswerable questions alone,
    and never refusing would look better than it is on the answerable ones.
    """
    table = []
    for (dataset, strategy), group in groups.items():
        written = [row for row in group if row.answer_text is not None]
        if not written:
            continue
        scored = [row for row in written if "answer_score" in row.metrics]
        answerable = [row for row in scored if row.metrics["answerable"]]
        unanswerable = [row for row in scored if not row.metrics["answerable"]]
        judge_scores = [r.metrics["judge_score"] for r in written if "judge_score" in r.metrics]
        table.append(
            {
                "dataset": dataset,
                "strategy": strategy,
                "written": len(written),
                "answerable": len(answerable),
                "correct": _mean(row.metrics["answer_score"] for row in answerable),
                "wrongly_refused": _mean(bool(row.abstained) for row in answerable),
                "unanswerable": len(unanswerable),
                "correctly_refused": _mean(bool(row.abstained) for row in unanswerable),
                "judged": len(judge_scores),
                "judge_score": _mean(judge_scores),
            }
        )
    return table


def _cost_table(groups: _Groups, config: dict) -> list[dict]:
    writer = config.get("openai_model")
    judge = config.get("judge_model")
    table = []
    for (dataset, strategy), group in groups.items():
        written = [row for row in group if row.answer_text is not None]
        if not written:
            continue
        prompt_tokens = sum(row.prompt_tokens or 0 for row in written)
        completion_tokens = sum(row.completion_tokens or 0 for row in written)
        table.append(
            {
                "dataset": dataset,
                "strategy": strategy,
                "mean_generation_latency_s": _mean(
                    row.generation_latency_seconds or 0.0 for row in written
                ),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "writer_cost_usd": cost_in_usd(writer, prompt_tokens, completion_tokens),
                "judge_cost_usd": cost_in_usd(
                    judge,
                    sum(row.metrics.get("judge_prompt_tokens", 0) for row in written),
                    sum(row.metrics.get("judge_completion_tokens", 0) for row in written),
                ),
            }
        )
    return table


def _latency_table(rows: Iterable[PipelineRunRecordRow]) -> list[dict]:
    """Retrieval time per question, over all datasets, fastest strategy first."""
    seconds: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        seconds[row.strategy].append(row.retrieval_latency_seconds)
    table = [
        {
            "strategy": strategy,
            "questions": len(values),
            "median_s": median(values),
            "mean_s": mean(values),
            "p95_s": quantiles(values, n=20)[-1] if len(values) > 1 else values[0],
        }
        for strategy, values in seconds.items()
    ]
    return sorted(table, key=lambda row: row["median_s"])


def _mean(values: Iterable[float]) -> float | None:
    numbers = list(values)
    return sum(numbers) / len(numbers) if numbers else None


def render_markdown_table(rows: list[dict]) -> str:
    """Render a list of flat dicts (all with the same keys) as a Markdown table."""
    if not rows:
        return "_(no rows)_\n"
    headers = list(rows[0].keys())
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_format_cell(row[header]) for header in headers) + " |")
    return "\n".join(lines) + "\n"


def _format_cell(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def render_report_markdown(report: dict) -> str:
    """Render the full Markdown report for one evaluation run."""
    means = sorted(report["mean_ndcg"].items(), key=lambda item: -item[1])
    sections = [
        f"# Evaluation report: `{report['run_id']}`\n",
        "## Mean nDCG@10 over the datasets, each with the same weight\n",
        render_markdown_table([{"strategy": s, "mean_ndcg": m} for s, m in means]),
        "\n## Retrieval metrics at 10 documents, per (dataset, strategy)\n",
        "Questions without any relevant document (the unanswerable ones) are left out.\n",
        render_markdown_table(report["retrieval"]),
        "\n## Agentic pipeline minus each baseline, nDCG@10\n",
        "Paired bootstrap over questions, 95% confidence interval. `p_corrected` is the "
        "Bonferroni correction for all comparisons in the table.\n",
        render_markdown_table(report["retrieval_comparisons"]),
    ]
    if report["answers"]:
        sections += [
            "\n## Written answers, per (dataset, strategy)\n",
            "`correct`: share of answerable questions with the gold answer. `judge_score`: "
            "where no gold answer exists, a second model compares the answer with the "
            "documents that people marked as relevant (0, 0.5 or 1; a refusal counts as 0).\n",
            render_markdown_table(report["answers"]),
            "\n## Agentic pipeline minus each baseline, correct answers\n",
            render_markdown_table(report["answer_comparisons"]),
            "\n## Agentic pipeline minus each baseline, judge score\n",
            render_markdown_table(report["judge_comparisons"]),
            "\n## Cost of the answers\n",
            render_markdown_table(report["cost"]),
        ]
    if modes := report.get("agentic_modes"):
        sections += [
            "\n## The agentic pipeline's modes, nDCG@10\n",
            "\n".join(f"- {name}: `{run_id}`" for name, run_id in modes["run_ids"].items()) + "\n",
            render_markdown_table(modes["ndcg"]),
            "\nFirst mode minus each other mode:\n",
            render_markdown_table(modes["comparisons"]),
        ]
    sections += [
        f"\n## Retrieval time per question (`{report['latency']['run_id']}`)\n",
        render_markdown_table(report["latency"]["strategies"]),
    ]
    return "\n".join(sections)
