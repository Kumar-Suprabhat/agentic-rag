"""Regenerate the report figures from the evaluation results.

Run:  python report/figures/make_figures.py
Reads report/results.json (written by `agentic-rag report <run-id>`) and, for the
embedding-model chart, the reports of the runs with the two larger models:
report/results_bge_m3.json and report/results_bge_large.json. Writes PNGs into
report/figures/ (committed, referenced by the results docs). No number is typed in here.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).parent
RESULTS = json.loads((OUT.parent / "results.json").read_text(encoding="utf-8"))
# The main run's Dense pipeline uses MiniLM.
MODEL_RESULTS = {
    "minilm": OUT.parent / "results.json",
    "bge_m3": OUT.parent / "results_bge_m3.json",
    "bge_large": OUT.parent / "results_bge_large.json",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "figure.dpi": 140,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)

DS_LABEL = {
    "scifact": "SciFact",
    "nfcorpus": "NFCorpus",
    "fiqa": "FiQA",
    "multihop_rag": "MultiHop",
    "t2_ragbench": "T2-RAGBench",
}
DATASETS = list(DS_LABEL)
PIPE_COLOR = {
    "sparse_bm25": "#d97706",
    "dense": "#2563eb",
    "hybrid_rrf": "#059669",
    "hybrid_reranked": "#7c3aed",
    "agentic_corrective": "#dc2626",
}
PIPE_LABEL = {
    "sparse_bm25": "BM25 (sparse)",
    "dense": "Dense",
    "hybrid_rrf": "Hybrid RRF",
    "hybrid_reranked": "Hybrid+Rerank",
    "agentic_corrective": "Agentic",
}
PIPELINES = list(PIPE_LABEL)
MODEL_COLOR = {"minilm": "#2563eb", "bge_m3": "#7c3aed", "bge_large": "#059669"}
MODEL_LABEL = {
    "minilm": "MiniLM-L6 (384d)",
    "bge_m3": "bge-m3 (1024d)",
    "bge_large": "bge-large (1024d)",
}

NDCG = {
    pipeline: {
        row["dataset"]: row["ndcg_at_k"]
        for row in RESULTS["retrieval"]
        if row["strategy"] == pipeline
    }
    for pipeline in PIPELINES
}
QUESTIONS = sum(row["num_queries"] for row in RESULTS["retrieval"] if row["strategy"] == "dense")


def _winners(scores: dict[str, dict[str, float]]) -> dict[str, str]:
    return {d: max(scores, key=lambda name: scores[name][d]) for d in DATASETS}


def _save(fig, name: str) -> None:
    fig.savefig(OUT / name)
    plt.close(fig)


def _bars_by_dataset(scores, labels, colors, ylabel: str, title: str, name: str) -> None:
    """Grouped bars per dataset. A black star marks the best one in each group."""
    series = list(scores)
    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(6.5 + 0.8 * len(series), 4.4))
    winners = _winners(scores)

    def position(group: int, item: str) -> float:
        return group + (series.index(item) - (len(series) - 1) / 2) * width

    for item in series:
        ax.bar(
            [position(i, item) for i in range(len(DATASETS))],
            [scores[item][d] for d in DATASETS],
            width * 0.94,
            label=labels[item],
            color=colors[item],
        )
    for i, d in enumerate(DATASETS):
        best = winners[d]
        ax.scatter(
            position(i, best), scores[best][d] + 0.025, marker="*", s=110, color="#111", zorder=5
        )
    ax.set_xticks(range(len(DATASETS)), [DS_LABEL[d] for d in DATASETS])
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.0)
    ax.legend(
        frameon=False, ncol=len(series), loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=9
    )
    ax.set_title(f"{title}\n(star = winner per dataset)", fontsize=12, loc="left", pad=30)
    _save(fig, name)


def fig_latency() -> None:
    """A3: median retrieval time by pipeline (log scale)."""
    median = {
        row["strategy"]: row["median_s"]
        for row in RESULTS["latency"]["strategies"]
        if row["strategy"] in PIPELINES
    }
    order = sorted(median, key=median.__getitem__)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.bar(
        [PIPE_LABEL[p] for p in order],
        [median[p] for p in order],
        color=[PIPE_COLOR[p] for p in order],
        width=0.62,
    )
    ax.bar_label(
        bars,
        labels=[f"{median[p] * 1000:.0f} ms" for p in order],
        padding=2,
        fontsize=10,
        fontweight="bold",
    )
    ax.set_yscale("log")
    ax.set_ylim(top=median[order[-1]] * 2.5)
    ax.set_ylabel("Median retrieval time (s, log scale)")
    ax.set_title(
        "What each strategy costs in time: median per question, on a laptop CPU",
        fontsize=12,
        loc="left",
        pad=14,
    )
    _save(fig, "a3_latency.png")


def fig_all5_by_dataset() -> None:
    """A4: all five pipelines per dataset, on the same questions."""
    wins = list(_winners(NDCG).values()).count("agentic_corrective")
    verb = "wins every dataset" if wins == len(DATASETS) else f"wins {wins} of 5 datasets"
    _bars_by_dataset(
        NDCG,
        PIPE_LABEL,
        PIPE_COLOR,
        "nDCG@10",
        f"The agentic pipeline {verb}, on {QUESTIONS:,} questions it never saw in training",
        "a4_all5_by_dataset.png",
    )


def fig_per_query_delta() -> None:
    """A6: one dot per question, Hybrid+Rerank against agentic, coloured by dataset."""
    ds_color = {
        "t2_ragbench": "#dc2626",
        "multihop_rag": "#d97706",
        "fiqa": "#059669",
        "nfcorpus": "#2563eb",
        "scifact": "#7c3aed",
    }
    points = [
        (reranked, agentic, dataset)
        for dataset, scores in RESULTS["ndcg_by_question"].items()
        for reranked, agentic in zip(
            scores["hybrid_reranked"], scores["agentic_corrective"], strict=True
        )
    ]
    # Many questions share the same scores (0 or 1), so move each dot a little.
    rng = random.Random(42)
    rng.shuffle(points)
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.scatter(
        [reranked + rng.gauss(0, 0.008) for reranked, _, _ in points],
        [agentic + rng.gauss(0, 0.008) for _, agentic, _ in points],
        s=10,
        alpha=0.45,
        color=[ds_color[dataset] for *_, dataset in points],
        edgecolors="none",
    )
    for dataset, color in ds_color.items():
        ax.scatter([], [], s=30, color=color, label=DS_LABEL[dataset])
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.5, label="equal")
    ax.fill_between([0, 1], [0, 1], [1.03, 1.03], alpha=0.03, color="green")
    ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), aspect="equal")
    ax.set_xlabel("Hybrid+Rerank, nDCG@10 per question")
    ax.set_ylabel("Agentic, nDCG@10 per question")
    ax.legend(frameon=True, framealpha=0.9, edgecolor="none", loc="lower right", fontsize=9)
    better = sum(agentic > reranked for reranked, agentic, _ in points)
    worse = sum(agentic < reranked for reranked, agentic, _ in points)
    ax.set_title(
        f"The agent ranks better on {better:,} questions, worse on {worse:,}, "
        f"the same on {len(points) - better - worse:,}",
        fontsize=12,
        loc="left",
    )
    _save(fig, "a6_per_query_delta.png")


def fig_quality_and_time() -> None:
    """A7: mean nDCG@10 against median retrieval time."""
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    for row in RESULTS["latency"]["strategies"]:
        p = row["strategy"]
        if p not in PIPELINES:
            continue
        milliseconds, quality = row["median_s"] * 1000, RESULTS["mean_ndcg"][p]
        ax.scatter(milliseconds, quality, s=110, color=PIPE_COLOR[p], zorder=3)
        on_the_right = milliseconds < 300
        ax.annotate(
            f"{PIPE_LABEL[p]}\n{quality:.3f}, {milliseconds:.0f} ms",
            (milliseconds, quality),
            xytext=(11 if on_the_right else -11, 0),
            textcoords="offset points",
            ha="left" if on_the_right else "right",
            va="center",
            fontsize=9.5,
        )
    ax.set_xscale("log")
    ax.set(xlim=(0.6, 1500), ylim=(0.48, 0.64))
    ax.set_xticks([1, 10, 100, 1000], ["1 ms", "10 ms", "100 ms", "1 s"])
    ax.minorticks_off()
    ax.set_xlabel("Median time per question on a laptop CPU (log scale)")
    ax.set_ylabel("Mean nDCG@10 (axis starts at 0.48)")
    ax.set_title("Ranking quality against time", fontsize=12, loc="left")
    _save(fig, "a7_quality_and_time.png")


def _dense_ndcg(results_file: Path) -> dict[str, float]:
    rows = json.loads(results_file.read_text(encoding="utf-8"))["retrieval"]
    return {row["dataset"]: row["ndcg_at_k"] for row in rows if row["strategy"] == "dense"}


def fig_embedding_models() -> None:
    """B1: dense retrieval with three embedding models."""
    missing = [path.name for path in MODEL_RESULTS.values() if not path.exists()]
    if missing:
        print(f"skip b1: {', '.join(missing)} not found")
        return
    scores = {model: _dense_ndcg(path) for model, path in MODEL_RESULTS.items()}
    _bars_by_dataset(
        scores,
        MODEL_LABEL,
        MODEL_COLOR,
        "Dense nDCG@10",
        "Does a bigger embedding model help? Dense retrieval, same questions",
        "b1_embedding_dense_ndcg.png",
    )


if __name__ == "__main__":
    fig_latency()
    fig_all5_by_dataset()
    fig_per_query_delta()
    fig_quality_and_time()
    fig_embedding_models()
    print("Figures written to", OUT)
