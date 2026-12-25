"""Trains the learned router (`LEARNED_ROUTER`, historically "P6").

The router learns only from the golden dataset's *training questions*. Those
never overlap with the test questions, neither by id, nor by text, nor by having
the same correct documents (see `data/golden_dataset_builder.py`), and training
refuses to start if they do.

The agent's own tools collect the evidence for each training question, exactly
as they do at query time. An XGBoost ranker then learns to put the correct
documents first, directly optimising nDCG.
"""

from __future__ import annotations

import logging
import random
from collections import defaultdict
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from agentic_rag.agent.evidence import EvidenceTools
from agentic_rag.agent.learned_router import FEATURE_NAMES, LearnedRouter, evidence_features
from agentic_rag.data.base_loader import LoadedDataset
from agentic_rag.evaluation.retrieval_metrics import ndcg_at_k

logger = logging.getLogger(__name__)

_NUM_ROUNDS = 250
_PARAMETERS = {
    "objective": "rank:ndcg",
    "lambdarank_pair_method": "topk",
    "lambdarank_num_pair_per_sample": 10,
    "eta": 0.05,
    "max_depth": 5,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
}


@dataclass(slots=True)
class TrainingTable:
    """One row per (question, candidate document), grouped by question."""

    query_ids: list[str]
    datasets: list[str]
    group_sizes: list[int]
    features: np.ndarray
    labels: np.ndarray
    document_ids: list[str]
    judgments: list[dict[str, int]]

    def rows_of(self, question_numbers: Collection[int]) -> np.ndarray:
        """Return the row numbers that belong to these questions."""
        ends = np.cumsum(self.group_sizes)
        rows = [np.arange(ends[i] - self.group_sizes[i], ends[i]) for i in question_numbers]
        return np.concatenate(rows) if rows else np.array([], dtype=int)


@dataclass(frozen=True, slots=True)
class TrainingSummary:
    num_queries: int
    num_rows: int
    feature_gain: dict[str, float]


def fit_and_save(table: TrainingTable, out_dir: Path, *, random_seed: int = 42) -> TrainingSummary:
    """Train on every question in `table` and write the model to `out_dir`."""
    booster = _fit(table, range(len(table.query_ids)), random_seed)
    LearnedRouter(booster=booster, trained_on=frozenset(table.query_ids)).save(out_dir)
    gain = booster.get_score(importance_type="total_gain")
    total_gain = sum(gain.values()) or 1.0
    return TrainingSummary(
        num_queries=len(table.query_ids),
        num_rows=len(table.labels),
        feature_gain={
            name: gain[name] / total_gain
            for name in sorted(gain, key=lambda name: -gain[name])
        },
    )


def collect_training_table(tools: EvidenceTools, dataset: LoadedDataset) -> TrainingTable:
    """Run the agent's tools on every training question and label what they find.

    Raises:
        ValueError: if a training question is also a test question.
    """
    test_query_ids = {query.query_id for query in dataset.queries}
    leaked = [q.query_id for q in dataset.training_queries if q.query_id in test_query_ids]
    if leaked:
        raise ValueError(
            f"{len(leaked)} training question(s) are also a test question, e.g. {leaked[0]}. "
            "Scores measured on them would be meaningless. Run `agentic-rag build-dataset` again."
        )

    judgments: dict[str, dict[str, int]] = defaultdict(dict)
    for judgment in dataset.training_judgments:
        judgments[judgment.query_id][judgment.document_id] = judgment.relevance

    table = TrainingTable([], [], [], np.empty((0, len(FEATURE_NAMES))), np.empty(0), [], [])
    feature_blocks, labels = [], []
    for number, query in enumerate(dataset.training_queries, start=1):
        evidence = tools.gather(query.text)
        document_ids = [scored.chunk.document_id for scored in evidence.candidates]
        table.query_ids.append(query.query_id)
        table.datasets.append(query.source.value)
        table.group_sizes.append(len(document_ids))
        table.document_ids += document_ids
        table.judgments.append(judgments[query.query_id])
        feature_blocks.append(evidence_features(evidence))
        labels += [judgments[query.query_id].get(document_id, 0) for document_id in document_ids]
        if number % 100 == 0 or number == len(dataset.training_queries):
            logger.info("Searched %d/%d training questions", number, len(dataset.training_queries))
    table.features = np.concatenate(feature_blocks)
    table.labels = np.array(labels)
    return table


def cross_validate(
    table: TrainingTable, folds: int = 5, k: int = 10, random_seed: int = 42
) -> dict[str, float]:
    """Return each training question's nDCG@k from a model that did not see that question."""
    numbers = list(range(len(table.query_ids)))
    random.Random(random_seed).shuffle(numbers)
    held_out_groups = [numbers[fold::folds] for fold in range(folds)]
    return _score_held_out(table, held_out_groups, k, random_seed)


def cross_validate_unseen_datasets(
    table: TrainingTable, k: int = 10, random_seed: int = 42
) -> dict[str, float]:
    """Return each training question's nDCG@k from a model that never saw its *dataset*.

    Shows what to expect on a new kind of document collection.
    """
    numbers_by_dataset: dict[str, list[int]] = defaultdict(list)
    for number, dataset in enumerate(table.datasets):
        numbers_by_dataset[dataset].append(number)
    return _score_held_out(table, list(numbers_by_dataset.values()), k, random_seed)


def _score_held_out(
    table: TrainingTable, held_out_groups: list[list[int]], k: int, random_seed: int
) -> dict[str, float]:
    import xgboost as xgb

    scores: dict[str, float] = {}
    for held_out in held_out_groups:
        others = sorted(set(range(len(table.query_ids))) - set(held_out))
        booster = _fit(table, others, random_seed)
        for number in held_out:
            rows = table.rows_of([number])
            if not len(rows):
                scores[table.query_ids[number]] = 0.0
                continue
            matrix = xgb.DMatrix(table.features[rows], feature_names=list(FEATURE_NAMES))
            order = rows[np.argsort(-booster.predict(matrix), kind="stable")]
            ranked = [table.document_ids[row] for row in order]
            scores[table.query_ids[number]] = ndcg_at_k(ranked, table.judgments[number], k)
    return scores


def _fit(table: TrainingTable, question_numbers: Collection[int], random_seed: int):
    import xgboost as xgb

    rows = table.rows_of(question_numbers)
    data = xgb.DMatrix(
        table.features[rows], label=table.labels[rows], feature_names=list(FEATURE_NAMES)
    )
    data.set_group([table.group_sizes[number] for number in question_numbers])
    return xgb.train({**_PARAMETERS, "seed": random_seed}, data, _NUM_ROUNDS)
