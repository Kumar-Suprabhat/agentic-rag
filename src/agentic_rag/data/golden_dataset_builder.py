"""Builds the frozen "golden dataset" used for every experiment in this project.

Combines BEIR (SciFact, NFCorpus, FiQA), MultiHop-RAG, and T2-RAGBench into one
corpus/query/qrels triple. The two largest query sets are stratified-sampled
down to a fixed cap so the expensive rerank/agentic pipelines stay tractable
on a single CPU machine; every other dataset is kept whole. See README,
"Experimental Design", for the full rationale and the exact sample sizes used.
"""

from __future__ import annotations

import logging
import random

from agentic_rag.data.base_loader import DatasetLoader, LoadedDataset
from agentic_rag.domain.document import DatasetSource, Document
from agentic_rag.domain.evaluation import RelevanceJudgment
from agentic_rag.domain.query import Query
from agentic_rag.evaluation.sampling import stratified_sample

logger = logging.getLogger(__name__)

# Datasets larger than this many queries are stratified-subsampled (by query
# type) down to this size before being frozen to disk.
_MAX_QUERIES_PER_LARGE_DATASET = 1_500
_LARGE_DATASET_SOURCES = {DatasetSource.T2_RAGBENCH, DatasetSource.MULTIHOP_RAG}
# The learned router trains on at most this many questions per dataset.
_MAX_TRAINING_QUERIES_PER_DATASET = 500


class GoldenDatasetBuilder:
    """Combines multiple `DatasetLoader`s into one frozen, combined dataset."""

    def __init__(self, loaders: dict[DatasetSource, DatasetLoader], random_seed: int) -> None:
        """
        Args:
            loaders: one `DatasetLoader` per dataset to include in the golden set.
            random_seed: seed for the deterministic stratified subsampling step.
        """
        self._loaders = loaders
        self._random_seed = random_seed

    def build(self) -> LoadedDataset:
        """Load every configured dataset and concatenate them into one.

        Raises:
            DatasetLoadError: propagated from the first loader that fails.
        """
        all_documents: list[Document] = []
        all_queries: list[Query] = []
        all_judgments: list[RelevanceJudgment] = []
        all_training_queries: list[Query] = []
        all_training_judgments: list[RelevanceJudgment] = []

        for source, loader in self._loaders.items():
            loaded = loader.load()
            queries, judgments = self._subsample_if_large(source, loaded.queries, loaded.judgments)
            all_documents.extend(loaded.documents)
            all_queries.extend(queries)
            all_judgments.extend(judgments)
            training_queries, training_judgments = self._select_training_questions(
                loaded, queries, judgments
            )
            all_training_queries.extend(training_queries)
            all_training_judgments.extend(training_judgments)
            logger.info(
                "Golden dataset += %s: %d docs, %d queries (of %d loaded), %d qrels, "
                "%d training queries",
                source.value,
                len(loaded.documents),
                len(queries),
                len(loaded.queries),
                len(judgments),
                len(training_queries),
            )

        return LoadedDataset(
            documents=all_documents,
            queries=all_queries,
            judgments=all_judgments,
            training_queries=all_training_queries,
            training_judgments=all_training_judgments,
        )

    def _select_training_questions(
        self,
        loaded: LoadedDataset,
        test_queries: list[Query],
        test_judgments: list[RelevanceJudgment],
    ) -> tuple[list[Query], list[RelevanceJudgment]]:
        """Pick questions to learn from that say nothing about the test questions.

        Uses the dataset's official training questions if it has any, otherwise
        the questions that were not sampled for the test. A question is dropped if a
        test question has the same text or exactly the same correct documents,
        because it is then usually the same question in other words.
        """
        candidates = [*loaded.training_queries, *loaded.queries]
        relevant = _relevant_documents([*loaded.training_judgments, *loaded.judgments])
        test_query_ids = {query.query_id for query in test_queries}
        test_answers = set(_relevant_documents(test_judgments).values())
        test_texts = {_normalized(query.text) for query in test_queries}

        usable = [
            query
            for query in candidates
            if query.query_id not in test_query_ids
            and query.query_id in relevant
            and relevant[query.query_id] not in test_answers
            and _normalized(query.text) not in test_texts
        ]
        random.Random(self._random_seed).shuffle(usable)
        chosen = usable[:_MAX_TRAINING_QUERIES_PER_DATASET]
        chosen_ids = {query.query_id for query in chosen}
        judgments = [
            judgment
            for judgment in [*loaded.training_judgments, *loaded.judgments]
            if judgment.query_id in chosen_ids
        ]
        return chosen, judgments

    def _subsample_if_large(
        self,
        source: DatasetSource,
        queries: list[Query],
        judgments: list[RelevanceJudgment],
    ) -> tuple[list[Query], list[RelevanceJudgment]]:
        """Stratify-sample a dataset's queries by `query_type` down to a fixed cap.

        Stratifying (rather than a plain random sample) guarantees rare query
        types, such as MultiHop-RAG's "null" abstention queries, survive the
        subsample instead of being drowned out by the majority type.
        """
        if source not in _LARGE_DATASET_SOURCES or len(queries) <= _MAX_QUERIES_PER_LARGE_DATASET:
            return queries, judgments

        sampled_queries = stratified_sample(
            queries,
            max_total=_MAX_QUERIES_PER_LARGE_DATASET,
            group_key=lambda query: query.query_type.value,
            random_seed=self._random_seed,
        )
        sampled_query_ids = {query.query_id for query in sampled_queries}
        sampled_judgments = [j for j in judgments if j.query_id in sampled_query_ids]
        return sampled_queries, sampled_judgments


def _relevant_documents(judgments: list[RelevanceJudgment]) -> dict[str, frozenset[str]]:
    """Return the set of correct documents of every question that has any."""
    documents: dict[str, set[str]] = {}
    for judgment in judgments:
        if judgment.relevance > 0:
            documents.setdefault(judgment.query_id, set()).add(judgment.document_id)
    return {query_id: frozenset(ids) for query_id, ids in documents.items()}


def _normalized(text: str) -> str:
    return " ".join(text.lower().split())
