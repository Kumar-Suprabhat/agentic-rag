"""Tests for the stratified subsampling used to bound large datasets' query counts."""

from __future__ import annotations

from agentic_rag.data.base_loader import DatasetLoader, LoadedDataset
from agentic_rag.data.dataset_io import load_dataset_jsonl, save_dataset_jsonl
from agentic_rag.data.golden_dataset_builder import GoldenDatasetBuilder
from agentic_rag.domain.document import DatasetSource
from agentic_rag.domain.evaluation import RelevanceJudgment
from agentic_rag.domain.query import Query, QueryType


class _FakeLoader(DatasetLoader):
    def __init__(self, dataset: LoadedDataset) -> None:
        self._dataset = dataset

    def load(self) -> LoadedDataset:
        return self._dataset


def _make_query(index: int, source: DatasetSource, query_type: QueryType) -> Query:
    return Query(
        query_id=f"q{index}", source=source, text=f"question {index}", query_type=query_type
    )


def test_small_dataset_is_not_subsampled():
    queries = [_make_query(i, DatasetSource.SCIFACT, QueryType.SIMPLE) for i in range(10)]
    dataset = LoadedDataset(documents=[], queries=queries, judgments=[])
    builder = GoldenDatasetBuilder({DatasetSource.SCIFACT: _FakeLoader(dataset)}, random_seed=42)

    combined = builder.build()

    assert len(combined.queries) == 10


def test_large_dataset_is_stratify_sampled_and_keeps_rare_types():
    # 2000 "simple" queries plus 5 "null" queries: the rare null queries must
    # survive the subsample even though they're a tiny minority of the data.
    simple_queries = [
        _make_query(i, DatasetSource.MULTIHOP_RAG, QueryType.SIMPLE) for i in range(2000)
    ]
    null_queries = [
        _make_query(i, DatasetSource.MULTIHOP_RAG, QueryType.NULL) for i in range(2000, 2005)
    ]
    all_queries = simple_queries + null_queries
    judgments = [
        RelevanceJudgment(query_id=query.query_id, document_id="doc1", relevance=1)
        for query in all_queries
    ]
    dataset = LoadedDataset(documents=[], queries=all_queries, judgments=judgments)
    loaders = {DatasetSource.MULTIHOP_RAG: _FakeLoader(dataset)}
    builder = GoldenDatasetBuilder(loaders, random_seed=42)

    combined = builder.build()

    assert len(combined.queries) <= 1500
    assert QueryType.NULL in {query.query_type for query in combined.queries}

    sampled_query_ids = {query.query_id for query in combined.queries}
    assert all(judgment.query_id in sampled_query_ids for judgment in combined.judgments)


def _judged(query: Query, *document_ids: str) -> list[RelevanceJudgment]:
    return [RelevanceJudgment(query.query_id, document_id, 1) for document_id in document_ids]


def test_leftover_questions_of_a_large_dataset_become_training_questions():
    queries = [_make_query(i, DatasetSource.T2_RAGBENCH, QueryType.SIMPLE) for i in range(2500)]
    judgments = [j for i, query in enumerate(queries) for j in _judged(query, f"page{i}")]
    loader = _FakeLoader(LoadedDataset(documents=[], queries=queries, judgments=judgments))

    combined = GoldenDatasetBuilder({DatasetSource.T2_RAGBENCH: loader}, random_seed=42).build()

    test_ids = {query.query_id for query in combined.queries}
    training_ids = {query.query_id for query in combined.training_queries}
    assert len(training_ids) == 500
    assert not training_ids & test_ids
    assert {judgment.query_id for judgment in combined.training_judgments} == training_ids


def test_a_training_question_never_shares_its_correct_documents_with_a_test_question():
    # Every page has several questions, so a plain random split would put questions about the
    # same page on both sides.
    queries = [_make_query(i, DatasetSource.T2_RAGBENCH, QueryType.SIMPLE) for i in range(3000)]
    judgments = [j for i, query in enumerate(queries) for j in _judged(query, f"page{i // 3}")]
    loader = _FakeLoader(LoadedDataset(documents=[], queries=queries, judgments=judgments))

    combined = GoldenDatasetBuilder({DatasetSource.T2_RAGBENCH: loader}, random_seed=42).build()

    test_pages = {judgment.document_id for judgment in combined.judgments}
    training_pages = {judgment.document_id for judgment in combined.training_judgments}
    assert training_pages
    assert not training_pages & test_pages


def test_official_training_questions_are_used_when_the_dataset_has_them():
    test_queries = [_make_query(1, DatasetSource.SCIFACT, QueryType.SIMPLE)]
    training_queries = [
        _make_query(i, DatasetSource.SCIFACT, QueryType.SIMPLE) for i in range(2, 5)
    ]
    dataset = LoadedDataset(
        documents=[],
        queries=test_queries,
        judgments=_judged(test_queries[0], "doc1"),
        training_queries=training_queries,
        training_judgments=[
            *_judged(training_queries[0], "doc1"),  # same answer as the test question: dropped
            *_judged(training_queries[1], "doc2"),
            # the last question has no correct document, so nothing can be learned from it
        ],
    )

    combined = GoldenDatasetBuilder(
        {DatasetSource.SCIFACT: _FakeLoader(dataset)}, random_seed=42
    ).build()

    assert [query.query_id for query in combined.queries] == ["q1"]
    assert [query.query_id for query in combined.training_queries] == ["q3"]


def test_training_questions_survive_saving_and_loading(tmp_path):
    query = _make_query(1, DatasetSource.SCIFACT, QueryType.SIMPLE)
    dataset = LoadedDataset(
        documents=[],
        queries=[],
        judgments=[],
        training_queries=[query],
        training_judgments=_judged(query, "doc1"),
    )

    save_dataset_jsonl(dataset, tmp_path)

    assert load_dataset_jsonl(tmp_path) == dataset


def test_a_training_question_never_repeats_the_text_of_a_test_question():
    test_query = Query("q1", DatasetSource.FIQA, "What is a bond?")
    repeated = Query("q2", DatasetSource.FIQA, "what is a bond? ")
    other = Query("q3", DatasetSource.FIQA, "What is a stock?")
    dataset = LoadedDataset(
        documents=[],
        queries=[test_query],
        judgments=_judged(test_query, "doc1"),
        training_queries=[repeated, other],
        training_judgments=[*_judged(repeated, "doc2"), *_judged(other, "doc3")],
    )

    combined = GoldenDatasetBuilder(
        {DatasetSource.FIQA: _FakeLoader(dataset)}, random_seed=42
    ).build()

    assert [query.query_id for query in combined.training_queries] == ["q3"]
