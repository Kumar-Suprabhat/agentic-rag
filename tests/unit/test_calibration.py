"""Tests for calibrating the grader's thresholds."""

from __future__ import annotations

import pytest

from agentic_rag.agent.calibration import calibrate_relevance_thresholds
from agentic_rag.data.base_loader import LoadedDataset
from agentic_rag.domain.document import DatasetSource, Document
from agentic_rag.domain.evaluation import RelevanceJudgment
from agentic_rag.domain.query import Query
from tests.support.toy_corpus import WordOverlapReranker


class _RecordingReranker(WordOverlapReranker):
    def __init__(self) -> None:
        super().__init__()
        self.questions: set[str] = set()

    def rerank(self, query_text, candidates, top_k):
        self.questions.add(query_text)
        return super().rerank(query_text, candidates, top_k)


def _dataset() -> LoadedDataset:
    def questions(prefix: str):
        queries = [
            Query(f"{prefix}{i}", DatasetSource.SCIFACT, f"{prefix} topic{i}") for i in range(20)
        ]
        return queries, [RelevanceJudgment(q.query_id, f"d{i}", 1) for i, q in enumerate(queries)]

    documents = [
        Document(f"d{i}", DatasetSource.SCIFACT, "", f"train test topic{i}.") for i in range(20)
    ]
    training, training_judgments = questions("train")
    test, judgments = questions("test")
    return LoadedDataset(documents, test, judgments, training, training_judgments)


def test_thresholds_are_fitted_on_training_questions_only():
    reranker = _RecordingReranker()

    thresholds = calibrate_relevance_thresholds(_dataset(), reranker, 10, random_seed=1)

    assert reranker.questions
    assert all(question.startswith("train") for question in reranker.questions)
    # Correct documents share two words with their question, random ones share one.
    assert thresholds == {
        "confident_relevant_threshold": 2.0,
        "confident_irrelevant_threshold": 1.0,
    }


def test_explains_when_the_model_cannot_tell_right_from_wrong():
    class _ConstantReranker(WordOverlapReranker):
        def rerank(self, query_text, candidates, top_k):
            return [type(c)(c.chunk, 0.0, c.rank) for c in candidates[:top_k]]

    with pytest.raises(ValueError, match="separate"):
        calibrate_relevance_thresholds(_dataset(), _ConstantReranker(), 10, random_seed=1)
