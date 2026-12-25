"""Abstract base class every dataset loader implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from agentic_rag.domain.document import Document
from agentic_rag.domain.evaluation import RelevanceJudgment
from agentic_rag.domain.query import Query


@dataclass(slots=True)
class LoadedDataset:
    """The parallel collections every retrieval benchmark is built from.

    `queries` are only ever used to measure. Everything that learns or is
    tuned (the learned router, the grading thresholds) uses `training_queries`.
    """

    documents: list[Document]
    queries: list[Query]
    judgments: list[RelevanceJudgment]
    training_queries: list[Query] = field(default_factory=list)
    training_judgments: list[RelevanceJudgment] = field(default_factory=list)


class DatasetLoadError(RuntimeError):
    """Raised when a dataset cannot be downloaded, parsed, or validated."""


class DatasetLoader(ABC):
    """Downloads/parses one benchmark dataset into the shared domain model."""

    @abstractmethod
    def load(self) -> LoadedDataset:
        """Fetch (from the Hugging Face cache or network) and parse the dataset.

        Raises:
            DatasetLoadError: if the dataset cannot be downloaded, parsed, or
                turns out to be empty after parsing.
        """
