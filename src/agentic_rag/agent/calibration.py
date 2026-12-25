"""Calibrates the agentic pipeline's relevance-grading thresholds.

Scores a sample of (question, correct document) pairs and (question, random
document) pairs with the cross-encoder, then picks thresholds that separate the
two score distributions: the 25th percentile of the "relevant" scores becomes
`confident_relevant_threshold`, and the 75th percentile of the "irrelevant"
scores becomes `confident_irrelevant_threshold`.

Only training questions are used, so the thresholds say nothing about the test.
Documents are scored as in the pipelines: by their best-matching chunk.
"""

from __future__ import annotations

import random
from collections import defaultdict

from agentic_rag.data.base_loader import LoadedDataset
from agentic_rag.data.chunking import build_chunker_for_source
from agentic_rag.domain.document import Document
from agentic_rag.domain.retrieval import ScoredChunk
from agentic_rag.retrieval.cross_encoder_reranker import RerankerProtocol


def calibrate_relevance_thresholds(
    dataset: LoadedDataset, reranker: RerankerProtocol, sample_size: int, random_seed: int
) -> dict[str, float]:
    """Return `{"confident_relevant_threshold": ..., "confident_irrelevant_threshold": ...}`.

    Raises:
        ValueError: if the scores of correct and random documents overlap so much
            that no thresholds can separate them.
    """
    rng = random.Random(random_seed)
    documents = {document.document_id: document for document in dataset.documents}
    document_ids = list(documents)
    relevant_ids: dict[str, list[str]] = defaultdict(list)
    for judgment in dataset.training_judgments:
        if judgment.relevance > 0:
            relevant_ids[judgment.query_id].append(judgment.document_id)
    questions = [query for query in dataset.training_queries if relevant_ids[query.query_id]]

    relevant_scores, irrelevant_scores = [], []
    for query in rng.sample(questions, min(sample_size, len(questions))):
        correct = documents[rng.choice(relevant_ids[query.query_id])]
        other = documents[rng.choice(document_ids)]
        while other.document_id in relevant_ids[query.query_id]:
            other = documents[rng.choice(document_ids)]
        relevant_scores += _best_chunk_score(reranker, query.text, correct)
        irrelevant_scores += _best_chunk_score(reranker, query.text, other)

    relevant_threshold = _percentile(sorted(relevant_scores), 0.25)
    irrelevant_threshold = _percentile(sorted(irrelevant_scores), 0.75)
    if irrelevant_threshold >= relevant_threshold:
        raise ValueError(
            "The cross-encoder's scores do not separate correct from random documents: "
            f"25% of the correct ones score below {relevant_threshold:.2f}, and 25% of the "
            f"random ones above {irrelevant_threshold:.2f}."
        )
    return {
        "confident_relevant_threshold": relevant_threshold,
        "confident_irrelevant_threshold": irrelevant_threshold,
    }


def _best_chunk_score(
    reranker: RerankerProtocol, question: str, document: Document
) -> list[float]:
    """Return the score of the document's best chunk, or nothing if it has no text."""
    chunks = build_chunker_for_source(document.source).chunk(document)
    candidates = [ScoredChunk(chunk, 0.0, rank) for rank, chunk in enumerate(chunks)]
    return [best.score for best in reranker.rerank(question, candidates, top_k=1)]


def _percentile(sorted_values: list[float], fraction: float) -> float:
    return float(sorted_values[int(fraction * (len(sorted_values) - 1))])
