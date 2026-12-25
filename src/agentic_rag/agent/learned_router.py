"""Learned XGBoost router: the decision function of the agentic `learned_router` mode.

For every document that any search found, the router looks at how each search
ranked it, how well the cross-encoder thinks it matches, and what kind of
question was asked. It then decides how much to trust each of them, and puts
all documents in one final order.

A router that picks one retriever per question can never return a better list
than the ones it chooses from. Ranking the documents of all retrievers together
can.

A trained model is a JSON file (XGBoost's native format) accompanied by
`learned_router.json` metadata, which also lists the training questions, so that
an evaluation can refuse to score the router on questions it has seen.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from agentic_rag.agent.evidence import Evidence
from agentic_rag.domain.retrieval import ScoredChunk

if TYPE_CHECKING:
    import xgboost

    from agentic_rag.config import Settings

_MISSING_RANK = 99

# Fixed order, so training and inference see the same columns.
DOCUMENT_FEATURE_NAMES: tuple[str, ...] = (
    "keyword_rank",
    "keyword_score",
    "keyword_share_of_best",
    "semantic_rank",
    "semantic_score",
    "semantic_gap_to_best",
    "expanded_rank",
    "follow_up_rank",
    "follow_up_score",
    "relevance",
    "relevance_rank",
    "relevance_gap_to_best",
    "fused_score",
    "lists_found_in",
    "lookup_rank",
    "lookup_share_of_best",
    "year_matches",
)
QUESTION_FEATURE_NAMES: tuple[str, ...] = (
    "lookups_planned",
    "question_words",
    "question_has_number",
    "best_keyword_score",
    "best_semantic_score",
    "best_relevance",
    "keyword_semantic_overlap",
)
FEATURE_NAMES = DOCUMENT_FEATURE_NAMES + QUESTION_FEATURE_NAMES


def evidence_features(evidence: Evidence) -> np.ndarray:
    """Describe every candidate document in numbers, one row each.

    The dataset name is deliberately not a feature: a real user's question does
    not say which benchmark it came from.
    """
    keyword, semantic = _by_document(evidence.keyword), _by_document(evidence.semantic)
    expanded, follow_up = _by_document(evidence.expanded), _by_document(evidence.follow_up)
    read = _by_document(evidence.read)
    looked_up = _best_lookup_by_document(evidence.lookups)
    best_keyword = evidence.keyword[0].score if evidence.keyword else 0.0
    best_semantic = evidence.semantic[0].score if evidence.semantic else 0.0
    best_relevance = evidence.read[0].score if evidence.read else 0.0

    question = evidence.plan.question
    top_keyword = {scored.chunk.document_id for scored in evidence.keyword[:10]}
    top_semantic = {scored.chunk.document_id for scored in evidence.semantic[:10]}
    about_question = [
        len(evidence.lookups),
        len(question.split()),
        any(character.isdigit() for character in question),
        best_keyword,
        best_semantic,
        best_relevance,
        len(top_keyword & top_semantic),
    ]

    rows = []
    for candidate in evidence.candidates:
        document_id = candidate.chunk.document_id
        keyword_rank, keyword_score = keyword.get(document_id, (_MISSING_RANK, 0.0))
        semantic_rank, semantic_score = semantic.get(document_id, (_MISSING_RANK, np.nan))
        follow_up_rank, follow_up_score = follow_up.get(document_id, (_MISSING_RANK, np.nan))
        # Documents that were only found after reading have no relevance score.
        relevance_rank, relevance = read.get(document_id, (_MISSING_RANK, np.nan))
        lookup_rank, lookup_share = looked_up.get(document_id, (_MISSING_RANK, 0.0))
        rows.append(
            [
                keyword_rank,
                keyword_score,
                keyword_score / max(best_keyword, 1e-6),
                semantic_rank,
                semantic_score,
                best_semantic - semantic_score,
                expanded.get(document_id, (_MISSING_RANK, 0.0))[0],
                follow_up_rank,
                follow_up_score,
                relevance,
                relevance_rank,
                best_relevance - relevance,
                1 / (61 + keyword_rank) + 1 / (61 + semantic_rank),
                (document_id in keyword) + (document_id in semantic) + (document_id in looked_up),
                lookup_rank,
                lookup_share,
                _year_matches(candidate.chunk.metadata.get("year", ""), evidence.plan.years),
                *about_question,
            ]
        )
    return np.array(rows, np.float32).reshape(-1, len(FEATURE_NAMES))


def _by_document(results: Sequence[ScoredChunk]) -> dict[str, tuple[int, float]]:
    return {scored.chunk.document_id: (scored.rank, scored.score) for scored in results}


def _best_lookup_by_document(
    lookups: Sequence[Sequence[ScoredChunk]],
) -> dict[str, tuple[int, float]]:
    """Return each looked-up document's best rank, and its score relative to that lookup's best."""
    best: dict[str, tuple[int, float]] = {}
    for results in lookups:
        for scored in results:
            document_id = scored.chunk.document_id
            if document_id not in best or scored.rank < best[document_id][0]:
                best[document_id] = (scored.rank, scored.score / max(results[0].score, 1e-6))
    return best


def _year_matches(document_year: str, question_years: Sequence[str]) -> int:
    """2: the exact year. 1: reports about a year are often filed in the next one. 0: no match."""
    if not document_year.isdigit() or not question_years:
        return 0
    if document_year in question_years:
        return 2
    return int(str(int(document_year) - 1) in question_years)


@dataclass(frozen=True, slots=True)
class LearnedRouter:
    """A trained XGBoost ranker, with the ids of the questions it learned from."""

    MODEL_FILENAME = "learned_router.xgb.json"
    META_FILENAME = "learned_router.json"

    booster: xgboost.Booster
    trained_on: frozenset[str]

    @classmethod
    def load(cls, model_dir: Path) -> LearnedRouter:
        """Load `learned_router.xgb.json` and its metadata from `model_dir`.

        Raises:
            RuntimeError: if the files were written by an incompatible version.
        """
        import xgboost as xgb  # local import so the feature code needs no xgboost

        meta = json.loads((model_dir / cls.META_FILENAME).read_text(encoding="utf-8"))
        if tuple(meta["feature_names"]) != FEATURE_NAMES:
            raise RuntimeError(
                f"The learned router in {model_dir} was trained by another version of this "
                "project. Run `agentic-rag train-router` to train it again."
            )
        booster = xgb.Booster()
        booster.load_model(str(model_dir / cls.MODEL_FILENAME))
        return cls(booster=booster, trained_on=frozenset(meta["training_query_ids"]))

    def save(self, model_dir: Path) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(model_dir / self.MODEL_FILENAME))
        meta = {
            "feature_names": list(FEATURE_NAMES),
            "num_training_queries": len(self.trained_on),
            "training_query_ids": sorted(self.trained_on),
        }
        (model_dir / self.META_FILENAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def rank(self, evidence: Evidence) -> list[ScoredChunk]:
        """Return every candidate document, best first."""
        import xgboost as xgb

        candidates = evidence.candidates
        if not candidates:
            return []
        table = xgb.DMatrix(evidence_features(evidence), feature_names=list(FEATURE_NAMES))
        scores = self.booster.predict(table)
        order = np.argsort(-scores, kind="stable")
        return [
            ScoredChunk(
                chunk=candidates[i].chunk,
                score=float(scores[i]),
                rank=rank,
                stage_scores=dict(candidates[i].stage_scores),
            )
            for rank, i in enumerate(order)
        ]


def artifact_dir_from_settings(settings: Settings) -> Path:
    """The directory a trained router is loaded from (and training writes to)."""
    return Path(settings.artifacts_dir) / "router"
