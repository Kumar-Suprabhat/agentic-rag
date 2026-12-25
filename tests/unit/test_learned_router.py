"""Tests for the learned router's features, and for loading its saved model."""

from __future__ import annotations

import json
import math

import pytest

from agentic_rag.agent.evidence import Evidence
from agentic_rag.agent.learned_router import FEATURE_NAMES, LearnedRouter, evidence_features
from agentic_rag.agent.question_planner import SearchPlan
from agentic_rag.domain.retrieval import ScoredChunk
from tests.support.toy_corpus import build_tools, make_chunk, toy_chunks


def _evidence() -> Evidence:
    report = make_chunk("report", "text", entity="Acme", year="2019")
    other = make_chunk("other", "text", entity="Acme", year="2012")
    return Evidence(
        plan=SearchPlan("What was the revenue in 2018?", years=("2018",)),
        keyword=[ScoredChunk(report, 8.0, 0), ScoredChunk(other, 4.0, 1)],
        semantic=[ScoredChunk(other, 0.9, 0)],
        expanded=[],
        lookups=[[ScoredChunk(report, 5.0, 0)]],
        read=[ScoredChunk(other, 3.0, 0), ScoredChunk(report, 1.0, 1)],
    )


def _row(document: str) -> dict[str, float]:
    evidence = _evidence()
    names = [scored.chunk.document_id for scored in evidence.candidates]
    return dict(zip(FEATURE_NAMES, evidence_features(evidence)[names.index(document)], strict=True))


def test_features_describe_how_each_search_ranked_a_document():
    row = _row("other")

    assert row["keyword_rank"] == 1
    assert row["keyword_share_of_best"] == pytest.approx(0.5)
    assert row["semantic_rank"] == 0
    assert row["relevance_rank"] == 0
    assert row["lists_found_in"] == 2


def test_a_search_that_missed_a_document_is_marked_as_missing_not_as_zero():
    row = _row("report")

    assert row["semantic_rank"] == 99
    assert math.isnan(row["semantic_score"])


def test_a_report_filed_one_year_after_the_question_year_is_a_partial_match():
    assert _row("report")["year_matches"] == 1
    assert _row("other")["year_matches"] == 0


def test_the_dataset_name_is_not_a_feature():
    # A real question does not say which benchmark it came from.
    assert not [name for name in FEATURE_NAMES if "dataset" in name or name.startswith("ds=")]


def test_every_candidate_gets_one_row():
    evidence = build_tools(toy_chunks()).gather("What did Wired say about gold?")

    assert evidence_features(evidence).shape == (len(evidence.candidates), len(FEATURE_NAMES))


def test_a_question_that_finds_nothing_gives_an_empty_table():
    empty = Evidence(SearchPlan("?"), keyword=[], semantic=[], expanded=[], lookups=[])

    assert evidence_features(empty).shape == (0, len(FEATURE_NAMES))


def test_loading_a_model_of_the_old_format_explains_what_to_do(tmp_path):
    (tmp_path / LearnedRouter.MODEL_FILENAME).write_text("{}", encoding="utf-8")
    (tmp_path / LearnedRouter.META_FILENAME).write_text(
        json.dumps({"feature_names": ["len_tokens"], "pipeline_order": ["dense"]}), encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="train-router"):
        LearnedRouter.load(tmp_path)
