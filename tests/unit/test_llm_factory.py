"""Tests for choosing the model that writes answers and the one that judges them."""

from __future__ import annotations

import pytest

from agentic_rag.config import Settings
from agentic_rag.generation.factory import build_judge_client


def _settings(**changes) -> Settings:
    values = {
        "postgres_port": 1,
        "qdrant_url": "http://unused",
        "gemma_base_url": "http://unused",
        "api_port": 1,
        "llm_backend": "openai",
        "openai_api_key": "key",
        "openai_model": "writer",
    }
    return Settings(_env_file=None, **(values | changes))


def test_the_judge_is_another_model_than_the_writer():
    judge = build_judge_client(_settings(judge_model="judge"))

    assert judge is not None
    assert judge.model == "judge"


@pytest.mark.parametrize("backend", ["openai", "gemma"])
def test_a_model_is_not_allowed_to_judge_its_own_answers(backend):
    settings = _settings(llm_backend=backend, gemma_model="writer", judge_model="writer")

    with pytest.raises(ValueError, match="same model"):
        build_judge_client(settings)


def test_without_a_key_or_a_server_there_is_no_judge():
    assert build_judge_client(_settings(openai_api_key=None, llm_backend="null")) is None


def test_the_openai_key_is_not_sent_to_another_judge_server():
    judge = build_judge_client(_settings(judge_base_url="http://my-server/v1"))

    assert judge is not None
    assert judge.base_url == "http://my-server/v1/"
    assert judge.api_key != "key"
