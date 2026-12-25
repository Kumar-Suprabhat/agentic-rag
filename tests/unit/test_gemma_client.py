"""Tests for the self-hosted Gemma client's behaviour when the connection fails."""

from __future__ import annotations

import io
import json
import urllib.error

import pytest

from agentic_rag.generation import gemma_client
from agentic_rag.generation.gemma_client import GemmaClient
from agentic_rag.generation.llm_client import LLMGenerationError


@pytest.fixture
def server(monkeypatch):
    """Replies with the given outcomes in order; an exception is a failed request."""
    calls: list[str] = []

    def start(*outcomes) -> list[str]:
        remaining = list(outcomes)

        def urlopen(request, timeout):
            calls.append(request.full_url)
            outcome = remaining.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return io.BytesIO(json.dumps({"message": {"content": outcome}}).encode())

        monkeypatch.setattr(gemma_client.urllib.request, "urlopen", urlopen)
        monkeypatch.setattr(gemma_client.time, "sleep", lambda seconds: None)
        return calls

    return start


def test_a_short_network_failure_does_not_lose_the_answer(server):
    calls = server(urllib.error.URLError("no connection"), TimeoutError("too slow"), "Paris")

    assert GemmaClient("http://gpu", "gemma").complete("Capital of France?").text == "Paris"
    assert len(calls) == 3


def test_gives_up_when_the_server_stays_away(server):
    calls = server(*[urllib.error.URLError("no connection")] * 10)

    with pytest.raises(LLMGenerationError, match="unreachable"):
        GemmaClient("http://gpu", "gemma").complete("Capital of France?")
    assert len(calls) == 4


def test_a_rejected_request_is_not_sent_again(server):
    calls = server(urllib.error.HTTPError("http://gpu", 400, "bad request", {}, None))

    with pytest.raises(LLMGenerationError):
        GemmaClient("http://gpu", "gemma").complete("Capital of France?")
    assert len(calls) == 1
