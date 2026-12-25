"""Tests for turning retrieved context into an answer or a refusal."""

from __future__ import annotations

import pytest

from agentic_rag.domain.retrieval import RetrievalStrategy
from agentic_rag.generation.answer_generator import ABSTENTION_MESSAGE, AnswerGenerator
from agentic_rag.generation.llm_client import LLMClient, LlmCompletion


class _Writer(LLMClient):
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.system_prompts: list[str | None] = []

    def complete(self, prompt, system_prompt=None, max_new_tokens=256):
        self.system_prompts.append(system_prompt)
        return LlmCompletion(self.reply, prompt_tokens=10, completion_tokens=5)


def _generate(writer: _Writer, dataset: str | None, context=("some text",)):
    return AnswerGenerator(writer).generate(
        "q1", RetrievalStrategy.DENSE, "What was it?", list(context), dataset=dataset
    )


@pytest.mark.parametrize("dataset", ["t2_ragbench", "multihop_rag"])
def test_datasets_with_gold_answers_ask_for_a_final_answer_line(dataset):
    writer = _Writer("50 - 40 = 10\nANSWER: 10")

    result = _generate(writer, dataset)

    assert "ANSWER:" in (writer.system_prompts[0] or "")
    assert result.answer_text == "50 - 40 = 10\nANSWER: 10"
    assert not result.abstained


@pytest.mark.parametrize(
    "reply", ["INSUFFICIENT_CONTEXT", "No figure.\nANSWER: INSUFFICIENT_CONTEXT"]
)
def test_a_refusal_is_recorded_as_one(reply):
    result = _generate(_Writer(reply), "t2_ragbench")

    assert result.abstained
    assert result.answer_text == ABSTENTION_MESSAGE


def test_an_answer_that_mentions_the_marker_in_its_working_is_not_a_refusal():
    reply = "Passage 1 alone is INSUFFICIENT_CONTEXT but passage 2 has it.\nANSWER: 10"

    assert not _generate(_Writer(reply), "t2_ragbench").abstained


def test_no_context_means_a_refusal_without_calling_the_model():
    writer = _Writer("anything")

    assert _generate(writer, None, context=()).abstained
    assert writer.system_prompts == []


def test_the_writer_is_told_what_to_do_with_a_topic_instead_of_a_question():
    """Many NFCorpus queries are only a topic, like "lichen planus". Without an instruction
    the writer refused most of them, even with the right documents in front of it."""
    writer = _Writer("It is a skin disease.")

    _generate(writer, "nfcorpus")

    assert "topic" in (writer.system_prompts[0] or "")
