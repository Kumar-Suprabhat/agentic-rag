"""Tests for how a generated answer is compared with the gold answer."""

from __future__ import annotations

import pytest

from agentic_rag.evaluation.generation_metrics import (
    judge_answer,
    number_match,
    score_answer,
    short_answer_match,
)
from agentic_rag.generation.llm_client import LLMClient, LlmCompletion, LLMGenerationError


@pytest.mark.parametrize(
    ("predicted", "gold"),
    [
        ("100.5 million", "100"),
        ("Revenue was 1,234,000 dollars.", "1234000"),
        # The gold answers mix 0.067 with 6.7% and 292,844 with 292.8 million, so
        # the benchmark's own rule ignores powers of ten.
        ("6.7%", "0.0671462829736211"),
        ("$10.2 billion", "10200000000.0"),
        # It also ignores the sign: "a decrease of 81" and -81 are the same answer.
        ("a decrease of 81", "-81.0"),
        ("0", "0.0"),
    ],
)
def test_number_match_accepts_the_same_quantity(predicted, gold):
    assert number_match(predicted, gold)


@pytest.mark.parametrize(
    ("predicted", "gold"),
    [("50", "100"), ("102", "100"), ("no numbers here", "100"), ("0", "15.0"), ("12", "0.0")],
)
def test_number_match_rejects_other_quantities(predicted, gold):
    assert not number_match(predicted, gold)


def test_number_match_reads_the_final_answer_and_not_the_working():
    answer = "In 2018 it was 40 and in 2019 it was 50.\n50 - 40 = 10\nANSWER: 10"

    assert number_match(answer, "10.0")
    assert not number_match(answer, "2018")


def test_number_match_compares_dates_as_text():
    assert number_match("ANSWER: 2016-12-08", "2016-12-08")
    assert not number_match("ANSWER: 2016", "2016-12-08")


@pytest.mark.parametrize(
    ("predicted", "gold"),
    [
        ("ANSWER: Yes", "Yes"),
        ("The Verge says so, TechCrunch does not.\nANSWER: no.", "no"),
        ("ANSWER: Yes", "True"),
        ("ANSWER: Sam Bankman-Fried (SBF)", "Sam Bankman-Fried"),
        ("ANSWER: The Minnesota Vikings", "Minnesota Vikings"),
    ],
)
def test_short_answer_match_accepts_the_same_answer(predicted, gold):
    assert short_answer_match(predicted, gold)


@pytest.mark.parametrize(
    ("predicted", "gold"),
    [
        ("ANSWER: No", "Yes"),
        ("There is no doubt.\nANSWER: Yes", "no"),
        ("ANSWER: inconsistent", "Consistent"),
        ("ANSWER: Sam Altman", "Sam Bankman-Fried"),
        # Naming the right company among several candidates is not an answer.
        ("ANSWER: Amazon, Apple, Microsoft, Meta, Netflix, OpenAI, Tesla or Google", "Google"),
        ("", "Yes"),
    ],
)
def test_short_answer_match_rejects_other_answers(predicted, gold):
    assert not short_answer_match(predicted, gold)


@pytest.mark.parametrize(
    ("dataset", "answer", "refused", "gold", "answerable", "expected"),
    [
        ("t2_ragbench", "ANSWER: 10", False, "10.0", True, 1.0),
        ("t2_ragbench", "ANSWER: 11", False, "10.0", True, 0.0),
        ("multihop_rag", "ANSWER: Yes", False, "Yes", True, 1.0),
        ("multihop_rag", "refusal", True, "Yes", True, 0.0),
        # The corpus does not hold the answer: refusing is the only correct reply.
        ("multihop_rag", "refusal", True, "Insufficient information.", False, 1.0),
        ("multihop_rag", "ANSWER: Insufficient", False, "Insufficient information.", False, 0.0),
        # No gold answer exists: there is nothing to compare with.
        ("scifact", "It does.", False, None, True, None),
    ],
)
def test_score_answer(dataset, answer, refused, gold, answerable, expected):
    score = score_answer(dataset, answer, refused=refused, gold=gold, answerable=answerable)

    assert score == expected


class _Judge(LLMClient):
    def __init__(self, reply: str | None) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def complete(self, prompt, system_prompt=None, max_new_tokens=256):
        self.prompts.append(prompt)
        if self.reply is None:
            raise LLMGenerationError("no answer")
        return LlmCompletion(self.reply, prompt_tokens=100, completion_tokens=1)


def test_the_judge_compares_the_answer_with_the_known_relevant_documents():
    judge = _Judge("0.5")

    verdict = judge_answer("Is X true?", "X is true.", ["Study A: X holds."], judge)

    assert (verdict.score, verdict.prompt_tokens, verdict.completion_tokens) == (0.5, 100, 1)
    assert "Study A: X holds." in judge.prompts[0] and "X is true." in judge.prompts[0]


@pytest.mark.parametrize("reply", [None, "I cannot say", "7"])
def test_a_failed_judgement_is_missing_and_not_zero(reply):
    assert judge_answer("Is X true?", "X is true.", ["A"], _Judge(reply)) is None


@pytest.mark.parametrize(
    ("reply", "score"),
    [
        ("0\n\nThe answer does not align with the", 0.0),
        ("0.5\n\nThe answer leaves out", 0.5),
        ("1.", 1.0),
        ("0 - it contradicts", 0.0),
    ],
)
def test_a_score_followed_by_an_explanation_still_counts(reply, score):
    """Judges explain mostly the bad scores, so dropping these replies would hide bad answers."""
    verdict = judge_answer("Q?", "A.", ["Doc"], _Judge(reply))

    assert verdict is not None
    assert verdict.score == score


@pytest.mark.parametrize("reply", ["", "10", "0.75", "The score is 1"])
def test_a_reply_that_does_not_start_with_a_valid_score_is_no_score(reply):
    assert judge_answer("Q?", "A.", ["Doc"], _Judge(reply)) is None
