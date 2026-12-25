"""Scores for generated answers.

Three kinds of question are scored in three ways:

- T2-RAGBench has a gold number: the answer must be the same number.
- MultiHop-RAG has a short gold answer: the answer must say the same thing. Its
  unanswerable questions are the other way round: only a refusal is correct.
- SciFact, NFCorpus and FiQA have no gold answers, only documents that people marked
  as relevant: another language model compares the answer with those documents.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass

from agentic_rag.generation.llm_client import LLMClient, LLMGenerationError
from agentic_rag.generation.prompts import JUDGE_SYSTEM_PROMPT, build_judge_prompt, final_answer

logger = logging.getLogger(__name__)

_NUMBER_PATTERN = re.compile(r"\d+\.?\d*|\.\d+")
_WORD_PATTERN = re.compile(r"[a-z0-9]+")
_ARTICLES = {"a", "an", "the"}
_SAME_WORD = {"true": "yes", "false": "no"}
_NUMBER_TOLERANCE = 0.01
_MAX_EXTRA_WORDS = 5
_JUDGE_SCORES = {"0": 0.0, "0.0": 0.0, "0.5": 0.5, "1": 1.0, "1.0": 1.0}


@dataclass(frozen=True, slots=True)
class Verdict:
    """The judge's score for one answer, and what it cost to get it."""

    score: float
    prompt_tokens: int
    completion_tokens: int


def score_answer(
    dataset: str, answer: str, *, refused: bool, gold: str | None, answerable: bool
) -> float | None:
    """Return 1.0 for a correct answer, 0.0 for a wrong one, None if there is no gold answer."""
    if gold is None:
        return None
    if refused or not answerable:
        return float(refused and not answerable)
    matches = number_match if dataset == "t2_ragbench" else short_answer_match
    return float(matches(answer, gold))


def number_match(predicted_answer: str, gold_answer: str) -> bool:
    """T2-RAGBench's "Number Match" (arXiv 2506.12071, section 3), with its 1% tolerance.

    By the benchmark's definition the sign and powers of ten don't count, because
    its gold answers mix 0.067 with 6.7% and 292,844 with 292.8 million.
    """
    final = final_answer(predicted_answer)
    try:
        gold = abs(float(gold_answer.replace(",", "")))
    except ValueError:  # a few gold answers are dates
        return _words(final) == _words(gold_answer)

    found = _NUMBER_PATTERN.search(final.replace(",", ""))
    if found is None:
        return False
    predicted = float(found.group())
    if predicted < _NUMBER_TOLERANCE and gold < _NUMBER_TOLERANCE:
        return True
    if predicted == 0 or gold == 0:
        return False
    ratio = predicted / gold
    return abs(ratio * 10 ** -round(math.log10(ratio)) - 1) < _NUMBER_TOLERANCE


def short_answer_match(predicted_answer: str, gold_answer: str) -> bool:
    """True if the final answer is the gold yes/no, or names the gold name or phrase.

    A few extra words are fine ("Sam Bankman-Fried (SBF)"), a list of candidates is not.
    """
    predicted, gold = _words(final_answer(predicted_answer)), _words(gold_answer)
    if gold in (["yes"], ["no"]):
        return predicted[:1] == gold
    if len(predicted) > len(gold) + _MAX_EXTRA_WORDS:
        return False
    return any(
        predicted[i : i + len(gold)] == gold for i in range(len(predicted) - len(gold) + 1)
    )


def _words(text: str) -> list[str]:
    words = _WORD_PATTERN.findall(text.lower())
    return [_SAME_WORD.get(word, word) for word in words if word not in _ARTICLES]


def judge_answer(
    question: str, answer: str, relevant_documents: list[str], judge: LLMClient
) -> Verdict | None:
    """Ask `judge` how well `answer` agrees with documents that people marked as relevant.

    Returns None if the judge fails or replies with something else than a score. A missing
    judgement must not look like a bad answer.
    """
    prompt = build_judge_prompt(question, relevant_documents, answer)
    try:
        reply = judge.complete(prompt, system_prompt=JUDGE_SYSTEM_PROMPT, max_new_tokens=10)
    except LLMGenerationError as error:
        logger.warning("No judgement of the answer to '%s': %s", question[:80], error)
        return None
    # Judges like to explain a bad score, so only the first word has to be the score.
    first_word = reply.text.split(maxsplit=1)[0].rstrip(".,:") if reply.text.strip() else ""
    if first_word not in _JUDGE_SCORES:
        logger.warning("Not a score for the answer to '%s': %r", question[:80], reply.text)
        return None
    return Verdict(_JUDGE_SCORES[first_word], reply.prompt_tokens, reply.completion_tokens)
