"""Prompt templates used by the answer generator and the agentic pipeline.

Kept as plain string-formatting functions (no Jinja/templating dependency)
since every prompt here is short and has a fixed shape.
"""

from __future__ import annotations

ABSTENTION_MARKER = "INSUFFICIENT_CONTEXT"
_FINAL_ANSWER_LABEL = "ANSWER:"

ANSWER_SYSTEM_PROMPT = (
    "You are a precise question-answering assistant. Answer using ONLY the "
    "provided context. If you are given a statement instead of a question, say whether "
    "the context supports or contradicts it, and why. If you are given only a topic, "
    "say what the context reports about it. If the context does not contain the answer, "
    f'or nothing about the topic, respond exactly with "{ABSTENTION_MARKER}" and nothing else. '
    "Be concise: at most three sentences."
)

NUMERIC_ANSWER_SYSTEM_PROMPT = (
    "You are a precise financial analyst. Find the figures the question needs in the "
    "provided context, using ONLY that context. Write the calculation in at most three "
    "short lines, if one is needed. Then end with one line in exactly this form:\n"
    f"{_FINAL_ANSWER_LABEL} <the number>\n"
    "If the context does not contain the figures, that line must be:\n"
    f"{_FINAL_ANSWER_LABEL} {ABSTENTION_MARKER}"
)

SHORT_ANSWER_SYSTEM_PROMPT = (
    "You are a careful news analyst. Answer using ONLY the provided context. Compare what "
    "the named articles say in at most three short sentences. Then end with one line in "
    "exactly this form:\n"
    f"{_FINAL_ANSWER_LABEL} <Yes, No, or the name or short phrase that is asked for>\n"
    "If the context does not contain what the question needs, that line must be:\n"
    f"{_FINAL_ANSWER_LABEL} {ABSTENTION_MARKER}"
)

JUDGE_SYSTEM_PROMPT = (
    "You check answers written by another system. You get a question, documents that human "
    "experts marked as relevant to it, and the answer. Score the answer:\n"
    "  1   - it answers the question and agrees with the documents\n"
    "  0.5 - it answers only part of the question, or leaves out a key point\n"
    "  0   - it contradicts the documents, does not answer, or is about something else\n"
    "Extra correct detail is not a mistake. "
    "Respond with ONLY the score: 0, 0.5 or 1. No explanation."
)


def final_answer(text: str) -> str:
    """Return what follows the last "ANSWER:" label, or the last line if there is no label."""
    label = text.upper().rfind(_FINAL_ANSWER_LABEL)
    if label >= 0:
        return text[label + len(_FINAL_ANSWER_LABEL) :].strip()
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[-1].strip() if lines else ""


def build_answer_prompt(question: str, context_chunks: list[str]) -> str:
    """Build the final generation prompt from the retrieved context chunks."""
    numbered_context = "\n\n".join(f"[{i + 1}] {chunk}" for i, chunk in enumerate(context_chunks))
    return f"Context:\n{numbered_context}\n\nQuestion: {question}\nAnswer:"


def build_judge_prompt(question: str, relevant_documents: list[str], answer: str) -> str:
    """Build the prompt that asks another model to score an answer."""
    documents = "\n\n".join(f"[{i + 1}] {text}" for i, text in enumerate(relevant_documents))
    return f"Relevant documents:\n{documents}\n\nQuestion: {question}\n\nAnswer: {answer}\n\nScore:"


RELEVANCE_GRADING_SYSTEM_PROMPT = (
    "You grade whether a passage can answer a question. Respond with exactly "
    'one word: "RELEVANT" or "IRRELEVANT".'
)


def build_relevance_grading_prompt(question: str, passage: str) -> str:
    """Build the prompt the (optional) LLM-backed relevance grader sends per passage."""
    return f'Question: "{question}"\nPassage: "{passage}"\nGrading:'


QUERY_REWRITE_SYSTEM_PROMPT = (
    "You rewrite search queries to improve retrieval recall. Given a question "
    "that initial retrieval failed on, produce ONE alternative phrasing that "
    "preserves the original meaning but uses different wording and synonyms. "
    "Respond with only the rewritten query."
)


def build_query_rewrite_prompt(question: str) -> str:
    """Build the prompt the agentic pipeline's corrective query rewriter sends."""
    return f"Original question: {question}\nRewritten question:"
