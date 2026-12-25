"""Decides which extra searches a question needs (first step of the learned-router agent).

Keyword and semantic search always run. When a question names a publisher or a
company from the corpus, the agent also looks inside that source's documents
only. Rules, not a model: planning takes about a millisecond.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from agentic_rag.domain.document import Chunk

_TOKEN = re.compile(r"[A-Za-z0-9]+")
_TRAILING_JOINER = re.compile(r"(?:[\s,;]|\band\b)+$")
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_LEGAL_SUFFIXES = frozenset(
    "inc incorporated corp corporation co company companies ltd limited plc llc lp sa nv ag se "
    "group holdings holding international".split()
)
_MAX_LOOKUPS = 4


@dataclass(frozen=True, slots=True)
class Lookup:
    """Search for `query`, but only in the documents of `entity`."""

    entity: str
    query: str


@dataclass(frozen=True, slots=True)
class SearchPlan:
    """What the agent will do for one question, beyond the searches that always run."""

    question: str
    lookups: tuple[Lookup, ...] = ()
    years: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _Mention:
    entity: str
    start: int
    end: int


class QuestionPlanner:
    """Recognises the corpus's own publishers and companies in a question."""

    def __init__(self, chunks: Iterable[Chunk]) -> None:
        """
        Args:
            chunks: the corpus. Names come from each chunk's `entity` metadata.
        """
        documents_by_entity: dict[str, dict[str, None]] = {}
        for chunk in chunks:
            if entity := chunk.metadata.get("entity"):
                documents_by_entity.setdefault(entity, {}).setdefault(chunk.document_id)
        # Different spellings of one name ("Intel", "INTEL CORP") share a key.
        self._entities_by_key: dict[tuple[str, ...], list[str]] = {}
        self._documents_by_key: dict[tuple[str, ...], list[str]] = {}
        for entity, document_ids in documents_by_entity.items():
            if key := _name_key(entity):
                self._entities_by_key.setdefault(key, []).append(entity)
                self._documents_by_key.setdefault(key, []).extend(document_ids)
        self._longest_name = max((len(key) for key in self._entities_by_key), default=0)

    def document_ids_of(self, entity: str) -> list[str]:
        """Return the documents of an entity, including its other spellings."""
        return self._documents_by_key.get(_name_key(entity), [])

    def plan(self, question: str) -> SearchPlan:
        mentions = self._find_mentions(question)
        lookups = [
            Lookup(mention.entity, _clause_about(question, mentions, number))
            for number, mention in enumerate(mentions)
        ]
        years = tuple(dict.fromkeys(_YEAR.findall(question)))
        return SearchPlan(question, tuple(lookups[:_MAX_LOOKUPS]), years)

    def _find_mentions(self, question: str) -> list[_Mention]:
        """Find known names in the question, preferring the longest match."""
        tokens = [(m.group().lower(), m.start(), m.end()) for m in _TOKEN.finditer(question)]
        mentions: list[_Mention] = []
        position = 0
        while position < len(tokens):
            for size in range(min(self._longest_name, len(tokens) - position), 0, -1):
                window = tokens[position : position + size]
                entities = self._entities_by_key.get(tuple(word for word, _, _ in window))
                start, end = window[0][1], window[-1][2]
                # Names are capitalised. This keeps "a target price" from matching "Target".
                if entities and any(character.isupper() for character in question[start:end]):
                    mentions.append(_Mention(entities[0], start, end))
                    position += size
                    break
            else:
                position += 1
        return mentions


def _name_key(name: str) -> tuple[str, ...]:
    words = [word.lower() for word in _TOKEN.findall(name)]
    while len(words) > 1 and words[-1] in _LEGAL_SUFFIXES:
        words.pop()
    if len(words) > 2 and words[0] == "the":  # keep "The Age", which is not just "age"
        words.pop(0)
    return tuple(words)


def _clause_about(question: str, mentions: list[_Mention], number: int) -> str:
    """Return the part of the question that is about one mention.

    "Does the Wired article on X agree with the Verge article on Y?" becomes one
    search per article, instead of two searches for a mixture of X and Y.
    """
    if len({mention.entity for mention in mentions}) < 2:
        return question
    end = mentions[number + 1].start if number + 1 < len(mentions) else len(question)
    return _TRAILING_JOINER.sub("", question[mentions[number].start : end])
