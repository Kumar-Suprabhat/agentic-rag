"""Chooses the text that the answer writer reads, in the same way for every pipeline."""

from __future__ import annotations

from collections.abc import Callable

from agentic_rag.domain.document import Chunk
from agentic_rag.domain.retrieval import RetrievalResult


class ContextBuilder:
    """Gives the best document (nearly) in full, and the best passage of the next ones.

    A short passage often finds the right page without holding the answer itself:
    a table's header and the row that matters can be in two different passages.
    """

    def __init__(
        self,
        chunks_of_document: Callable[[str], list[Chunk]],
        max_documents: int = 5,
        best_document_words: int = 900,
    ) -> None:
        self._chunks_of_document = chunks_of_document
        self._max_documents = max_documents
        self._best_document_words = best_document_words

    def build(self, result: RetrievalResult) -> list[str]:
        best_passages: dict[str, Chunk] = {}
        for scored in result.ranked_chunks:
            best_passages.setdefault(scored.chunk.document_id, scored.chunk)
        passages = list(best_passages.values())[: self._max_documents]
        if not passages:
            return []
        return [self._read_around(passages[0]), *(chunk.text for chunk in passages[1:])]

    def _read_around(self, best: Chunk) -> str:
        """Add the passages before and after `best`, nearest first, up to the word limit."""
        nearest_first = sorted(
            self._chunks_of_document(best.document_id),
            key=lambda chunk: (abs(chunk.position - best.position), chunk.position),
        )
        chosen: list[Chunk] = []
        words = 0
        for chunk in nearest_first:
            words += len(chunk.text.split())
            if chosen and words > self._best_document_words:
                break
            chosen.append(chunk)
        return "\n".join(chunk.text for chunk in sorted(chosen, key=lambda c: c.position))
