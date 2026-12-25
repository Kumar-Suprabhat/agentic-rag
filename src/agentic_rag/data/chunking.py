"""Chunking strategies that turn a `Document` into a list of `Chunk`s.

Chunking policy is frozen per dataset source (README, "Practical dataset
notes"): every document is split into overlapping windows that fit the
embedding model's 256-token reading limit. Prose is split between sentences,
and T2-RAGBench finance pages also between table rows.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from agentic_rag.domain.document import Chunk, DatasetSource, Document

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_LINE_OR_SENTENCE_BOUNDARY = re.compile(r"\n+|(?<=[.!?])\s+")

# Numbers use more tokens per word than prose, so table chunks hold fewer words.
_TABLE_TARGET_WORDS = 130


class Chunker(ABC):
    """Splits one `Document` into an ordered list of `Chunk`s."""

    @abstractmethod
    def chunk(self, document: Document) -> list[Chunk]:
        """Return the chunks for `document`, in reading order."""


class SentenceWindowChunker(Chunker):
    """Groups consecutive sentences into fixed-size, overlapping windows.

    A sentence-aware splitter avoids cutting a sentence in half at a chunk
    boundary, which would otherwise hand the reranker/generator a dangling
    clause with little standalone meaning. Every chunk starts with a header
    that names its document, so it can be understood on its own.
    """

    def __init__(
        self, target_words: int = 180, overlap_sentences: int = 1, keep_lines: bool = False
    ) -> None:
        """
        Args:
            target_words: approximate word budget per chunk before a new one starts.
            overlap_sentences: trailing sentences repeated at the start of the
                next chunk, so context isn't lost at a chunk boundary.
            keep_lines: also split at line breaks, and keep them in the chunk
                text. Used for pages with tables, where each line is a row.

        Raises:
            ValueError: if either number is out of range.
        """
        if target_words <= 0:
            raise ValueError("target_words must be positive")
        if overlap_sentences < 0:
            raise ValueError("overlap_sentences cannot be negative")
        self._target_words = target_words
        self._overlap_sentences = overlap_sentences
        self._keep_lines = keep_lines

    def chunk(self, document: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        current_sentences: list[str] = []
        current_word_count = 0
        has_new_text = False

        for sentence in self._split_sentences(document.text):
            current_sentences.append(sentence)
            current_word_count += len(sentence.split())
            has_new_text = True
            if current_word_count >= self._target_words:
                chunks.append(self._build_chunk(document, current_sentences, len(chunks)))
                current_sentences = self._overlap(current_sentences)
                current_word_count = sum(len(s.split()) for s in current_sentences)
                has_new_text = False

        if has_new_text:
            chunks.append(self._build_chunk(document, current_sentences, len(chunks)))
        return chunks

    def _overlap(self, sentences: list[str]) -> list[str]:
        repeated = sentences[-self._overlap_sentences :] if self._overlap_sentences else []
        # A long block of table cells is not worth repeating.
        if self._keep_lines and sum(len(s.split()) for s in repeated) >= self._target_words // 3:
            return []
        return repeated

    def _build_chunk(self, document: Document, sentences: list[str], position: int) -> Chunk:
        body = ("\n" if self._keep_lines else " ").join(sentences)
        return Chunk(
            chunk_id=f"{document.document_id}::chunk{position}",
            document_id=document.document_id,
            source=document.source,
            text=f"{_header(document)}{body}".strip(),
            position=position,
            metadata=dict(document.metadata),
        )

    def _split_sentences(self, text: str) -> list[str]:
        boundary = _LINE_OR_SENTENCE_BOUNDARY if self._keep_lines else _SENTENCE_BOUNDARY
        return [s.strip() for s in boundary.split(text.strip()) if s.strip()]


def _header(document: Document) -> str:
    """Name the document: its title, and for news also the publisher and year."""
    lines = [document.title] if document.title else []
    if document.source == DatasetSource.MULTIHOP_RAG:
        details = [document.metadata.get("entity"), document.metadata.get("year")]
        lines.append(", ".join(detail for detail in details if detail))
    return "".join(f"{line}\n" for line in lines if line)


def build_chunker_for_source(source: DatasetSource) -> Chunker:
    """Return the frozen chunking policy for `source` (README, "Practical dataset notes")."""
    if source == DatasetSource.T2_RAGBENCH:
        return SentenceWindowChunker(target_words=_TABLE_TARGET_WORDS, keep_lines=True)
    return SentenceWindowChunker()
