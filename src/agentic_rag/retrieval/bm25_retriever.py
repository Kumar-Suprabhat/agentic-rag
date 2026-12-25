"""BM25 sparse retriever (P1): the lexical baseline every pipeline is compared against."""

from __future__ import annotations

import re
import time
from array import array
from collections import Counter
from collections.abc import Mapping, Sequence
from functools import lru_cache

import numpy as np
import snowballstemmer
from scipy import sparse

from agentic_rag.domain.document import Chunk
from agentic_rag.domain.retrieval import RetrievalResult, RetrievalStrategy, ScoredChunk
from agentic_rag.retrieval.base import Retriever

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_STEMMER = snowballstemmer.stemmer("english")
_STOPWORDS = frozenset(
    "a an and are as at be but by can could did do does for from had has have he her his how i "
    "if in into is it its me my no not of on or our s she should so such t that the their then "
    "there these they this to was we were what when where which who will with would you "
    "your".split()
)

# Query expansion (RM3): how many first results to learn from, how many words to
# add, and how much the added words weigh compared to the question's own words.
_FEEDBACK_CHUNKS = 5
_EXPANSION_WORDS = 20
_EXPANSION_WEIGHT = 0.3


@lru_cache(maxsize=500_000)
def _stem(word: str) -> str:
    return _STEMMER.stemWord(word)


def tokenize(text: str) -> list[str]:
    """Split into lowercase word stems without filler words.

    Shared by indexing and querying. This is the standard text analysis of
    published BM25 baselines (Lucene/Anserini).
    """
    return [_stem(word) for word in _TOKEN_PATTERN.findall(text.lower()) if word not in _STOPWORDS]


class Bm25Retriever(Retriever):
    """BM25 over a fixed, in-memory chunk collection, precomputed as a sparse matrix.

    Every search returns distinct documents, each with its best-matching chunk.
    """

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.2, b: float = 0.75) -> None:
        """
        Args:
            chunks: every chunk in the corpus this retriever should search over.
            k1: how quickly repeated words stop adding to the score.
            b: how strongly long chunks are penalised.

        Raises:
            ValueError: if `chunks` is empty, since there would be nothing to index.
        """
        if not chunks:
            raise ValueError("Bm25Retriever requires at least one chunk to index")
        self._chunks = list(chunks)
        self._positions_by_document: dict[str, list[int]] = {}
        for position, chunk in enumerate(self._chunks):
            self._positions_by_document.setdefault(chunk.document_id, []).append(position)
        document_numbers = {doc: number for number, doc in enumerate(self._positions_by_document)}
        self._document_of_chunk = np.array([document_numbers[c.document_id] for c in self._chunks])

        self._vocabulary: dict[str, int] = {}
        word_rows, chunk_columns, counts = array("i"), array("i"), array("i")
        lengths = np.zeros(len(self._chunks), np.float32)
        for position, chunk in enumerate(self._chunks):
            words = tokenize(chunk.text)
            lengths[position] = len(words)
            for word, count in Counter(words).items():
                word_rows.append(self._vocabulary.setdefault(word, len(self._vocabulary)))
                chunk_columns.append(position)
                counts.append(count)

        rows, columns = np.asarray(word_rows), np.asarray(chunk_columns)
        frequency = np.asarray(counts).astype(np.float32)
        total = len(self._chunks)
        chunks_with_word = np.bincount(rows, minlength=len(self._vocabulary))
        self._idf = np.log(
            1 + (total - chunks_with_word + 0.5) / (chunks_with_word + 0.5)
        ).astype(np.float32)
        length_factor = k1 * (1 - b + b * lengths / max(float(lengths.mean()), 1.0))
        weights = self._idf[rows] * frequency * (k1 + 1) / (frequency + length_factor[columns])
        self._weights = sparse.csr_matrix(
            (weights, (rows, columns)), shape=(len(self._vocabulary), total), dtype=np.float32
        )

    @property
    def chunks(self) -> list[Chunk]:
        return self._chunks

    def retrieve(self, query_text: str, query_id: str, top_k: int) -> RetrievalResult:
        start_time = time.perf_counter()
        ranked_chunks = self.search(query_text, top_k)
        return RetrievalResult(
            query_id=query_id,
            strategy=RetrievalStrategy.SPARSE_BM25,
            ranked_chunks=ranked_chunks,
            latency_seconds=time.perf_counter() - start_time,
            trace=[f"BM25 scored {len(self._chunks)} chunks, returned top {len(ranked_chunks)}"],
        )

    def search(
        self, query_text: str, depth: int, document_ids: Sequence[str] | None = None
    ) -> list[ScoredChunk]:
        """Return the best chunk of each of the `depth` best documents.

        Args:
            document_ids: if given, search only these documents.
        """
        word_weights = {word: float(n) for word, n in Counter(tokenize(query_text)).items()}
        return self._best_documents(self._scores(word_weights), depth, document_ids)

    def expanded_search(
        self, query_text: str, first_results: Sequence[ScoredChunk], depth: int
    ) -> list[ScoredChunk]:
        """Search again with extra words taken from the first results (RM3 expansion).

        Helps when a question and its answer use different words for one thing.
        """
        question = Counter(tokenize(query_text))
        feedback = first_results[:_FEEDBACK_CHUNKS]
        if not question or not feedback:
            return []

        total_score = sum(result.score for result in feedback)
        importance: dict[str, float] = {}
        for result in feedback:
            words = tokenize(result.chunk.text)
            for word, count in Counter(words).items():
                share = result.score / total_score * count / len(words)
                importance[word] = importance.get(word, 0.0) + share * self._rarity(word)
        added = dict(Counter(importance).most_common(_EXPANSION_WORDS))

        total_added = sum(added.values())
        word_weights = {
            word: (1 - _EXPANSION_WEIGHT) * count / question.total()
            for word, count in question.items()
        }
        for word, value in added.items():
            word_weights[word] = (
                word_weights.get(word, 0.0) + _EXPANSION_WEIGHT * value / total_added
            )
        return self._best_documents(self._scores(word_weights), depth)

    def _rarity(self, word: str) -> float:
        row = self._vocabulary.get(word)
        return float(self._idf[row]) if row is not None else 0.0

    def _scores(self, word_weights: Mapping[str, float]) -> np.ndarray:
        """Return the BM25 score of every chunk."""
        known = {self._vocabulary[w]: n for w, n in word_weights.items() if w in self._vocabulary}
        if not known:
            return np.zeros(len(self._chunks), np.float32)
        return self._weights[list(known)].T @ np.array(list(known.values()), np.float32)

    def _best_documents(
        self, scores: np.ndarray, depth: int, document_ids: Sequence[str] | None = None
    ) -> list[ScoredChunk]:
        if document_ids is None:
            positions = np.arange(len(scores))
        else:
            allowed = [p for doc in document_ids for p in self._positions_by_document.get(doc, [])]
            positions = np.array(allowed, dtype=int)

        # Look at more chunks than needed, because several can belong to one document.
        wanted = min(depth * 8, len(positions))
        while wanted:
            values = scores[positions]
            best = np.argpartition(-values, wanted - 1)[:wanted]
            best = positions[best[np.argsort(-values[best], kind="stable")]]
            found = self._first_chunk_per_document(best[scores[best] > 0], scores, depth)
            is_complete = wanted == len(positions) or scores[best[-1]] <= 0
            if len(found) == depth or is_complete:
                return found
            wanted = min(wanted * 4, len(positions))
        return []

    def _first_chunk_per_document(
        self, ordered_positions: np.ndarray, scores: np.ndarray, depth: int
    ) -> list[ScoredChunk]:
        position_by_document: dict[int, int] = {}
        for position in ordered_positions:
            position_by_document.setdefault(int(self._document_of_chunk[position]), int(position))
            if len(position_by_document) == depth:
                break
        return [
            ScoredChunk(chunk=self._chunks[position], score=float(scores[position]), rank=rank)
            for rank, position in enumerate(position_by_document.values())
        ]
