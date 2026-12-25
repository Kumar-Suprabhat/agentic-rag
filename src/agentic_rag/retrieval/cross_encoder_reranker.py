"""Cross-encoder reranking stage shared by P4 (hybrid+rerank) and P5 (agentic).

Two implementations behind one `rerank()` contract: a local model that runs on
the CPU through ONNX Runtime, and a `RemoteCrossEncoderReranker` that offloads
scoring to a GPU HTTP server. The local model is the 8-bit version of the same
cross-encoder, so its scores are close to the remote ones but not identical: run
`agentic-rag calibrate` and `train-router` with the backend you serve with.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol, runtime_checkable

import numpy as np

from agentic_rag.domain.retrieval import ScoredChunk

logger = logging.getLogger(__name__)

_ONNX_FILE = "onnx/model_quint8_avx2.onnx"
_MAX_TOKENS = 320


@runtime_checkable
class RerankerProtocol(Protocol):
    """Shared interface for local and remote cross-encoder rerankers.

    Both `CrossEncoderReranker` (ONNX Runtime in-process) and
    `RemoteCrossEncoderReranker` (GPU HTTP server) satisfy this structurally.
    Returned scores are raw cross-encoder logits. The same question and passage
    always get the same score, whatever else is in the pool.
    """

    def rerank(
        self, query_text: str, candidates: list[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]: ...


def order_by_score(
    candidates: Sequence[ScoredChunk], scores: Sequence[float], top_k: int
) -> list[ScoredChunk]:
    """Return the `top_k` candidates sorted by their new cross-encoder scores."""
    order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
    return [
        ScoredChunk(
            chunk=candidates[i].chunk,
            score=float(scores[i]),
            rank=rank,
            stage_scores={**candidates[i].stage_scores, "cross_encoder": float(scores[i])},
        )
        for rank, i in enumerate(order[:top_k])
    ]


class CrossEncoderReranker:
    """Re-scores a candidate pool with a cross-encoder, jointly encoding query+chunk.

    Runs one pair at a time on several threads. On a CPU this is several times
    faster than batching, because no time is spent on padding.
    """

    def __init__(self, model_name: str) -> None:
        import onnxruntime
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(hf_hub_download(model_name, "tokenizer.json"))
        self._tokenizer.no_padding()
        self._tokenizer.enable_truncation(_MAX_TOKENS)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            hf_hub_download(model_name, _ONNX_FILE), options, providers=["CPUExecutionProvider"]
        )
        self._input_names = {item.name for item in self._session.get_inputs()}
        workers = max(1, (os.cpu_count() or 1) * 2 // 3)  # leave room for other programs
        self._pool = ThreadPoolExecutor(workers)

    def rerank(
        self, query_text: str, candidates: list[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]:
        """Return the `top_k` candidates re-sorted by cross-encoder relevance score."""
        pairs = [(query_text, candidate.chunk.text) for candidate in candidates]
        return order_by_score(candidates, list(self._pool.map(self._score_pair, pairs)), top_k)

    def _score_pair(self, pair: tuple[str, str]) -> float:
        encoded = self._tokenizer.encode(*pair)
        inputs = {
            "input_ids": encoded.ids,
            "attention_mask": encoded.attention_mask,
            "token_type_ids": encoded.type_ids,
        }
        feed = {
            name: np.array([values], np.int64)
            for name, values in inputs.items()
            if name in self._input_names
        }
        return float(self._session.run(None, feed)[0][0][0])


class RemoteCrossEncoderReranker:
    """Offloads cross-encoder scoring to a GPU HTTP server (same `rerank()` contract).

    The server must expose POST /rerank {"query": str, "passages": [str, ...]}
    returning {"scores": [float, ...]} in the same order.
    """

    def __init__(self, base_url: str, model_name: str) -> None:
        self._url = f"{base_url.rstrip('/')}/rerank"
        self._model_name = model_name
        logger.info("RemoteCrossEncoderReranker: %s @ %s", model_name, base_url)

    def _score(self, query_text: str, passages: list[str]) -> list[float]:
        payload = json.dumps(
            {"query": query_text, "passages": passages, "model": self._model_name}
        ).encode()
        req = urllib.request.Request(
            self._url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    return json.loads(resp.read())["scores"]
            except (urllib.error.URLError, OSError) as exc:
                last_exc = exc
                if attempt < 3:
                    time.sleep(2**attempt)
        raise last_exc  # type: ignore[misc]

    def rerank(
        self, query_text: str, candidates: list[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        scores = self._score(query_text, [c.chunk.text for c in candidates])
        return order_by_score(candidates, scores, top_k)


def build_reranker(
    model_name: str, remote_url: str | None = None
) -> RerankerProtocol:
    """Return a local or remote reranker depending on whether a URL is set."""
    if remote_url:
        return RemoteCrossEncoderReranker(base_url=remote_url, model_name=model_name)
    return CrossEncoderReranker(model_name)
