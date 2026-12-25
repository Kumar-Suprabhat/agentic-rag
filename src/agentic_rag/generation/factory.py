"""Constructs the configured `LLMClient` implementation from `Settings`."""

from __future__ import annotations

import logging

from agentic_rag.config import Settings
from agentic_rag.generation.llm_client import LLMClient, NullLLMClient
from agentic_rag.generation.openai_client import OpenAIChatClient

logger = logging.getLogger(__name__)


def build_llm_client(settings: Settings) -> LLMClient:
    """Return the `LLMClient` selected by `settings.llm_backend`.

    Backend options:
      ``gemma``  — self-hosted Gemma via Ollama /api/chat (default).
      ``openai`` — OpenAI chat-completions (requires ``OPENAI_API_KEY``).
      ``local``  — local Hugging Face seq2seq model (e.g. flan-t5-base).
      ``null``   — no-op stub; used in tests or retrieval-only workflows.

    Falls back to ``NullLLMClient`` (with a logged warning) if the requested
    backend fails to initialise, so a misconfigured backend never crashes a
    retrieval-only run that never calls generation.
    """
    backend = settings.llm_backend.lower()
    try:
        if backend == "gemma":
            from agentic_rag.generation.gemma_client import GemmaClient

            return GemmaClient(base_url=settings.gemma_base_url, model=settings.gemma_model)

        if backend == "openai":
            if not settings.openai_api_key:
                raise ValueError("LLM_BACKEND=openai requires OPENAI_API_KEY to be set")
            return OpenAIChatClient(api_key=settings.openai_api_key, model=settings.openai_model)

        if backend == "local":
            from agentic_rag.generation.local_transformers_client import LocalTransformersClient

            return LocalTransformersClient(settings.local_generation_model)

        if backend != "null":
            logger.warning("Unrecognised LLM_BACKEND '%s'; falling back to null", backend)

    except Exception:
        logger.exception("Failed to initialise LLM backend '%s'; falling back to null", backend)
        return NullLLMClient()

    return NullLLMClient()


def build_judge_client(settings: Settings) -> OpenAIChatClient | None:
    """Return the model that scores answers without a gold answer, or None if none is set up.

    Raises:
        ValueError: if it is the model that writes the answers. Models rate their own
            answers too highly.
    """
    if not settings.judge_base_url and not settings.openai_api_key:
        return None
    writers = {"openai": settings.openai_model, "gemma": settings.gemma_model}
    if settings.judge_model == writers.get(settings.llm_backend.lower()):
        raise ValueError(
            f"JUDGE_MODEL is the same model that writes the answers ({settings.judge_model})"
        )
    if settings.judge_base_url:
        # Never send the OpenAI key to another server.
        return OpenAIChatClient("not-needed", settings.judge_model, settings.judge_base_url)
    return OpenAIChatClient(settings.openai_api_key or "", settings.judge_model)
