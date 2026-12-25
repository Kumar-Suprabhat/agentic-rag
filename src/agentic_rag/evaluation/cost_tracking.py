"""Dollar cost of the language-model calls in an evaluation run.

Cost is computed from token counts with a small price table, so the numbers
stay meaningful if the configured model changes. Self-hosted, local and null
backends are treated as zero marginal cost (self-hosted compute cost is out
of scope for this project's cost comparison).
"""

from __future__ import annotations

_PRICE_PER_1M_TOKENS_USD = {
    "gpt-4o-mini": {"prompt": 0.15, "completion": 0.60},
    "gpt-4.1-mini": {"prompt": 0.40, "completion": 1.60},
}


def cost_in_usd(model_name: str | None, prompt_tokens: int, completion_tokens: int) -> float:
    """Return the price of these tokens, or 0.0 for a model that is not billed per token."""
    prices = _PRICE_PER_1M_TOKENS_USD.get(model_name or "")
    if prices is None:
        return 0.0
    return (prompt_tokens * prices["prompt"] + completion_tokens * prices["completion"]) / 1e6
