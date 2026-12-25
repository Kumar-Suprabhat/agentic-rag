"""Paired bootstrap statistics for comparing two pipelines' per-query scores.

Follows the research doc's methodology (section 5.4): paired bootstrap
resampling over queries, with Bonferroni correction available when comparing
more than one pair of pipelines at once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_BATCH = 500


@dataclass(frozen=True, slots=True)
class BootstrapComparison:
    """The result of comparing two pipelines' per-query scores via paired bootstrap."""

    mean_difference: float
    confidence_interval_low: float
    confidence_interval_high: float
    p_value: float
    num_resamples: int


def paired_bootstrap_comparison(
    scores_a: list[float],
    scores_b: list[float],
    num_resamples: int = 10_000,
    confidence_level: float = 0.95,
    random_seed: int = 42,
) -> BootstrapComparison:
    """Compare `scores_a` (e.g. the agentic pipeline) against `scores_b` (a baseline).

    Both lists must hold the same per-query metric aligned by query: index
    `i` in `scores_a` and `scores_b` must refer to the same query.

    Raises:
        ValueError: if the two score lists differ in length, or are empty.
    """
    return compare_mean_of_groups(
        [(scores_a, scores_b)], num_resamples, confidence_level, random_seed
    )


def compare_mean_of_groups(
    groups: list[tuple[list[float], list[float]]],
    num_resamples: int = 10_000,
    confidence_level: float = 0.95,
    random_seed: int = 42,
) -> BootstrapComparison:
    """Compare the mean over groups (datasets), where every group has the same weight.

    Each item holds one dataset's scores of the two pipelines, aligned by query.
    Queries are resampled within their own dataset.

    Raises:
        ValueError: if a pair of score lists differs in length, or is empty.
    """
    rng = np.random.default_rng(random_seed)
    observed = 0.0
    resampled = np.zeros(num_resamples)
    for scores_a, scores_b in groups:
        if len(scores_a) != len(scores_b):
            raise ValueError("scores_a and scores_b must have the same length (paired per query)")
        if not scores_a:
            raise ValueError("cannot bootstrap an empty sample")
        differences = np.asarray(scores_a) - np.asarray(scores_b)
        observed += float(differences.mean()) / len(groups)
        resampled += _resampled_means(differences, num_resamples, rng) / len(groups)

    tail = (1.0 - confidence_level) / 2
    low, high = np.quantile(resampled, [tail, 1.0 - tail])
    # Two-sided bootstrap p-value: how often the resampled difference crosses
    # zero relative to the observed direction. Counting the observed sample too
    # keeps it above zero, which a finite number of resamples cannot show.
    crossings = int((resampled <= 0).sum() if observed > 0 else (resampled >= 0).sum())
    return BootstrapComparison(
        mean_difference=observed,
        confidence_interval_low=float(low),
        confidence_interval_high=float(high),
        p_value=min(1.0, 2.0 * (crossings + 1) / (num_resamples + 1)),
        num_resamples=num_resamples,
    )


def _resampled_means(
    values: np.ndarray, num_resamples: int, rng: np.random.Generator
) -> np.ndarray:
    means = [
        values[rng.integers(0, len(values), size=(min(_BATCH, num_resamples - start), len(values)))]
        .mean(axis=1)
        for start in range(0, num_resamples, _BATCH)
    ]
    return np.concatenate(means)


def bonferroni_correct(p_values: list[float]) -> list[float]:
    """Apply Bonferroni correction for `len(p_values)` simultaneous comparisons."""
    correction_factor = len(p_values)
    return [min(1.0, p * correction_factor) for p in p_values]
