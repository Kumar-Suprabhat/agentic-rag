"""Stratified sampling utility shared by golden-dataset freezing and
evaluation-time subsampling (see README, "Experimental Design").
"""

from __future__ import annotations

import random
from collections.abc import Callable

from agentic_rag.domain.query import Query, QueryType


def stratified_sample(
    queries: list[Query], max_total: int, group_key: Callable[[Query], str], random_seed: int
) -> list[Query]:
    """Sample down to at most `max_total` queries, preserving each group's proportion.

    Grouping (rather than a plain random sample) guarantees small/rare groups
    (e.g. a minority query type, or a small dataset) survive the subsample
    instead of being drowned out by the largest group.

    Args:
        queries: the full query list to sample from.
        max_total: the maximum number of queries to return.
        group_key: assigns each query to a stratum, e.g. `lambda q: q.source.value`.
        random_seed: seed for the deterministic shuffle within each group.
    """
    if len(queries) <= max_total:
        return list(queries)

    rng = random.Random(random_seed)
    queries_by_group: dict[str, list[Query]] = {}
    for query in queries:
        queries_by_group.setdefault(group_key(query), []).append(query)

    sample_fraction = max_total / len(queries)
    sampled: list[Query] = []
    for group_queries in queries_by_group.values():
        rng.shuffle(group_queries)
        take = max(1, round(len(group_queries) * sample_fraction))
        sampled.extend(group_queries[:take])
    return sampled


def sample_for_answers(
    queries: list[Query],
    *,
    with_gold: int,
    unanswerable: int,
    without_gold: int,
    random_seed: int = 42,
) -> list[Query]:
    """Choose the questions that get a written answer, a fixed number of each kind per dataset.

    A proportional sample would give the largest dataset most of the places. A
    larger sample always contains the smaller one, so a run can be extended.

    Args:
        with_gold: answerable questions with a gold answer, per dataset.
        unanswerable: questions whose correct answer is a refusal, per dataset.
        without_gold: questions that only a judge can score, per dataset.
    """
    by_kind: dict[tuple[str, int], list[Query]] = {}
    for query in queries:
        if query.query_type == QueryType.NULL:
            limit = unanswerable
        else:
            limit = without_gold if query.gold_answer is None else with_gold
        kind = f"{query.source.value}/{query.query_type == QueryType.NULL}"
        by_kind.setdefault((kind, limit), []).append(query)

    sampled: list[Query] = []
    for (_, limit), group in by_kind.items():
        shuffled = sorted(group, key=lambda query: query.query_id)
        random.Random(random_seed).shuffle(shuffled)
        sampled.extend(shuffled[:limit])
    return sampled
