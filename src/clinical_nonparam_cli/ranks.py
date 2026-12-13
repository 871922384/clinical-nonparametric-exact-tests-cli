"""Ranking utilities with average ties and tie corrections."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, List, Sequence, Tuple


def rankdata(values: Sequence[float]) -> List[float]:
    """Average ranks (1-based), matching R's ``rank()``."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def tie_groups(values: Sequence[float]) -> List[int]:
    """Sizes of tied groups (only groups with size > 1 are returned)."""
    counts = Counter(values)
    return [c for c in counts.values() if c > 1]


def tie_sum(values: Sequence[float]) -> int:
    """sum(t^3 - t) over tied groups, used in tie-corrected variances."""
    return sum(c ** 3 - c for c in tie_groups(values))


def has_ties(values: Sequence[float]) -> bool:
    return len(set(values)) != len(values)


def signed_rank_sum(diffs: Sequence[float]) -> Tuple[float, int, List[float], List[float]]:
    """Return (V, n_nonzero, nonzero_diffs, ranks_of_abs)."""
    nonzero = [d for d in diffs if d != 0.0]
    ranks = rankdata([abs(d) for d in nonzero])
    v = sum(r for r, d in zip(ranks, nonzero) if d > 0)
    return v, len(nonzero), nonzero, ranks
