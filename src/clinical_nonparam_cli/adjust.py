"""Multiple-comparison p-value adjustments (Holm, Bonferroni, BH)."""

from __future__ import annotations

from typing import List, Sequence


def _check(pvalues: Sequence[float]) -> List[float]:
    out = []
    for p in pvalues:
        if p < 0.0 or p > 1.0:
            raise ValueError("p-values must lie in [0, 1]")
        out.append(float(p))
    return out


def bonferroni(pvalues: Sequence[float]) -> List[float]:
    ps = _check(pvalues)
    m = len(ps)
    return [min(1.0, p * m) for p in ps]


def holm(pvalues: Sequence[float]) -> List[float]:
    ps = _check(pvalues)
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * ps[idx]
        running = max(running, val)
        adjusted[idx] = min(1.0, running)
    return adjusted


def bh(pvalues: Sequence[float]) -> List[float]:
    """Benjamini-Hochberg FDR-adjusted p-values."""
    ps = _check(pvalues)
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adjusted = [0.0] * m
    running = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = ps[idx] * m / (rank + 1)
        running = min(running, val)
        adjusted[idx] = min(1.0, running)
    return adjusted


def adjust(pvalues: Sequence[float], method: str = "holm") -> List[float]:
    method = method.lower()
    if method in ("none", "raw"):
        return _check(pvalues)
    if method == "bonferroni":
        return bonferroni(pvalues)
    if method == "holm":
        return holm(pvalues)
    if method in ("bh", "fdr", "benjamini-hochberg"):
        return bh(pvalues)
    raise ValueError(f"unknown adjustment method: {method}")
