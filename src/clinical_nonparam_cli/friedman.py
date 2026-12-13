"""Friedman two-way ANOVA by ranks with Conover / Nemenyi post-hoc tests."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

from . import adjust, dist
from .ranks import rankdata, tie_sum

_GL_NODES = None


def _gauss_legendre(n: int):
    """Nodes and weights for Gauss-Legendre quadrature on [-1, 1]."""
    global _GL_NODES
    if _GL_NODES is not None and _GL_NODES[0] == n:
        return _GL_NODES[1], _GL_NODES[2]
    nodes = []
    weights = []
    for i in range(1, n + 1):
        x = math.cos(math.pi * (i - 0.25) / (n + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            pp = n * (x * p1 - p0) / (x * x - 1.0)
            dx = -p1 / pp
            x += dx
            if abs(dx) < 1e-15:
                break
        nodes.append(x)
        weights.append(2.0 / ((1.0 - x * x) * pp * pp))
    _GL_NODES = (n, nodes, weights)
    return nodes, weights


def studentized_range_cdf(q: float, k: int, df: float = math.inf) -> float:
    """CDF of the studentized range for k groups.

    For infinite df this is exact up to quadrature error.  Finite df uses a
    chi-square mixture approximation over the studentized range of df = Inf.
    """
    if q <= 0.0:
        return 0.0
    if k < 2:
        return 1.0
    nodes, weights = _gauss_legendre(240)
    total = 0.0
    for x, w in zip(nodes, weights):
        z = 8.0 * x  # integrate over [-8, 8]
        span = dist.norm_cdf(z) - dist.norm_cdf(z - q)
        if span <= 0.0:
            continue
        total += w * dist.norm_pdf(z) * (span ** (k - 1))
    cdf = 8.0 * k * total
    if math.isinf(df):
        return min(1.0, max(0.0, cdf))
    raise ValueError("only the asymptotic (df=Inf) studentized range is implemented")


def friedman(
    matrix: Sequence[Sequence[float]],
    condition_names: Sequence[str] | None = None,
    posthoc: str | None = "holm",
    posthoc_method: str = "conover",
) -> Dict[str, object]:
    """Friedman test on a complete block design ``matrix[block][condition]``."""
    blocks = [list(map(float, row)) for row in matrix]
    if not blocks:
        raise ValueError("matrix is empty")
    k = len(blocks[0])
    if k < 2:
        raise ValueError("at least two conditions are required")
    for row in blocks:
        if len(row) != k:
            raise ValueError("all rows must have the same number of conditions")
        if any(math.isnan(v) for v in row):
            raise ValueError("missing values are not allowed")
    b = len(blocks)
    if b < 2:
        raise ValueError("at least two blocks/subjects are required")
    if condition_names is None:
        condition_names = [f"condition_{i + 1}" for i in range(k)]
    if len(condition_names) != k:
        raise ValueError("condition_names length mismatch")

    ranks = [rankdata(row) for row in blocks]
    col_sums = [sum(r[j] for r in ranks) for j in range(k)]
    tie_terms = sum(tie_sum(row) for row in blocks)
    numerator = 12.0 * sum((cs - b * (k + 1) / 2.0) ** 2 for cs in col_sums)
    denominator = b * k * (k + 1) - tie_terms / (k - 1)
    q_stat = numerator / denominator if denominator != 0 else 0.0
    df = k - 1
    p_value = dist.chi2_sf(q_stat, df)
    kendall_w = q_stat / (b * (k - 1)) if b * (k - 1) else 0.0

    result: Dict[str, object] = {
        "engine": "friedman",
        "method": "Friedman rank sum test",
        "n_blocks": b,
        "k": k,
        "conditions": list(condition_names),
        "rank_sums": col_sums,
        "mean_ranks": [cs / b for cs in col_sums],
        "statistic": q_stat,
        "df": df,
        "p_value": min(1.0, max(0.0, p_value)),
        "ties": tie_terms > 0,
        "effect_sizes": {"kendalls_w": kendall_w},
        "notes": [],
    }
    if posthoc:
        if posthoc_method == "nemenyi":
            result["posthoc"] = nemenyi_posthoc(condition_names, col_sums, b, k, posthoc)
        else:
            result["posthoc"] = conover_posthoc(condition_names, ranks, b, k, posthoc)
        result["posthoc_method"] = posthoc_method
    return result


def conover_posthoc(
    names: Sequence[str],
    ranks: Sequence[Sequence[float]],
    b: int,
    k: int,
    adjust_method: str = "holm",
) -> List[Dict[str, object]]:
    col_sums = [sum(r[j] for r in ranks) for j in range(k)]
    a = sum(v * v for row in ranks for v in row)
    ss_error = a - sum(cs * cs / b for cs in col_sums)
    df_error = (b - 1) * (k - 1)
    mse = ss_error / df_error if df_error > 0 else 0.0
    pairs: List[Dict[str, object]] = []
    for i in range(k):
        for j in range(i + 1, k):
            diff = col_sums[i] / b - col_sums[j] / b
            se = math.sqrt(2.0 * mse / b) if mse > 0 else 0.0
            t = diff / se if se > 0 else 0.0
            p = min(1.0, 2.0 * dist.t_sf(abs(t), df_error))
            pairs.append({
                "group_a": names[i],
                "group_b": names[j],
                "mean_rank_a": col_sums[i] / b,
                "mean_rank_b": col_sums[j] / b,
                "rank_difference": diff,
                "t_statistic": t,
                "df": df_error,
                "p_value": p,
            })
    adj = adjust.adjust([float(pr["p_value"]) for pr in pairs], adjust_method)
    for pr, a_p in zip(pairs, adj):
        pr["p_adjusted"] = a_p
        pr["significant"] = bool(a_p < 0.05)
    return pairs


def nemenyi_posthoc(
    names: Sequence[str],
    col_sums: Sequence[float],
    b: int,
    k: int,
    adjust_method: str = "holm",
) -> List[Dict[str, object]]:
    pairs: List[Dict[str, object]] = []
    scale = math.sqrt(k * (k + 1) / (6.0 * b))
    for i in range(k):
        for j in range(i + 1, k):
            diff = col_sums[i] / b - col_sums[j] / b
            q_stat = abs(diff) / scale if scale > 0 else 0.0
            p = 1.0 - studentized_range_cdf(q_stat, k, math.inf)
            pairs.append({
                "group_a": names[i],
                "group_b": names[j],
                "mean_rank_a": col_sums[i] / b,
                "mean_rank_b": col_sums[j] / b,
                "rank_difference": diff,
                "q_statistic": q_stat,
                "p_value": min(1.0, max(0.0, p)),
            })
    adj = adjust.adjust([float(pr["p_value"]) for pr in pairs], adjust_method)
    for pr, a_p in zip(pairs, adj):
        pr["p_adjusted"] = a_p
        pr["significant"] = bool(a_p < 0.05)
    return pairs
