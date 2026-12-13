"""Kruskal-Wallis H test with Dunn post-hoc comparisons."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

from . import adjust, dist
from .ranks import rankdata, tie_sum


def kruskal_wallis(
    groups: Dict[str, Sequence[float]],
    posthoc: str | None = "holm",
    alternative: str = "two-sided",
) -> Dict[str, object]:
    """Kruskal-Wallis rank-sum test for >= 2 independent groups."""
    names = list(groups.keys())
    if len(names) < 2:
        raise ValueError("at least two groups are required")
    data: List[float] = []
    labels: List[int] = []
    sizes: List[int] = []
    for idx, name in enumerate(names):
        vals = [float(v) for v in groups[name]]
        if not vals:
            raise ValueError(f"group {name!r} is empty")
        data.extend(vals)
        labels.extend([idx] * len(vals))
        sizes.append(len(vals))
    n = len(data)
    k = len(names)
    if n < 2:
        raise ValueError("not enough observations")

    ranks = rankdata(data)
    rank_sums = [0.0] * k
    for r, g in zip(ranks, labels):
        rank_sums[g] += r
    tie_term = tie_sum(data)
    s = sum(rs * rs / ni for rs, ni in zip(rank_sums, sizes))
    tie_denom = 1.0 - tie_term / (n ** 3 - n)
    if tie_denom == 0.0:
        h = 0.0
    else:
        h = (12.0 * s / (n * (n + 1)) - 3.0 * (n + 1)) / tie_denom
    df = k - 1
    p_value = dist.chi2_sf(h, df)

    epsilon_sq = h * (n + 1) / (n * n - 1) if n > 1 else 0.0
    eta_h_sq = (h - k + 1) / (n - k) if n > k else 0.0

    result: Dict[str, object] = {
        "engine": "kruskal",
        "method": "Kruskal-Wallis rank sum test",
        "n": n,
        "k": k,
        "groups": names,
        "group_sizes": sizes,
        "group_rank_sums": rank_sums,
        "group_mean_ranks": [rs / ni for rs, ni in zip(rank_sums, sizes)],
        "group_medians": [float(_median(sorted(groups[name]))) for name in names],
        "statistic": h,
        "df": df,
        "p_value": min(1.0, max(0.0, p_value)),
        "ties": tie_term > 0,
        "effect_sizes": {
            "epsilon_squared": epsilon_sq,
            "eta_h_squared": eta_h_sq,
        },
        "notes": [],
    }
    if posthoc:
        result["posthoc"] = dunn_test(
            names, sizes, rank_sums, n, tie_term, method=posthoc,
            alternative=alternative,
        )
    return result


def _median(sorted_vals: Sequence[float]) -> float:
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("median of empty")
    if n % 2:
        return float(sorted_vals[n // 2])
    return 0.5 * (sorted_vals[n // 2 - 1] + sorted_vals[n // 2])


def dunn_test(
    names: Sequence[str],
    sizes: Sequence[int],
    rank_sums: Sequence[float],
    n: int,
    tie_term: int,
    method: str = "holm",
    alternative: str = "two-sided",
) -> List[Dict[str, object]]:
    """All-pairwise Dunn (1964) z-tests with multiplicity adjustment."""
    sigma_sq = n * (n + 1) / 12.0 - tie_term / (12.0 * (n - 1))
    pairs: List[Dict[str, object]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            mean_i = rank_sums[i] / sizes[i]
            mean_j = rank_sums[j] / sizes[j]
            se = math.sqrt(sigma_sq * (1.0 / sizes[i] + 1.0 / sizes[j]))
            z = (mean_i - mean_j) / se if se > 0 else 0.0
            if alternative == "two-sided":
                p = min(1.0, 2.0 * dist.norm_sf(abs(z)))
            elif alternative == "greater":
                p = dist.norm_sf(z)
            else:
                p = dist.norm_cdf(z)
            pairs.append({
                "group_a": names[i],
                "group_b": names[j],
                "mean_rank_a": mean_i,
                "mean_rank_b": mean_j,
                "rank_difference": mean_i - mean_j,
                "z_statistic": z,
                "p_value": p,
            })
    raw = [float(pr["p_value"]) for pr in pairs]
    adj = adjust.adjust(raw, method)
    for pr, a in zip(pairs, adj):
        pr["p_adjusted"] = a
        pr["significant"] = bool(a < 0.05)
    return pairs
