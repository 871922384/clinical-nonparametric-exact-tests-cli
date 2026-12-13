"""Two-sample Wilcoxon-Mann-Whitney rank-sum test with Hodges-Lehmann shift."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from . import dist, exactdist
from .ranks import rankdata, tie_sum

MAX_EXACT_N = 60


def _median_sorted(values: Sequence[float]) -> float:
    n = len(values)
    if n == 0:
        raise ValueError("median of empty sequence")
    if n % 2 == 1:
        return float(values[n // 2])
    return 0.5 * (values[n // 2 - 1] + values[n // 2])


def _pairwise_diffs(x: Sequence[float], y: Sequence[float]) -> List[float]:
    return sorted(xi - yj for xi in x for yj in y)


def _w_two_sample(x: Sequence[float], y: Sequence[float], d: float, correct: bool,
                  alternative: str) -> float:
    """R's ``W(d)`` used to build the asymptotic Hodges-Lehmann CI."""
    n1 = len(x)
    n2 = len(y)
    combined = [xi - d for xi in x] + list(y)
    ranks = rankdata(combined)
    tsum = tie_sum(combined)
    N = n1 + n2
    dz = sum(ranks[:n1]) - n1 * (n1 + 1) / 2.0 - n1 * n2 / 2.0
    if correct:
        if alternative == "two-sided":
            corr = 0.5 if dz > 0 else (-0.5 if dz < 0 else 0.0)
        elif alternative == "greater":
            corr = 0.5
        else:
            corr = -0.5
    else:
        corr = 0.0
    sigma = math.sqrt((n1 * n2 / 12.0) * ((N + 1) - tsum / (N * (N - 1))))
    if sigma == 0.0:
        return math.inf if dz > 0 else (-math.inf if dz < 0 else 0.0)
    return (dz - corr) / sigma


def _root_two_sample(x: Sequence[float], y: Sequence[float], zq: float,
                     correct: bool, alternative: str) -> float:
    mumin = min(x) - max(y)
    mumax = max(x) - min(y)
    if mumin == mumax:
        return mumin
    f_lo = _w_two_sample(x, y, mumin, correct, alternative) - zq
    f_hi = _w_two_sample(x, y, mumax, correct, alternative) - zq
    if f_lo <= 0.0:
        return mumin
    if f_hi >= 0.0:
        return mumax
    lo, hi = mumin, mumax
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _w_two_sample(x, y, mid, correct, alternative) - zq > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-14 * max(1.0, abs(hi)):
            break
    return 0.5 * (lo + hi)


def mann_whitney(
    x: Sequence[float],
    y: Sequence[float],
    exact: bool | None = None,
    correct: bool = False,
    conf_level: float = 0.95,
    alternative: str = "two-sided",
) -> Dict[str, object]:
    """Wilcoxon-Mann-Whitney rank-sum test.

    Parameters
    ----------
    x, y : sequences of numbers
        The two independent samples.
    exact : bool or None
        ``None`` selects the exact permutation p-value for small samples with
        no ties (n1 + n2 <= 24); ``True`` forces it when feasible.
    correct : bool
        Apply a continuity correction to the normal approximation.
    """
    if len(x) < 1 or len(y) < 1:
        raise ValueError("both samples must contain at least one observation")
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError("alternative must be two-sided, less or greater")
    if not (0.0 < conf_level < 1.0):
        raise ValueError("conf_level must be in (0, 1)")

    x = [float(v) for v in x]
    y = [float(v) for v in y]
    n1, n2 = len(x), len(y)
    N = n1 + n2
    combined = x + y
    ranks = rankdata(combined)
    rank_sum_x = sum(ranks[:n1])
    u = rank_sum_x - n1 * (n1 + 1) / 2.0
    ties = len(set(combined)) != N
    notes: List[str] = []

    if exact is None:
        exact = (not ties) and N <= 24
    if exact and ties:
        notes.append("exact p-value unavailable with ties; using normal approximation")
        exact = False
    if exact and N > MAX_EXACT_N:
        notes.append(f"exact p-value limited to n <= {MAX_EXACT_N}; using normal approximation")
        exact = False

    mean_u = n1 * n2 / 2.0
    if exact:
        lower = exactdist.rank_sum_cdf(u, n1, n2)
        upper = exactdist.rank_sum_sf(u, n1, n2)
        if alternative == "less":
            p_value = lower
        elif alternative == "greater":
            p_value = upper
        else:
            p_value = min(2.0 * min(lower, upper), 1.0)
        z = None
        sigma = None
        method = "Wilcoxon rank-sum exact test"
    else:
        tsum = tie_sum(combined)
        sigma = math.sqrt((n1 * n2 / 12.0) * ((N + 1) - tsum / (N * (N - 1))))
        delta = u - mean_u
        if correct:
            if alternative == "two-sided":
                corr = 0.5 if delta > 0 else (-0.5 if delta < 0 else 0.0)
            elif alternative == "greater":
                corr = 0.5
            else:
                corr = -0.5
        else:
            corr = 0.0
        z = (delta - corr) / sigma if sigma > 0 else 0.0
        if alternative == "less":
            p_value = dist.norm_cdf(z)
        elif alternative == "greater":
            p_value = dist.norm_sf(z)
        else:
            p_value = min(1.0, 2.0 * dist.norm_sf(abs(z)))
        method = "Wilcoxon rank-sum test"
        if correct:
            method += " with continuity correction"
        if ties:
            notes.append("tie-corrected variance applied")

    diffs = _pairwise_diffs(x, y)
    estimate = _median_sorted(diffs)

    alpha = 1.0 - conf_level
    if exact:
        qu = exactdist.rank_sum_quantile(alpha / 2.0, n1, n2)
        if exactdist.rank_sum_cdf(qu, n1, n2) <= alpha / 2.0 + 1e-12:
            qu += 1
        if qu == 0:
            conf_int = (-math.inf, math.inf)
        else:
            ql = n1 * n2 - qu
            conf_int = (diffs[qu - 1], diffs[ql])
    else:
        zq_hi = dist.norm_ppf(1.0 - alpha / 2.0)
        zq_lo = dist.norm_ppf(alpha / 2.0)
        lower_bound = _root_two_sample(x, y, zq_hi, correct, alternative)
        upper_bound = _root_two_sample(x, y, zq_lo, correct, alternative)
        if alternative == "less":
            conf_int = (-math.inf, upper_bound)
        elif alternative == "greater":
            conf_int = (lower_bound, math.inf)
        else:
            conf_int = (lower_bound, upper_bound)

    a = u / (n1 * n2)
    effect_sizes = {
        "vargha_delaney_a": a,
        "cliffs_delta": 2.0 * a - 1.0,
        "rank_biserial": 2.0 * a - 1.0,
        "common_language": a,
        "probability_superiority": a,
    }

    result: Dict[str, object] = {
        "engine": "mann-whitney",
        "method": method,
        "alternative": alternative,
        "n1": n1,
        "n2": n2,
        "u_statistic": u,
        "wilcoxon_w": rank_sum_x,
        "rank_sum_x": rank_sum_x,
        "rank_sum_y": sum(ranks[n1:]),
        "mean_rank_x": rank_sum_x / n1,
        "mean_rank_y": sum(ranks[n1:]) / n2,
        "z_statistic": z,
        "sigma": sigma,
        "p_value": min(1.0, max(0.0, p_value)),
        "exact": exact,
        "ties": ties,
        "continuity_correction": bool(correct and not exact),
        "estimate": estimate,
        "estimate_name": "hodges-lehmann median difference",
        "conf_int": [conf_int[0], conf_int[1]],
        "conf_level": conf_level,
        "effect_sizes": effect_sizes,
        "median_x": _median_sorted(sorted(x)),
        "median_y": _median_sorted(sorted(y)),
        "notes": notes,
    }
    return result
