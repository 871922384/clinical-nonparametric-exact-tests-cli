"""One-sample / paired Wilcoxon signed-rank test with Walsh Hodges-Lehmann estimate."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

from . import dist, exactdist
from .ranks import rankdata, tie_sum

MAX_EXACT_N = 40


def _median_sorted(values: Sequence[float]) -> float:
    n = len(values)
    if n == 0:
        raise ValueError("median of empty sequence")
    if n % 2 == 1:
        return float(values[n // 2])
    return 0.5 * (values[n // 2 - 1] + values[n // 2])


def walsh_averages(diffs: Sequence[float]) -> List[float]:
    n = len(diffs)
    out = []
    for i in range(n):
        for j in range(i, n):
            out.append(0.5 * (diffs[i] + diffs[j]))
    out.sort()
    return out


def _w_one_sample(x: Sequence[float], d: float, correct: bool,
                  alternative: str) -> float:
    xd = [v - d for v in x]
    xd = [v for v in xd if v != 0.0]
    nx = len(xd)
    if nx == 0:
        return 0.0
    ranks = rankdata([abs(v) for v in xd])
    zd = sum(r for r, v in zip(ranks, xd) if v > 0) - nx * (nx + 1) / 4.0
    tsum = tie_sum([abs(v) for v in xd])
    sigma = math.sqrt(nx * (nx + 1) * (2 * nx + 1) / 24.0 - tsum / 48.0)
    if correct:
        if alternative == "two-sided":
            corr = 0.5 if zd > 0 else (-0.5 if zd < 0 else 0.0)
        elif alternative == "greater":
            corr = 0.5
        else:
            corr = -0.5
    else:
        corr = 0.0
    if sigma == 0.0:
        return math.inf if zd > 0 else (-math.inf if zd < 0 else 0.0)
    return (zd - corr) / sigma


def _root_one_sample(x: Sequence[float], zq: float, correct: bool,
                     alternative: str) -> float:
    mumin = min(x)
    mumax = max(x)
    if mumin == mumax:
        return mumin
    f_lo = _w_one_sample(x, mumin, correct, alternative) - zq
    f_hi = _w_one_sample(x, mumax, correct, alternative) - zq
    if f_lo <= 0.0:
        return mumin
    if f_hi >= 0.0:
        return mumax
    lo, hi = mumin, mumax
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _w_one_sample(x, mid, correct, alternative) - zq > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-14 * max(1.0, abs(hi)):
            break
    return 0.5 * (lo + hi)


def wilcoxon_signed_rank(
    diffs: Sequence[float],
    exact: bool | None = None,
    correct: bool = False,
    conf_level: float = 0.95,
    alternative: str = "two-sided",
) -> Dict[str, object]:
    """Wilcoxon signed-rank test on a vector of differences."""
    if len(diffs) < 1:
        raise ValueError("at least one difference is required")
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError("alternative must be two-sided, less or greater")
    if not (0.0 < conf_level < 1.0):
        raise ValueError("conf_level must be in (0, 1)")

    diffs = [float(v) for v in diffs]
    n_pairs = len(diffs)
    nonzero = [d for d in diffs if d != 0.0]
    n = len(nonzero)
    n_zero = n_pairs - n
    notes: List[str] = []

    if n == 0:
        return {
            "engine": "wilcoxon-paired",
            "method": "Wilcoxon signed-rank test",
            "alternative": alternative,
            "n_pairs": n_pairs,
            "n_nonzero": 0,
            "n_zero": n_zero,
            "v_statistic": 0.0,
            "z_statistic": None,
            "p_value": 1.0,
            "exact": False,
            "ties": False,
            "continuity_correction": False,
            "estimate": 0.0,
            "estimate_name": "hodges-lehmann pseudomedian",
            "conf_int": [0.0, 0.0],
            "conf_level": conf_level,
            "effect_sizes": {
                "rank_biserial": 0.0,
                "matched_pairs_rank_biserial": 0.0,
                "probability_positive": 0.5,
            },
            "median_difference": 0.0,
            "notes": ["all differences are zero"],
        }

    absvals = [abs(d) for d in nonzero]
    ranks = rankdata(absvals)
    v = sum(r for r, d in zip(ranks, nonzero) if d > 0)
    ties = len(set(absvals)) != n
    total_rank = n * (n + 1) / 2.0

    if exact is None:
        exact = (not ties) and n <= 20
    if exact and ties:
        notes.append("exact p-value unavailable with ties; using normal approximation")
        exact = False
    if exact and n > MAX_EXACT_N:
        notes.append(f"exact p-value limited to n <= {MAX_EXACT_N}; using normal approximation")
        exact = False

    mean_v = n * (n + 1) / 4.0
    if exact:
        if alternative == "less":
            p_value = exactdist.signed_rank_cdf(v, n)
        elif alternative == "greater":
            p_value = exactdist.signed_rank_sf(v, n)
        else:
            if v > mean_v:
                p_value = min(2.0 * exactdist.signed_rank_sf(v, n), 1.0)
            else:
                p_value = min(2.0 * exactdist.signed_rank_cdf(v, n), 1.0)
        z = None
        sigma = None
        method = "Wilcoxon signed rank exact test"
    else:
        tsum = tie_sum(absvals)
        sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0 - tsum / 48.0)
        delta = v - mean_v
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
        method = "Wilcoxon signed rank test"
        if correct:
            method += " with continuity correction"
        if ties:
            notes.append("tie-corrected variance applied")
        if n_zero:
            notes.append(f"{n_zero} zero difference(s) dropped")

    walsh = walsh_averages(nonzero)
    estimate = _median_sorted(walsh)

    alpha = 1.0 - conf_level
    if exact:
        qu = exactdist.signed_rank_quantile(alpha / 2.0, n)
        if exactdist.signed_rank_cdf(qu, n) <= alpha / 2.0 + 1e-12:
            qu += 1
        if qu == 0:
            conf_int = (-math.inf, math.inf)
        else:
            ql = int(total_rank) - qu
            conf_int = (walsh[qu - 1], walsh[ql])
    else:
        # Mirror R's achievable-alpha loop for the two-sided interval.
        achieved = alpha
        for _ in range(60):
            w_lo = _w_one_sample(nonzero, min(nonzero), correct, alternative)
            w_hi = _w_one_sample(nonzero, max(nonzero), correct, alternative)
            if alternative == "two-sided":
                mindiff = w_lo - dist.norm_ppf(1.0 - achieved / 2.0)
                maxdiff = w_hi - dist.norm_ppf(achieved / 2.0)
                if mindiff < 0.0 or maxdiff > 0.0:
                    achieved *= 2.0
                else:
                    break
            else:
                break
        if achieved >= 1.0:
            conf_int = (estimate, estimate)
        elif alternative == "two-sided":
            lower_bound = _root_one_sample(nonzero, dist.norm_ppf(1.0 - achieved / 2.0),
                                           correct, alternative)
            upper_bound = _root_one_sample(nonzero, dist.norm_ppf(achieved / 2.0),
                                           correct, alternative)
            conf_int = (lower_bound, upper_bound)
        elif alternative == "greater":
            lower_bound = _root_one_sample(nonzero, dist.norm_ppf(1.0 - achieved),
                                           correct, alternative)
            conf_int = (lower_bound, math.inf)
        else:
            upper_bound = _root_one_sample(nonzero, dist.norm_ppf(achieved),
                                           correct, alternative)
            conf_int = (-math.inf, upper_bound)

    v_neg = total_rank - v
    if total_rank > 0:
        r_rb = (v - v_neg) / total_rank
    else:
        r_rb = 0.0
    effect_sizes = {
        "rank_biserial": r_rb,
        "matched_pairs_rank_biserial": r_rb,
        "probability_positive": v / total_rank if total_rank else 0.5,
    }

    return {
        "engine": "wilcoxon-paired",
        "method": method,
        "alternative": alternative,
        "n_pairs": n_pairs,
        "n_nonzero": n,
        "n_zero": n_zero,
        "v_statistic": v,
        "z_statistic": z,
        "sigma": sigma,
        "p_value": min(1.0, max(0.0, p_value)),
        "exact": exact,
        "ties": ties,
        "continuity_correction": bool(correct and not exact),
        "estimate": estimate,
        "estimate_name": "hodges-lehmann pseudomedian",
        "conf_int": [conf_int[0], conf_int[1]],
        "conf_level": conf_level,
        "effect_sizes": effect_sizes,
        "median_difference": _median_sorted(sorted(nonzero)),
        "notes": notes,
    }


def wilcoxon_paired_columns(
    before: Sequence[float],
    after: Sequence[float],
    **kwargs,
) -> Dict[str, object]:
    if len(before) != len(after):
        raise ValueError("before and after must have the same length")
    diffs = [float(a) - float(b) for a, b in zip(before, after)]
    result = wilcoxon_signed_rank(diffs, **kwargs)
    result["n_before"] = len(before)
    return result
