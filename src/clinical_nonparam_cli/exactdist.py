"""Exact null distributions for rank tests.

All distributions are built as integer counts with a small dynamic program, so
p-values are exact rationals (converted to float only at the end).  The
Wilcoxon rank-sum / signed-rank distributions follow R's ``cwilcox`` /
``csignrank`` conventions exactly, including the ``qwilcox`` / ``qsignrank``
quantile definitions used to build Hodges-Lehmann confidence intervals.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Dict, List

# ---------------------------------------------------------------------------
# Wilcoxon rank-sum (Mann-Whitney U) distribution
# ---------------------------------------------------------------------------


@lru_cache(maxsize=128)
def rank_sum_counts(n1: int, n2: int) -> tuple:
    """Counts of the U statistic for samples of size n1, n2.

    Returns a tuple of length n1*n2+1 where element u is the number of
    arrangements of the combined ranks giving U = u.
    """
    if n1 < 1 or n2 < 1:
        raise ValueError("sample sizes must be positive")
    N = n1 + n2
    offset = n1 * (n1 + 1) // 2
    max_sum = sum(range(N - n1 + 1, N + 1))
    # dp[k][s] = #ways to pick k ranks from 1..r with sum s
    dp = [[0] * (max_sum + 1) for _ in range(n1 + 1)]
    dp[0][0] = 1
    for r in range(1, N + 1):
        upper_k = min(r, n1)
        for k in range(upper_k, 0, -1):
            row = dp[k]
            prev = dp[k - 1]
            for s in range(max_sum, r - 1, -1):
                v = prev[s - r]
                if v:
                    row[s] += v
    total_row = dp[n1]
    return tuple(total_row[offset + u] for u in range(n1 * n2 + 1))


def _comb(n: int, k: int) -> int:
    return math.comb(n, k)


def rank_sum_total(n1: int, n2: int) -> int:
    return _comb(n1 + n2, n1)


def rank_sum_cdf(u: float, n1: int, n2: int) -> float:
    """P(U <= u) under the null."""
    counts = rank_sum_counts(n1, n2)
    total = rank_sum_total(n1, n2)
    k = int(math.floor(u + 1e-12))
    if k < 0:
        return 0.0
    if k >= len(counts) - 1:
        return 1.0
    return sum(counts[: k + 1]) / total


def rank_sum_sf(u: float, n1: int, n2: int) -> float:
    """P(U >= u) under the null."""
    counts = rank_sum_counts(n1, n2)
    total = rank_sum_total(n1, n2)
    k = int(math.ceil(u - 1e-12))
    if k <= 0:
        return 1.0
    if k > len(counts) - 1:
        return 0.0
    return sum(counts[k:]) / total


def rank_sum_quantile(p: float, n1: int, n2: int) -> int:
    """Smallest u with P(U <= u) >= p (R's ``qwilcox``)."""
    if p <= 0.0:
        return 0
    if p >= 1.0:
        return n1 * n2
    counts = rank_sum_counts(n1, n2)
    total = rank_sum_total(n1, n2)
    acc = 0
    for u, c in enumerate(counts):
        acc += c
        if acc >= p * total - 1e-12:
            return u
    return n1 * n2


# ---------------------------------------------------------------------------
# Wilcoxon signed-rank distribution
# ---------------------------------------------------------------------------


@lru_cache(maxsize=128)
def signed_rank_counts(n: int) -> tuple:
    """Counts of V = sum of positive signed ranks for n non-zero differences."""
    if n < 1:
        raise ValueError("n must be positive")
    max_sum = n * (n + 1) // 2
    dp = [0] * (max_sum + 1)
    dp[0] = 1
    for r in range(1, n + 1):
        for s in range(max_sum, r - 1, -1):
            if dp[s - r]:
                dp[s] += dp[s - r]
    return tuple(dp)


def signed_rank_cdf(v: float, n: int) -> float:
    counts = signed_rank_counts(n)
    total = 1 << n
    k = int(math.floor(v + 1e-12))
    if k < 0:
        return 0.0
    if k >= len(counts) - 1:
        return 1.0
    return sum(counts[: k + 1]) / total


def signed_rank_sf(v: float, n: int) -> float:
    counts = signed_rank_counts(n)
    total = 1 << n
    k = int(math.ceil(v - 1e-12))
    if k <= 0:
        return 1.0
    if k > len(counts) - 1:
        return 0.0
    return sum(counts[k:]) / total


def signed_rank_quantile(p: float, n: int) -> int:
    """Smallest v with P(V <= v) >= p (R's ``qsignrank``)."""
    if p <= 0.0:
        return 0
    max_sum = n * (n + 1) // 2
    if p >= 1.0:
        return max_sum
    counts = signed_rank_counts(n)
    total = 1 << n
    acc = 0
    for v, c in enumerate(counts):
        acc += c
        if acc >= p * total - 1e-12:
            return v
    return max_sum


# ---------------------------------------------------------------------------
# Kendall tau: Mahonian inversion counts
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def kendall_inversion_counts(n: int) -> tuple:
    """Number of permutations of n with exactly k inversions (k = 0..n(n-1)/2)."""
    if n < 1:
        raise ValueError("n must be positive")
    max_inv = n * (n - 1) // 2
    dp = [0] * (max_inv + 1)
    dp[0] = 1
    cur_max = 0
    for size in range(2, n + 1):
        new_max = cur_max + size - 1
        prefix = [0] * (new_max + 2)
        for i in range(cur_max + 1):
            prefix[i + 1] = prefix[i] + dp[i]
        ndp = [0] * (new_max + 1)
        for k in range(new_max + 1):
            hi = min(k, cur_max)
            lo = max(0, k - (size - 1))
            ndp[k] = prefix[hi + 1] - prefix[lo]
        dp = ndp
        cur_max = new_max
    return tuple(dp)


def kendall_cdf_concordant(q: int, n: int) -> float:
    """P(C <= q) where C = number of concordant pairs (no ties)."""
    t0 = n * (n - 1) // 2
    counts = kendall_inversion_counts(n)
    total = math.factorial(n)
    # C = T0 - inversions
    max_inv_allowed = t0 - q
    if max_inv_allowed < 0:
        return 0.0
    if max_inv_allowed >= len(counts) - 1:
        return 1.0
    return sum(counts[max_inv_allowed:]) / total


def kendall_exact_pvalue(concordant: int, n: int, alternative: str = "two-sided") -> float:
    t0 = n * (n - 1) // 2
    counts = kendall_inversion_counts(n)
    total = math.factorial(n)
    lower = kendall_cdf_concordant(concordant, n)
    upper = 1.0 - kendall_cdf_concordant(concordant - 1, n)
    if alternative == "less":
        return lower
    if alternative == "greater":
        return upper
    return min(2.0 * min(lower, upper), 1.0)


# ---------------------------------------------------------------------------
# Spearman rho: exact distribution of S = sum of squared rank differences
# ---------------------------------------------------------------------------


@lru_cache(maxsize=16)
def spearman_exact_counts(n: int) -> tuple:
    """Distribution of S = sum (i - r_i)^2 over all n! permutations.

    Returned as a sorted tuple of (s, count).  Only used for small n; the
    caller is responsible for capping n (we cap at 12, i.e. 479M perms
    represented compactly by ~1e6 DP states).
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    if n > 12:
        raise ValueError("exact Spearman distribution only supported for n <= 12")
    size = 1 << n
    dp: List[Dict[int, int] | None] = [None] * size
    dp[0] = {0: 1}
    popcount = [bin(i).count("1") for i in range(size)]
    for mask in range(size):
        cur = dp[mask]
        if not cur:
            continue
        i = popcount[mask] + 1
        for r in range(1, n + 1):
            bit = 1 << (r - 1)
            if mask & bit:
                continue
            nm = mask | bit
            nxt = dp[nm]
            if nxt is None:
                nxt = {}
                dp[nm] = nxt
            diff = (i - r) * (i - r)
            for s, c in cur.items():
                ns = s + diff
                nxt[ns] = nxt.get(ns, 0) + c
    final = dp[size - 1]
    assert final is not None
    return tuple(sorted(final.items()))


def spearman_cdf(s_value: float, n: int) -> float:
    counts = spearman_exact_counts(n)
    total = math.factorial(n)
    q = int(round(s_value))
    acc = 0
    for s, c in counts:
        if s > q:
            break
        acc += c
    return acc / total


def spearman_sf(s_value: float, n: int) -> float:
    """P(S >= s_value) under the null (observed point included)."""
    counts = spearman_exact_counts(n)
    total = math.factorial(n)
    q = int(round(s_value))
    acc = 0
    for s, c in counts:
        if s >= q:
            acc += c
    return acc / total


def spearman_exact_pvalue(s_value: float, n: int, alternative: str = "two-sided") -> float:
    """Exact p-value for Spearman's rho.

    S is decreasing in rho, so ``greater`` (rho > 0) is the lower tail of S.
    """
    lower = spearman_cdf(s_value, n)
    upper = spearman_sf(s_value, n)
    if alternative == "greater":
        return lower
    if alternative == "less":
        return upper
    return min(2.0 * min(lower, upper), 1.0)
