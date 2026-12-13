"""Small, dependency-free probability distributions used by the exact tests.

Everything here is implemented with the standard library only.  Accuracy is
targeted at ~1e-14 relative, which is sufficient to reproduce R 4.6.1
(``stats``) to better than 1e-10 on the quantities we cross-check.
"""

from __future__ import annotations

import math
from typing import List, Tuple

SQRT2 = math.sqrt(2.0)
SQRT_PI = math.sqrt(math.pi)
LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)

# ---------------------------------------------------------------------------
# Normal distribution
# ---------------------------------------------------------------------------


def norm_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z - LOG_SQRT_2PI)


def norm_cdf(z: float) -> float:
    """Standard normal CDF via erfc (accurate to ~1e-16)."""
    return 0.5 * math.erfc(-z / SQRT2)


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / SQRT2)


def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam + two Newton refinements)."""
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    # Acklam's rational approximation.
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif p <= phigh:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    # Two Newton steps using the accurate CDF.
    for _ in range(2):
        e = norm_cdf(x) - p
        u = e * math.sqrt(2.0 * math.pi) * math.exp(0.5 * x * x)
        x -= u / (1.0 + 0.5 * x * u)
    return x


# ---------------------------------------------------------------------------
# Incomplete gamma / chi-square
# ---------------------------------------------------------------------------


def _gammainc_series(a: float, x: float) -> float:
    """Regularized lower incomplete gamma P(a, x) by series (x < a + 1)."""
    if x <= 0.0:
        return 0.0
    ap = a
    s = 1.0 / a
    term = s
    for _ in range(10000):
        ap += 1.0
        term *= x / ap
        s += term
        if abs(term) < abs(s) * 1e-16:
            break
    return s * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gammainc_cf(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) by continued fraction."""
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def gammainc_reg_lower(a: float, x: float) -> float:
    if x < 0.0 or a <= 0.0:
        raise ValueError("invalid arguments for gammainc")
    if x == 0.0:
        return 0.0
    if x < a + 1.0:
        return _gammainc_series(a, x)
    return 1.0 - _gammainc_cf(a, x)


def gammainc_reg_upper(a: float, x: float) -> float:
    if x < 0.0 or a <= 0.0:
        raise ValueError("invalid arguments for gammainc")
    if x == 0.0:
        return 1.0
    if x < a + 1.0:
        return 1.0 - _gammainc_series(a, x)
    return _gammainc_cf(a, x)


def chi2_cdf(x: float, df: float) -> float:
    if x <= 0.0:
        return 0.0
    return gammainc_reg_lower(df / 2.0, x / 2.0)


def chi2_sf(x: float, df: float) -> float:
    if x <= 0.0:
        return 1.0
    return gammainc_reg_upper(df / 2.0, x / 2.0)


def chi2_ppf(p: float, df: float) -> float:
    """Inverse chi-square CDF by bisection on the accurate CDF."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return math.inf
    lo, hi = 0.0, max(1.0, df)
    while chi2_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if chi2_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Incomplete beta / Student t
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 10000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return h


def betainc_reg(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def beta_ppf(p: float, a: float, b: float) -> float:
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if betainc_reg(a, b, mid) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-16:
            break
    return 0.5 * (lo + hi)


def t_cdf(t: float, df: float) -> float:
    if df <= 0:
        raise ValueError("df must be positive")
    if math.isinf(t):
        return 1.0 if t > 0 else 0.0
    x = df / (df + t * t)
    ib = betainc_reg(df / 2.0, 0.5, x)
    if t > 0:
        return 1.0 - 0.5 * ib
    return 0.5 * ib


def t_sf(t: float, df: float) -> float:
    return t_cdf(-t, df)


def t_ppf(p: float, df: float) -> float:
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    lo, hi = -1e6, 1e6
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-14 * max(1.0, abs(mid)):
            break
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Binomial / hypergeometric
# ---------------------------------------------------------------------------


def binom_pmf(k: int, n: int, p: float) -> float:
    if k < 0 or k > n:
        return 0.0
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    logp = (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )
    return math.exp(logp)


def binom_cdf(k: int, n: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    total = 0.0
    for i in range(0, k + 1):
        total += binom_pmf(i, n, p)
    # Normalise tiny drift.
    return min(1.0, max(0.0, total))


def binom_ppf(p: float, n: int, prob: float) -> int:
    """Smallest k with P(X <= k) >= p."""
    if p <= 0.0:
        return 0
    acc = 0.0
    for k in range(n + 1):
        acc += binom_pmf(k, n, prob)
        if acc >= p - 1e-15:
            return k
    return n


def _lchoose(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def hypergeom_pmf(k: int, m: int, n: int, draw: int) -> float:
    """P(X = k) for X ~ Hypergeom(population m+n, successes m, draws)."""
    lo = max(0, draw - n)
    hi = min(draw, m)
    if k < lo or k > hi:
        return 0.0
    return math.exp(
        _lchoose(m, k) + _lchoose(n, draw - k) - _lchoose(m + n, draw)
    )


def hypergeom_cdf(k: int, m: int, n: int, draw: int) -> float:
    lo = max(0, draw - n)
    hi = min(draw, m)
    if k < lo:
        return 0.0
    if k >= hi:
        return 1.0
    total = 0.0
    for i in range(lo, k + 1):
        total += hypergeom_pmf(i, m, n, draw)
    return min(1.0, max(0.0, total))


def hypergeom_sf(k: int, m: int, n: int, draw: int) -> float:
    """P(X >= k)."""
    lo = max(0, draw - n)
    hi = min(draw, m)
    if k <= lo:
        return 1.0
    if k > hi:
        return 0.0
    total = 0.0
    for i in range(k, hi + 1):
        total += hypergeom_pmf(i, m, n, draw)
    return min(1.0, max(0.0, total))


# ---------------------------------------------------------------------------
# Clopper-Pearson / exact binomial
# ---------------------------------------------------------------------------


def clopper_pearson(k: int, n: int, conf_level: float = 0.95) -> Tuple[float, float]:
    """Exact (Clopper-Pearson) confidence interval for a binomial proportion."""
    if n <= 0:
        raise ValueError("n must be positive")
    if k < 0 or k > n:
        raise ValueError("k must be in [0, n]")
    alpha = 1.0 - conf_level
    if k == 0:
        lo = 0.0
    else:
        lo = beta_ppf(alpha / 2.0, k, n - k + 1)
    if k == n:
        hi = 1.0
    else:
        hi = beta_ppf(1.0 - alpha / 2.0, k + 1, n - k)
    return lo, hi


def binom_test_two_sided(k: int, n: int, p0: float = 0.5) -> float:
    """Exact two-sided binomial test (method of small p-values)."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not (0.0 <= p0 <= 1.0):
        raise ValueError("p0 must be in [0, 1]")
    probs = [binom_pmf(i, n, p0) for i in range(n + 1)]
    obs = probs[k]
    tol = obs * (1.0 + 1e-7)
    total = sum(pr for pr in probs if pr <= tol)
    return min(1.0, total)


def sign_test_pvalue(pos: int, neg: int) -> float:
    """Two-sided exact sign test on the nonzero signs."""
    n = pos + neg
    if n == 0:
        return 1.0
    return binom_test_two_sided(pos, n, 0.5)
