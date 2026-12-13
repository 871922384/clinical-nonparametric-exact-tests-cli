"""Exact and trend tests for categorical / rank-correlation data."""

from __future__ import annotations

import itertools
import math
import random
from typing import Dict, List, Sequence, Tuple

from . import dist, exactdist
from .ranks import rankdata

# ---------------------------------------------------------------------------
# Fisher's exact test (2x2)
# ---------------------------------------------------------------------------


def _hyper_logpmf(k: int, m: int, n: int, draw: int) -> float:
    return (
        math.lgamma(m + 1) - math.lgamma(k + 1) - math.lgamma(m - k + 1)
        + math.lgamma(n + 1) - math.lgamma(draw - k + 1) - math.lgamma(n - draw + k + 1)
        - math.lgamma(m + n + 1) + math.lgamma(draw + 1) + math.lgamma(m + n - draw + 1)
    )


def _dnhyper(support: Sequence[int], logdc: Sequence[float], ncp: float) -> List[float]:
    logn = math.log(ncp)
    d = [ld + logn * s for ld, s in zip(logdc, support)]
    mx = max(d)
    d = [math.exp(v - mx) for v in d]
    total = sum(d)
    return [v / total for v in d]


def _mnhyper(support: Sequence[int], logdc: Sequence[float], ncp: float,
             lo: int, hi: int) -> float:
    if ncp == 0.0:
        return float(lo)
    if math.isinf(ncp):
        return float(hi)
    probs = _dnhyper(support, logdc, ncp)
    return sum(s * p for s, p in zip(support, probs))


def _pnhyper(q: float, support: Sequence[int], logdc: Sequence[float], ncp: float,
             lo: int, hi: int, upper_tail: bool) -> float:
    if ncp == 1.0:
        raise AssertionError("ncp == 1 must be handled by the caller")
    if ncp == 0.0:
        return float(1.0 if (q <= lo if upper_tail else q >= lo) else 0.0)
    if math.isinf(ncp):
        return float(1.0 if (q <= hi if upper_tail else q >= hi) else 0.0)
    probs = _dnhyper(support, logdc, ncp)
    if upper_tail:
        return sum(p for s, p in zip(support, probs) if s >= q)
    return sum(p for s, p in zip(support, probs) if s <= q)


def _bisect_root(f, lo: float, hi: float, tol: float = 1e-15) -> float:
    f_lo = f(lo)
    f_hi = f(hi)
    if f_lo == 0.0:
        return lo
    if f_hi == 0.0:
        return hi
    if (f_lo > 0.0) == (f_hi > 0.0):
        # No sign change; return the closest endpoint.
        return lo if abs(f_lo) < abs(f_hi) else hi
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        f_mid = f(mid)
        if f_mid == 0.0:
            return mid
        if (f_mid > 0.0) == (f_lo > 0.0):
            lo, f_lo = mid, f_mid
        else:
            hi, f_hi = mid, f_mid
        if hi - lo <= tol * max(1.0, abs(hi)):
            break
    return 0.5 * (lo + hi)


def fisher_2x2(
    table: Sequence[Sequence[int]],
    alternative: str = "two-sided",
    conf_level: float = 0.95,
) -> Dict[str, object]:
    """Fisher's exact test for a 2x2 table plus conditional OR and CI."""
    if len(table) != 2 or any(len(row) != 2 for row in table):
        raise ValueError("table must be 2x2")
    a, b = int(table[0][0]), int(table[0][1])
    c, d = int(table[1][0]), int(table[1][1])
    if min(a, b, c, d) < 0:
        raise ValueError("counts must be non-negative")

    m = a + c
    n = b + d
    k = a + b
    lo = max(0, k - n)
    hi = min(k, m)
    support = list(range(lo, hi + 1))
    logdc = [_hyper_logpmf(x, m, n, k) for x in support]
    probs = [math.exp(v) for v in logdc]

    obs_idx = a - lo
    obs_p = probs[obs_idx]
    rel_err = 1.0 + 1e-7

    if alternative == "less":
        p_value = dist.hypergeom_cdf(a, m, n, k)
        mid_p = p_value - 0.5 * obs_p
    elif alternative == "greater":
        p_value = dist.hypergeom_sf(a, m, n, k)
        mid_p = p_value - 0.5 * obs_p
    else:
        p_value = sum(pr for pr in probs if pr <= obs_p * rel_err)
        mid_p = sum(pr for pr in probs if pr < obs_p * (1.0 - 1e-12)) + 0.5 * obs_p
    p_value = min(1.0, max(0.0, p_value))
    mid_p = min(1.0, max(0.0, mid_p))

    num = a * d
    den = b * c
    if den == 0:
        sample_or = math.inf if num > 0 else math.nan
    else:
        sample_or = num / den

    # Conditional MLE odds ratio (R's fisher.test estimate).
    def mn(t: float) -> float:
        return _mnhyper(support, logdc, t, lo, hi)

    if a == lo:
        cond_or = 0.0
    elif a == hi:
        cond_or = math.inf
    else:
        mu = mn(1.0)
        if mu > a:
            cond_or = _bisect_root(lambda t: mn(t) - a, 1e-15, 1.0)
        elif mu < a:
            root = _bisect_root(lambda t: mn(1.0 / t) - a,
                                max(1e-15, 1e-300), 1.0)
            cond_or = 1.0 / root if root else math.inf
        else:
            cond_or = 1.0

    # Exact conditional confidence interval for the odds ratio.
    def pn(q: float, ncp: float, upper: bool) -> float:
        if ncp == 1.0:
            return (dist.hypergeom_sf(q, m, n, k) if upper
                    else dist.hypergeom_cdf(q, m, n, k))
        return _pnhyper(q, support, logdc, ncp, lo, hi, upper)

    alpha = 1.0 - conf_level

    def ncp_lower(x: int, al: float) -> float:
        if x == lo:
            return 0.0
        p = pn(x, 1.0, True)
        if p > al:
            return _bisect_root(lambda t: pn(x, t, True) - al, 1e-15, 1.0)
        if p < al:
            root = _bisect_root(lambda t: pn(x, 1.0 / t, True) - al, 1e-15, 1.0)
            return 1.0 / root if root else math.inf
        return 1.0

    def ncp_upper(x: int, al: float) -> float:
        if x == hi:
            return math.inf
        p = pn(x, 1.0, False)
        if p < al:
            return _bisect_root(lambda t: pn(x, t, False) - al, 1e-15, 1.0)
        if p > al:
            root = _bisect_root(lambda t: pn(x, 1.0 / t, False) - al, 1e-15, 1.0)
            return 1.0 / root if root else math.inf
        return 1.0

    if alternative == "less":
        conf_int = (0.0, ncp_upper(a, alpha))
    elif alternative == "greater":
        conf_int = (ncp_lower(a, alpha), math.inf)
    else:
        conf_int = (ncp_lower(a, alpha / 2.0), ncp_upper(a, alpha / 2.0))

    return {
        "engine": "exact-categorical",
        "test": "fisher-2x2",
        "method": "Fisher's Exact Test for Count Data",
        "table": [[a, b], [c, d]],
        "alternative": alternative,
        "p_value": p_value,
        "mid_p_value": mid_p,
        "odds_ratio": sample_or,
        "conditional_mle_odds_ratio": cond_or,
        "conf_int": [conf_int[0], conf_int[1]],
        "conf_level": conf_level,
        "expected_counts": [
            [m * k / (m + n), n * k / (m + n)],
            [m * (m + n - k) / (m + n), n * (m + n - k) / (m + n)],
        ],
        "notes": [],
    }


# ---------------------------------------------------------------------------
# Fisher-Freeman-Halton (R x C exact)
# ---------------------------------------------------------------------------


def _log_table_prob(table: Sequence[Sequence[int]]) -> float:
    rows = len(table)
    cols = len(table[0])
    n = sum(sum(row) for row in table)
    lp = 0.0
    for i in range(rows):
        lp += math.lgamma(sum(table[i]) + 1)
    for j in range(cols):
        lp += math.lgamma(sum(table[i][j] for i in range(rows)) + 1)
    lp -= math.lgamma(n + 1)
    for row in table:
        for v in row:
            lp -= math.lgamma(v + 1)
    return lp


def _enumerate_tables(row_sums: Sequence[int], col_sums: Sequence[int]):
    R = len(row_sums)
    C = len(col_sums)
    table = [[0] * C for _ in range(R)]

    def rec(r: int, c: int, row_rem: int, col_rem: List[int]):
        if r == R - 1:
            if sum(col_rem) == row_sums[R - 1] and all(v >= 0 for v in col_rem):
                for j in range(C):
                    table[R - 1][j] = col_rem[j]
                yield [row[:] for row in table]
            return
        if c == C - 1:
            v = row_rem
            if 0 <= v <= col_rem[C - 1]:
                table[r][C - 1] = v
                new_col = col_rem[:]
                new_col[C - 1] -= v
                yield from rec(r + 1, 0, row_sums[r + 1], new_col)
            return
        for v in range(0, min(row_rem, col_rem[c]) + 1):
            table[r][c] = v
            new_col = col_rem[:]
            new_col[c] -= v
            yield from rec(r, c + 1, row_rem - v, new_col)

    yield from rec(0, 0, row_sums[0], list(col_sums))


def fisher_freeman_halton(
    table: Sequence[Sequence[int]],
    simulate: bool = False,
    n_sim: int = 20000,
    seed: int = 20240101,
    max_exact: int = 2_000_000,
) -> Dict[str, object]:
    """Exact Fisher-Freeman-Halton test for an R x C table (Monte Carlo fallback)."""
    mat = [[int(v) for v in row] for row in table]
    R = len(mat)
    C = len(mat[0])
    if R < 2 or C < 2:
        raise ValueError("table must have at least 2 rows and 2 columns")
    if any(v < 0 for row in mat for v in row):
        raise ValueError("counts must be non-negative")
    row_sums = [sum(row) for row in mat]
    col_sums = [sum(mat[i][j] for i in range(R)) for j in range(C)]
    n = sum(row_sums)
    obs_lp = _log_table_prob(mat)
    rel_err = 1.0 + 1e-7

    notes: List[str] = []
    used_mc = False
    p_value = None
    if not simulate:
        total = 0.0
        hit = 0.0
        count = 0
        too_many = False
        for tbl in _enumerate_tables(row_sums, col_sums):
            count += 1
            if count > max_exact:
                too_many = True
                break
            lp = _log_table_prob(tbl)
            pr = math.exp(lp)
            total += pr
            if lp <= obs_lp + math.log(rel_err):
                hit += pr
        if not too_many:
            p_value = hit / total if total else 1.0
            method = "Fisher-Freeman-Halton exact test"

    if p_value is None:
        used_mc = True
        rng = random.Random(seed)
        pool = []
        for j, cs in enumerate(col_sums):
            pool.extend([j] * cs)
        count = 0
        for _ in range(n_sim):
            rng.shuffle(pool)
            tbl = [[0] * C for _ in range(R)]
            idx = 0
            for i in range(R):
                for _ in range(row_sums[i]):
                    tbl[i][pool[idx]] += 1
                    idx += 1
            if _log_table_prob(tbl) <= obs_lp + math.log(rel_err):
                count += 1
        p_value = (1.0 + count) / (1.0 + n_sim)
        method = f"Fisher-Freeman-Halton Monte Carlo test ({n_sim} replicates)"
        notes.append(f"deterministic seed {seed}")

    return {
        "engine": "exact-categorical",
        "test": "fisher-freeman-halton",
        "method": method,
        "table": mat,
        "p_value": min(1.0, max(0.0, p_value)),
        "n": n,
        "simulated": used_mc,
        "n_sim": n_sim if used_mc else None,
        "seed": seed if used_mc else None,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Cochran-Armitage trend test
# ---------------------------------------------------------------------------


def _trend_statistic(events: Sequence[int], totals: Sequence[int],
                     scores: Sequence[float]) -> Tuple[float, float, float]:
    n = sum(totals)
    x = sum(events)
    p = x / n
    sbar = sum(t * s for t, s in zip(totals, scores)) / n
    t_stat = sum((e - t * p) * (s - sbar) for e, t, s in zip(events, totals, scores))
    var = p * (1.0 - p) * (
        sum(t * s * s for t, s in zip(totals, scores)) - n * sbar * sbar
    )
    z = t_stat / math.sqrt(var) if var > 0 else 0.0
    return t_stat, var, z


def cochran_armitage(
    events: Sequence[int],
    totals: Sequence[int],
    scores: Sequence[float] | None = None,
    exact: bool = False,
    n_sim: int = 20000,
    seed: int = 20240101,
    max_exact: int = 200_000,
) -> Dict[str, object]:
    """Cochran-Armitage test for trend in binomial proportions."""
    events = [int(v) for v in events]
    totals = [int(v) for v in totals]
    k = len(events)
    if len(totals) != k or k < 2:
        raise ValueError("events and totals must have equal length >= 2")
    if any(e < 0 or t < 0 or e > t for e, t in zip(events, totals)):
        raise ValueError("invalid event/total counts")
    if scores is None:
        scores = [float(i + 1) for i in range(k)]
    if len(scores) != k:
        raise ValueError("scores length mismatch")

    _, _, z = _trend_statistic(events, totals, scores)
    chi2 = z * z
    p_value = dist.chi2_sf(chi2, 1)

    result: Dict[str, object] = {
        "engine": "exact-categorical",
        "test": "cochran-armitage",
        "method": "Cochran-Armitage test for trend in proportions",
        "events": events,
        "totals": totals,
        "scores": [float(s) for s in scores],
        "proportions": [e / t if t else math.nan for e, t in zip(events, totals)],
        "z_statistic": z,
        "statistic": chi2,
        "df": 1,
        "p_value": min(1.0, max(0.0, p_value)),
        "exact": False,
        "notes": [],
    }
    if exact:
        n = sum(totals)
        x = sum(events)
        combos = math.comb(n, x)
        # Map each subject to its ordered exposure group.
        subj_group = []
        for gi, t in enumerate(totals):
            subj_group.extend([gi] * t)
        obs_t, obs_var, _ = _trend_statistic(events, totals, scores)
        obs_abs = abs(obs_t)
        tol = 1e-9 * max(1.0, abs(obs_t))

        def stat_for(selected: Sequence[int]) -> float:
            ev = [0] * k
            for idx in selected:
                ev[subj_group[idx]] += 1
            t_stat, _, _ = _trend_statistic(ev, totals, scores)
            return abs(t_stat)

        if combos <= max_exact:
            count = 0
            for sel in itertools.combinations(range(n), x):
                if stat_for(sel) >= obs_abs - tol:
                    count += 1
            p_exact = count / combos
            method = "Cochran-Armitage exact permutation test"
            result["exact"] = True
        else:
            rng = random.Random(seed)
            indices = list(range(n))
            count = 0
            for _ in range(n_sim):
                rng.shuffle(indices)
                if stat_for(indices[:x]) >= obs_abs - tol:
                    count += 1
            p_exact = (1.0 + count) / (1.0 + n_sim)
            method = f"Cochran-Armitage Monte Carlo test ({n_sim} replicates)"
            result["notes"].append(f"deterministic seed {seed}")
            result["simulated"] = True
        result["p_value"] = min(1.0, max(0.0, p_exact))
        result["method"] = method
    return result


# ---------------------------------------------------------------------------
# Cochran's Q
# ---------------------------------------------------------------------------


def cochran_q(matrix: Sequence[Sequence[int]]) -> Dict[str, object]:
    """Cochran's Q test for paired binary outcomes across k conditions."""
    rows = [[int(v) for v in row] for row in matrix]
    if not rows:
        raise ValueError("matrix is empty")
    k = len(rows[0])
    if k < 2:
        raise ValueError("at least two conditions are required")
    for row in rows:
        if len(row) != k:
            raise ValueError("all rows must have the same length")
        if any(v not in (0, 1) for v in row):
            raise ValueError("Cochran's Q requires binary (0/1) outcomes")
    b = len(rows)
    col_sums = [sum(row[j] for row in rows) for j in range(k)]
    row_sums = [sum(row) for row in rows]
    total = sum(col_sums)
    numerator = (k - 1) * (k * sum(c * c for c in col_sums) - total * total)
    denominator = k * sum(r for r in row_sums) - sum(r * r for r in row_sums)
    if denominator == 0:
        q = 0.0
        p_value = 1.0
    else:
        q = numerator / denominator
        p_value = dist.chi2_sf(q, k - 1)
    return {
        "engine": "exact-categorical",
        "test": "cochran-q",
        "method": "Cochran's Q test",
        "n_blocks": b,
        "k": k,
        "column_sums": col_sums,
        "row_sums": row_sums,
        "statistic": q,
        "df": k - 1,
        "p_value": min(1.0, max(0.0, p_value)),
        "notes": [],
    }


# ---------------------------------------------------------------------------
# Exact binomial / Clopper-Pearson
# ---------------------------------------------------------------------------


def exact_binomial(
    successes: int,
    trials: int,
    p0: float = 0.5,
    conf_level: float = 0.95,
    alternative: str = "two-sided",
) -> Dict[str, object]:
    if trials <= 0:
        raise ValueError("trials must be positive")
    if successes < 0 or successes > trials:
        raise ValueError("successes must be in [0, trials]")
    if alternative == "less":
        p_value = dist.binom_cdf(successes, trials, p0)
    elif alternative == "greater":
        p_value = 1.0 - dist.binom_cdf(successes - 1, trials, p0)
    else:
        p_value = dist.binom_test_two_sided(successes, trials, p0)
    lo, hi = dist.clopper_pearson(successes, trials, conf_level)
    return {
        "engine": "exact-categorical",
        "test": "exact-binomial",
        "method": "Exact binomial test with Clopper-Pearson interval",
        "successes": successes,
        "trials": trials,
        "p0": p0,
        "proportion": successes / trials,
        "alternative": alternative,
        "p_value": min(1.0, max(0.0, p_value)),
        "conf_int": [lo, hi],
        "conf_level": conf_level,
        "notes": [],
    }


# ---------------------------------------------------------------------------
# Spearman rho / Kendall tau-b
# ---------------------------------------------------------------------------


def _pearson(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0.0 or syy == 0.0:
        return math.nan
    return sxy / math.sqrt(sxx * syy)


def _fisher_z_ci(r: float, se: float | None, conf_level: float) -> List[float]:
    """Fisher z-transform confidence interval for a correlation."""
    if not math.isfinite(r):
        return [math.nan, math.nan]
    if abs(r) >= 1.0:
        return [r, r]
    if se is None or se <= 0.0:
        return [math.nan, math.nan]
    zcrit = dist.norm_ppf(1.0 - (1.0 - conf_level) / 2.0)
    centre = math.atanh(r)
    lo = math.tanh(centre - zcrit * se)
    hi = math.tanh(centre + zcrit * se)
    return [min(lo, hi), max(lo, hi)]


def spearman(
    x: Sequence[float],
    y: Sequence[float],
    exact: bool | None = None,
    alternative: str = "two-sided",
    conf_level: float = 0.95,
) -> Dict[str, object]:
    x = [float(v) for v in x]
    y = [float(v) for v in y]
    if len(x) != len(y):
        raise ValueError("x and y must have equal length")
    n = len(x)
    if n < 2:
        raise ValueError("at least two observations are required")
    rx = rankdata(x)
    ry = rankdata(y)
    rho = _pearson(rx, ry)
    s_value = sum((a - b) ** 2 for a, b in zip(rx, ry))
    ties = len(set(x)) != n or len(set(y)) != n
    notes: List[str] = []
    if exact is None:
        exact = (not ties) and n <= 12
    if exact and ties:
        notes.append("exact p-value unavailable with ties; using asymptotic approximation")
        exact = False
    if exact and n > 12:
        notes.append("exact Spearman p-value limited to n <= 12; using asymptotic approximation")
        exact = False

    if exact:
        p_value = exactdist.spearman_exact_pvalue(s_value, n, alternative)
        method = "Spearman's rank correlation rho (exact)"
    else:
        if n <= 2 or not math.isfinite(rho):
            p_value = 1.0
            if not math.isfinite(rho):
                notes.append("correlation undefined for constant input")
        else:
            denom = 1.0 - rho * rho
            if denom <= 0.0:
                p_value = 0.0
            else:
                t_stat = rho * math.sqrt((n - 2) / denom)
                if alternative == "less":
                    p_value = dist.t_cdf(t_stat, n - 2)
                elif alternative == "greater":
                    p_value = dist.t_sf(t_stat, n - 2)
                else:
                    p_value = min(1.0, 2.0 * dist.t_sf(abs(t_stat), n - 2))
        method = "Spearman's rank correlation rho"
        if ties:
            notes.append("tie-corrected ranks used")

    se = math.sqrt((1.0 + rho * rho / 2.0) / (n - 3)) if (n > 3 and math.isfinite(rho)) else None
    conf_int = _fisher_z_ci(rho, se, conf_level)

    return {
        "engine": "exact-categorical",
        "test": "spearman",
        "method": method,
        "n": n,
        "statistic": s_value,
        "statistic_name": "S",
        "estimate": rho,
        "estimate_name": "rho",
        "alternative": alternative,
        "p_value": min(1.0, max(0.0, p_value)),
        "conf_int": conf_int,
        "conf_level": conf_level,
        "exact": exact,
        "ties": ties,
        "notes": notes,
    }


def kendall(
    x: Sequence[float],
    y: Sequence[float],
    exact: bool | None = None,
    alternative: str = "two-sided",
    conf_level: float = 0.95,
) -> Dict[str, object]:
    x = [float(v) for v in x]
    y = [float(v) for v in y]
    if len(x) != len(y):
        raise ValueError("x and y must have equal length")
    n = len(x)
    if n < 2:
        raise ValueError("at least two observations are required")
    concordant = 0
    discordant = 0
    tie_x = 0
    tie_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                tie_x += 1
                tie_y += 1
            elif dx == 0:
                tie_x += 1
            elif dy == 0:
                tie_y += 1
            elif dx * dy > 0:
                concordant += 1
            else:
                discordant += 1
    t0 = n * (n - 1) / 2.0
    denom = math.sqrt((t0 - tie_x) * (t0 - tie_y))
    tau = (concordant - discordant) / denom if denom > 0 else math.nan
    ties = (tie_x + tie_y) > 0
    notes: List[str] = []
    if exact is None:
        exact = (not ties) and n < 50
    if exact and ties:
        notes.append("exact p-value unavailable with ties; using asymptotic approximation")
        exact = False

    if exact:
        p_value = exactdist.kendall_exact_pvalue(concordant, n, alternative)
        statistic = float(concordant)
        stat_name = "T"
        method = "Kendall's rank correlation tau (exact)"
    else:
        s = concordant - discordant
        statistic = s
        stat_name = "z"
        if n < 3 or not math.isfinite(tau):
            p_value = 1.0
            if not math.isfinite(tau):
                notes.append("correlation undefined for constant input")
        else:
            xt = {}
            for v in x:
                xt[v] = xt.get(v, 0) + 1
            yt = {}
            for v in y:
                yt[v] = yt.get(v, 0) + 1
            xties = [c for c in xt.values() if c > 1]
            yties = [c for c in yt.values() if c > 1]
            v0 = n * (n - 1) * (2 * n + 5)
            vt = sum(c * (c - 1) * (2 * c + 5) for c in xties)
            vu = sum(c * (c - 1) * (2 * c + 5) for c in yties)
            v1 = sum(c * (c - 1) for c in xties) * sum(c * (c - 1) for c in yties)
            v2 = (sum(c * (c - 1) * (c - 2) for c in xties)
                  * sum(c * (c - 1) * (c - 2) for c in yties))
            var_s = ((v0 - vt - vu) / 18.0
                     + v1 / (2.0 * n * (n - 1))
                     + v2 / (9.0 * n * (n - 1) * (n - 2)))
            z = s / math.sqrt(var_s) if var_s > 0 else 0.0
            if alternative == "less":
                p_value = dist.norm_cdf(z)
            elif alternative == "greater":
                p_value = dist.norm_sf(z)
            else:
                p_value = min(1.0, 2.0 * dist.norm_sf(abs(z)))
            statistic = s
            stat_name = "z"
        method = "Kendall's rank correlation tau"
        if ties:
            notes.append("tie-corrected tau-b and variance used")

    se_tau = math.sqrt(0.437 / (n - 4)) if (n > 4 and math.isfinite(tau)) else None
    conf_int = _fisher_z_ci(tau, se_tau, conf_level)

    return {
        "engine": "exact-categorical",
        "test": "kendall",
        "method": method,
        "n": n,
        "statistic": statistic,
        "statistic_name": stat_name,
        "estimate": tau,
        "estimate_name": "tau_b",
        "concordant": concordant,
        "discordant": discordant,
        "tie_x": tie_x,
        "tie_y": tie_y,
        "alternative": alternative,
        "p_value": min(1.0, max(0.0, p_value)),
        "conf_int": conf_int,
        "conf_level": conf_level,
        "exact": exact,
        "ties": ties,
        "notes": notes,
    }
