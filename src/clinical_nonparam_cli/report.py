"""Human-readable text output and reproducible base-R code generation."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

VERSION = "1.0.0"


def _rnum(v: float) -> str:
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, int):
        return str(v)
    f = float(v)
    if math.isnan(f):
        return "NA_real_"
    if math.isinf(f):
        return "Inf" if f > 0 else "-Inf"
    if f == int(f) and abs(f) < 1e15:
        return str(int(f))
    return repr(f)


def _rvec(values: Sequence[float]) -> str:
    return "c(" + ", ".join(_rnum(v) for v in values) + ")"


def _rstrvec(values: Sequence[str]) -> str:
    return "c(" + ", ".join('"' + str(v).replace('"', '\\"') + '"' for v in values) + ")"


def _rstr(value: str) -> str:
    return '"' + str(value).replace('"', '\\"') + '"'


def _fmt_float(v: float, digits: int = 6) -> str:
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if v is None:
        return "NA"
    if isinstance(v, str):
        return v
    f = float(v)
    if math.isnan(f):
        return "NA"
    if math.isinf(f):
        return "Inf" if f > 0 else "-Inf"
    if f != 0 and (abs(f) < 1e-4 or abs(f) >= 1e7):
        return f"{f:.4e}"
    return f"{f:.{digits}g}"


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.4e}"
    return f"{p:.6f}"


def format_result(result: Dict[str, object]) -> str:
    engine = result.get("engine")
    lines: List[str] = []
    if engine == "mann-whitney":
        lines.append(f"{result['method']}")
        lines.append(f"  n1 = {result['n1']}, n2 = {result['n2']}")
        lines.append(f"  U = {_fmt_float(result['u_statistic'])}, "
                     f"W = {_fmt_float(result['wilcoxon_w'])}")
        if result.get("z_statistic") is not None:
            lines.append(f"  z = {_fmt_float(result['z_statistic'])}")
        lines.append(f"  p-value = {_fmt_p(float(result['p_value']))}")
        ci = result["conf_int"]
        lines.append(
            f"  Hodges-Lehmann median difference = {_fmt_float(result['estimate'])} "
            f"({int(float(result['conf_level']) * 100)}% CI "
            f"{_fmt_float(ci[0])} to {_fmt_float(ci[1])})"
        )
        eff = result["effect_sizes"]
        lines.append(
            f"  Vargha-Delaney A = {_fmt_float(eff['vargha_delaney_a'])}, "
            f"Cliff's delta = {_fmt_float(eff['cliffs_delta'])}, "
            f"rank-biserial r = {_fmt_float(eff['rank_biserial'])}"
        )
        lines.append(f"  median(x) = {_fmt_float(result['median_x'])}, "
                     f"median(y) = {_fmt_float(result['median_y'])}")
    elif engine == "wilcoxon-paired":
        lines.append(f"{result['method']}")
        lines.append(f"  pairs = {result['n_pairs']}, non-zero = {result['n_nonzero']}, "
                     f"zeros = {result['n_zero']}")
        lines.append(f"  V = {_fmt_float(result['v_statistic'])}")
        if result.get("z_statistic") is not None:
            lines.append(f"  z = {_fmt_float(result['z_statistic'])}")
        lines.append(f"  p-value = {_fmt_p(float(result['p_value']))}")
        ci = result["conf_int"]
        lines.append(
            f"  Hodges-Lehmann pseudomedian = {_fmt_float(result['estimate'])} "
            f"({int(float(result['conf_level']) * 100)}% CI "
            f"{_fmt_float(ci[0])} to {_fmt_float(ci[1])})"
        )
        eff = result["effect_sizes"]
        lines.append(f"  matched-pairs rank-biserial r = "
                     f"{_fmt_float(eff['matched_pairs_rank_biserial'])}")
        lines.append(f"  median difference = {_fmt_float(result['median_difference'])}")
    elif engine == "kruskal":
        lines.append(f"{result['method']}")
        lines.append(f"  groups = {result['k']}, n = {result['n']}")
        for name, size, mr, med in zip(
            result["groups"], result["group_sizes"],
            result["group_mean_ranks"], result["group_medians"],
        ):
            lines.append(f"    {name}: n={size}, mean rank={_fmt_float(mr)}, "
                         f"median={_fmt_float(med)}")
        lines.append(f"  H = {_fmt_float(result['statistic'])}, df = {result['df']}, "
                     f"p-value = {_fmt_p(float(result['p_value']))}")
        eff = result["effect_sizes"]
        lines.append(f"  epsilon^2 = {_fmt_float(eff['epsilon_squared'])}, "
                     f"eta_H^2 = {_fmt_float(eff['eta_h_squared'])}")
        if result.get("posthoc"):
            lines.append("  Dunn post-hoc:")
            for pr in result["posthoc"]:
                lines.append(
                    f"    {pr['group_a']} vs {pr['group_b']}: "
                    f"z={_fmt_float(pr['z_statistic'])}, "
                    f"p={_fmt_p(float(pr['p_value']))}, "
                    f"p_adj={_fmt_p(float(pr['p_adjusted']))}"
                )
    elif engine == "friedman":
        lines.append(f"{result['method']}")
        lines.append(f"  blocks = {result['n_blocks']}, conditions = {result['k']}")
        for name, mr in zip(result["conditions"], result["mean_ranks"]):
            lines.append(f"    {name}: mean rank={_fmt_float(mr)}")
        lines.append(f"  Q = {_fmt_float(result['statistic'])}, df = {result['df']}, "
                     f"p-value = {_fmt_p(float(result['p_value']))}")
        lines.append(f"  Kendall's W = {_fmt_float(result['effect_sizes']['kendalls_w'])}")
        if result.get("posthoc"):
            lines.append(f"  {result.get('posthoc_method', 'conover').title()} post-hoc:")
            for pr in result["posthoc"]:
                stat = pr.get("t_statistic", pr.get("q_statistic"))
                lines.append(
                    f"    {pr['group_a']} vs {pr['group_b']}: "
                    f"stat={_fmt_float(stat)}, p={_fmt_p(float(pr['p_value']))}, "
                    f"p_adj={_fmt_p(float(pr['p_adjusted']))}"
                )
    elif engine == "exact-categorical":
        test = result.get("test")
        lines.append(f"{result['method']}")
        if test == "fisher-2x2":
            lines.append(f"  table = {result['table']}")
            lines.append(f"  p-value = {_fmt_p(float(result['p_value']))}, "
                         f"mid-p = {_fmt_p(float(result['mid_p_value']))}")
            lines.append(f"  odds ratio = {_fmt_float(result['odds_ratio'])}, "
                         f"conditional MLE OR = {_fmt_float(result['conditional_mle_odds_ratio'])}")
            ci = result["conf_int"]
            lines.append(f"  {int(float(result['conf_level']) * 100)}% exact CI for OR: "
                         f"{_fmt_float(ci[0])} to {_fmt_float(ci[1])}")
        elif test == "fisher-freeman-halton":
            lines.append(f"  table = {result['table']}, n = {result['n']}")
            lines.append(f"  p-value = {_fmt_p(float(result['p_value']))}")
        elif test == "cochran-armitage":
            lines.append(f"  events = {result['events']}, totals = {result['totals']}")
            lines.append(f"  z = {_fmt_float(result['z_statistic'])}, "
                         f"chi2 = {_fmt_float(result['statistic'])}, "
                         f"p-value = {_fmt_p(float(result['p_value']))}")
        elif test == "cochran-q":
            lines.append(f"  blocks = {result['n_blocks']}, conditions = {result['k']}")
            lines.append(f"  Q = {_fmt_float(result['statistic'])}, df = {result['df']}, "
                         f"p-value = {_fmt_p(float(result['p_value']))}")
        elif test == "exact-binomial":
            lines.append(f"  {result['successes']}/{result['trials']}, "
                         f"p-hat = {_fmt_float(result['proportion'])}")
            lines.append(f"  p-value = {_fmt_p(float(result['p_value']))}")
            ci = result["conf_int"]
            lines.append(f"  {int(float(result['conf_level']) * 100)}% Clopper-Pearson CI: "
                         f"{_fmt_float(ci[0])} to {_fmt_float(ci[1])}")
        elif test in ("spearman", "kendall"):
            lines.append(f"  n = {result['n']}, "
                         f"{result['estimate_name']} = {_fmt_float(result['estimate'])}")
            lines.append(f"  statistic ({result['statistic_name']}) = "
                         f"{_fmt_float(result['statistic'])}, "
                         f"p-value = {_fmt_p(float(result['p_value']))}")
            ci = result.get("conf_int")
            if ci and all(isinstance(v, float) and v == v for v in ci):
                lines.append(
                    f"  {int(float(result['conf_level']) * 100)}% CI: "
                    f"{_fmt_float(ci[0])} to {_fmt_float(ci[1])}"
                )
        else:
            lines.append(_fallback(result))
    elif engine == "engines":
        for item in result["engines"]:
            lines.append(f"{item['name']}: {item['summary']}")
    elif engine in ("plot-comparison", "plot-hl-ci"):
        lines.append(f"{result['method']}")
        lines.append(f"  wrote {result['svg_path']} ({result['bytes']} bytes)")
        if "p_value" in result and result["p_value"] is not None:
            lines.append(f"  p-value = {_fmt_p(float(result['p_value']))}")
        if "intervals" in result:
            lines.append(f"  intervals = {result['intervals']}")
    else:
        lines.append(_fallback(result))

    notes = result.get("notes") or []
    for note in notes:
        lines.append(f"  note: {note}")
    return "\n".join(lines)


def _fallback(result: Dict[str, object]) -> str:
    parts = []
    for key, val in result.items():
        if isinstance(val, (dict, list)):
            continue
        parts.append(f"{key}={_fmt_float(val) if isinstance(val, float) else val}")
    return "  " + ", ".join(parts)


# ---------------------------------------------------------------------------
# Base-R reproductions
# ---------------------------------------------------------------------------


def _ralt(alternative: str) -> str:
    return {"two-sided": "two.sided"}.get(alternative, alternative)


def r_mann_whitney(x, y, exact, correct, alternative, conf_level) -> str:
    exact_r = "TRUE" if exact else "FALSE"
    return "\n".join([
        "# clinical-nonparam 1.0.0 -- reproducible base-R cross-check",
        f"x <- {_rvec(x)}",
        f"y <- {_rvec(y)}",
        f"wilcox.test(x, y, alternative = {_rstr(_ralt(alternative))}, exact = {exact_r}, "
        f"correct = {'TRUE' if correct else 'FALSE'}, conf.int = TRUE, "
        f"conf.level = {_rnum(conf_level)})",
        "# Hodges-Lehmann estimate and CI are returned as $estimate and $conf.int",
    ]) + "\n"


def r_wilcoxon(diffs, exact, correct, alternative, conf_level) -> str:
    exact_r = "TRUE" if exact else "FALSE"
    return "\n".join([
        "# clinical-nonparam 1.0.0 -- reproducible base-R cross-check",
        f"d <- {_rvec(diffs)}",
        f"wilcox.test(d, alternative = {_rstr(_ralt(alternative))}, exact = {exact_r}, "
        f"correct = {'TRUE' if correct else 'FALSE'}, conf.int = TRUE, "
        f"conf.level = {_rnum(conf_level)})",
    ]) + "\n"


def r_kruskal(groups: Dict[str, Sequence[float]], posthoc: str) -> str:
    names: List[str] = []
    values: List[float] = []
    for name, vals in groups.items():
        names.extend([name] * len(vals))
        values.extend(vals)
    return "\n".join([
        "# clinical-nonparam 1.0.0 -- reproducible base-R cross-check",
        f"value <- {_rvec(values)}",
        f"group <- factor({_rstrvec(names)})",
        "kruskal.test(value, group)",
        "# Dunn post-hoc (Dunn 1964) with " + posthoc + " adjustment",
        "rk <- rank(value)",
        "n <- length(value)",
        "N <- table(group)",
        "R <- tapply(rk, group, sum)",
        "z <- outer(R / N, R / N, function(a, b) a - b) /",
        "     sqrt((n * (n + 1) / 12) * outer(1 / N, 1 / N, '+'))",
        "p <- 2 * pnorm(-abs(z))",
        "p.adjust(p[lower.tri(p)], method = " + _rstr(posthoc) + ")",
    ]) + "\n"


def r_friedman(matrix, names: Sequence[str], posthoc_method: str) -> str:
    b = len(matrix)
    k = len(matrix[0]) if matrix else 0
    flat = [v for row in matrix for v in row]
    return "\n".join([
        "# clinical-nonparam 1.0.0 -- reproducible base-R cross-check",
        f"m <- matrix({_rvec(flat)}, nrow = {b}, ncol = {k}, byrow = TRUE)",
        "friedman.test(m)",
        "# Kendall's W = Q / (blocks * (conditions - 1))",
        f"# post-hoc: {posthoc_method}",
    ]) + "\n"


def r_fisher(table) -> str:
    flat = [v for row in table for v in row]
    r = len(table)
    c = len(table[0])
    return "\n".join([
        "# clinical-nonparam 1.0.0 -- reproducible base-R cross-check",
        f"tbl <- matrix({_rvec(flat)}, nrow = {r}, ncol = {c}, byrow = TRUE)",
        "fisher.test(tbl)",
        "fisher.test(tbl, alternative = 'two.sided')$p.value",
    ]) + "\n"


def r_trend(events, totals, scores) -> str:
    return "\n".join([
        "# clinical-nonparam 1.0.0 -- reproducible base-R cross-check",
        f"events <- {_rvec(events)}",
        f"totals <- {_rvec(totals)}",
        f"score <- {_rvec(scores)}",
        "prop.trend.test(events, totals, score = score)",
    ]) + "\n"


def r_cochran_q(matrix) -> str:
    b = len(matrix)
    k = len(matrix[0]) if matrix else 0
    flat = [v for row in matrix for v in row]
    return "\n".join([
        "# clinical-nonparam 1.0.0 -- reproducible base-R cross-check",
        f"m <- matrix({_rvec(flat)}, nrow = {b}, ncol = {k}, byrow = TRUE)",
        f"k <- {k}",
        "C <- colSums(m)",
        "R <- rowSums(m)",
        "Q <- (k - 1) * (k * sum(C^2) - sum(C)^2) / (k * sum(R) - sum(R^2))",
        "pchisq(Q, df = k - 1, lower.tail = FALSE)",
    ]) + "\n"


def r_binomial(k: int, n: int, p0: float, conf_level: float) -> str:
    return "\n".join([
        "# clinical-nonparam 1.0.0 -- reproducible base-R cross-check",
        f"binom.test({k}, {n}, p = {_rnum(p0)}, conf.level = {_rnum(conf_level)})",
    ]) + "\n"


def r_correlation(x, y, method: str) -> str:
    return "\n".join([
        "# clinical-nonparam 1.0.0 -- reproducible base-R cross-check",
        f"x <- {_rvec(x)}",
        f"y <- {_rvec(y)}",
        f"cor.test(x, y, method = {_rstr(method)})",
    ]) + "\n"
