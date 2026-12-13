"""Command-line interface for clinical-nonparam."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Sequence

from . import categorical, io, kruskal, mannwhitney, report, svg, wilcoxon
from .friedman import friedman as friedman_test
from .version import __version__

ENGINES = [
    {
        "name": "mann-whitney",
        "summary": "Wilcoxon-Mann-Whitney rank-sum test with Hodges-Lehmann shift and CI",
        "inputs": ["--input", "--group", "--outcome", "--x", "--y"],
        "options": ["--exact", "--no-exact", "--correct", "--alternative", "--conf-level"],
        "outputs": ["u_statistic", "wilcoxon_w", "z_statistic", "p_value", "estimate",
                    "conf_int", "effect_sizes"],
    },
    {
        "name": "wilcoxon-paired",
        "summary": "Wilcoxon signed-rank test with Walsh Hodges-Lehmann pseudomedian",
        "inputs": ["--input", "--before", "--after", "--difference"],
        "options": ["--exact", "--no-exact", "--correct", "--alternative", "--conf-level"],
        "outputs": ["v_statistic", "z_statistic", "p_value", "estimate", "conf_int",
                    "effect_sizes"],
    },
    {
        "name": "kruskal",
        "summary": "Kruskal-Wallis H test with Dunn post-hoc and multiplicity adjustment",
        "inputs": ["--input", "--group", "--outcome"],
        "options": ["--posthoc", "--alternative"],
        "outputs": ["statistic", "df", "p_value", "effect_sizes", "posthoc"],
    },
    {
        "name": "friedman",
        "summary": "Friedman rank test with Kendall's W and Conover/Nemenyi post-hoc",
        "inputs": ["--input", "--subject", "--condition", "--outcome", "--wide", "--conditions"],
        "options": ["--posthoc", "--posthoc-method"],
        "outputs": ["statistic", "df", "p_value", "effect_sizes", "posthoc"],
    },
    {
        "name": "exact-categorical",
        "summary": "Fisher / Freeman-Halton / Cochran-Armitage / Cochran's Q / binomial / rank correlation",
        "inputs": ["--test", "--table", "--input", "--row", "--col", "--events", "--totals",
                   "--successes", "--trials", "--x", "--y"],
        "options": ["--alternative", "--exact", "--conf-level", "--scores", "--seed"],
        "outputs": ["p_value", "odds_ratio", "conf_int", "statistic", "estimate"],
    },
    {
        "name": "plot-comparison",
        "summary": "Deterministic SVG group-comparison box plot with jittered points",
        "inputs": ["--input", "--group", "--outcome", "--out"],
        "options": ["--title"],
        "outputs": ["svg_path"],
    },
    {
        "name": "plot-hl-ci",
        "summary": "Deterministic SVG forest plot of Hodges-Lehmann shifts and 95% CIs",
        "inputs": ["--input", "--group", "--outcome", "--out"],
        "options": ["--title"],
        "outputs": ["svg_path"],
    },
]


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p.add_argument("--r-code", action="store_true", help="print an equivalent base-R script")


def _add_exact_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--exact", dest="exact", action="store_true", default=None,
                   help="force the exact permutation p-value")
    p.add_argument("--no-exact", dest="exact", action="store_false",
                   help="force the asymptotic approximation")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinical-nonparam",
        description="Nonparametric and exact clinical biostatistics tests, rank-based "
                    "effect sizes, and Hodges-Lehmann confidence intervals.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("mann-whitney", help="two-sample Wilcoxon-Mann-Whitney")
    p.add_argument("--input", "-i", required=True)
    p.add_argument("--group")
    p.add_argument("--outcome")
    p.add_argument("--x")
    p.add_argument("--y")
    _add_exact_flags(p)
    p.add_argument("--correct", action="store_true",
                   help="continuity correction for the normal approximation")
    p.add_argument("--alternative", choices=["two-sided", "less", "greater"],
                   default="two-sided")
    p.add_argument("--conf-level", type=float, default=0.95)
    _add_common(p)

    p = sub.add_parser("wilcoxon-paired", help="paired Wilcoxon signed-rank")
    p.add_argument("--input", "-i", required=True)
    p.add_argument("--before")
    p.add_argument("--after")
    p.add_argument("--difference")
    _add_exact_flags(p)
    p.add_argument("--correct", action="store_true")
    p.add_argument("--alternative", choices=["two-sided", "less", "greater"],
                   default="two-sided")
    p.add_argument("--conf-level", type=float, default=0.95)
    _add_common(p)

    p = sub.add_parser("kruskal", help="Kruskal-Wallis with Dunn post-hoc")
    p.add_argument("--input", "-i", required=True)
    p.add_argument("--group", required=True)
    p.add_argument("--outcome", required=True)
    p.add_argument("--posthoc", choices=["holm", "bonferroni", "bh", "none"],
                   default="holm")
    p.add_argument("--alternative", choices=["two-sided", "less", "greater"],
                   default="two-sided")
    _add_common(p)

    p = sub.add_parser("friedman", help="Friedman test with post-hoc comparisons")
    p.add_argument("--input", "-i", required=True)
    p.add_argument("--subject")
    p.add_argument("--condition")
    p.add_argument("--outcome")
    p.add_argument("--wide", action="store_true",
                   help="treat each row as a subject and numeric columns as conditions")
    p.add_argument("--conditions",
                   help="comma-separated wide-format condition columns")
    p.add_argument("--posthoc", choices=["holm", "bonferroni", "bh", "none"],
                   default="holm")
    p.add_argument("--posthoc-method", choices=["conover", "nemenyi"], default="conover")
    _add_common(p)

    p = sub.add_parser("exact-categorical", help="exact / trend categorical tests")
    p.add_argument("--test", required=True,
                   choices=["fisher", "freeman-halton", "trend", "cochran-q",
                            "binomial", "spearman", "kendall"])
    p.add_argument("--input", "-i")
    p.add_argument("--table", help="counts, e.g. '8,2;3,9' or '8,2,3,9'")
    p.add_argument("--row")
    p.add_argument("--col")
    p.add_argument("--group")
    p.add_argument("--events")
    p.add_argument("--totals")
    p.add_argument("--scores")
    p.add_argument("--successes", type=int)
    p.add_argument("--trials", type=int)
    p.add_argument("--p0", type=float, default=0.5)
    p.add_argument("--x")
    p.add_argument("--y")
    p.add_argument("--conditions",
                   help="comma-separated wide-format condition columns (Cochran's Q)")
    p.add_argument("--subject")
    p.add_argument("--condition")
    p.add_argument("--outcome")
    p.add_argument("--alternative", choices=["two-sided", "less", "greater"],
                   default="two-sided")
    p.add_argument("--exact", dest="exact", action="store_true", default=None)
    p.add_argument("--no-exact", dest="exact", action="store_false")
    p.add_argument("--conf-level", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=20240101)
    p.add_argument("--n-sim", type=int, default=20000)
    _add_common(p)

    p = sub.add_parser("plot-comparison", help="SVG group-comparison plot")
    p.add_argument("--input", "-i", required=True)
    p.add_argument("--group", required=True)
    p.add_argument("--outcome", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--title", default="Group comparison")
    _add_common(p)

    p = sub.add_parser("plot-hl-ci", help="SVG Hodges-Lehmann / pairwise shift forest plot")
    p.add_argument("--input", "-i", required=True)
    p.add_argument("--group", required=True)
    p.add_argument("--outcome", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--title", default="Hodges-Lehmann shift with 95% CI")
    _add_common(p)

    p = sub.add_parser("engines", help="list analytical engines as JSON")
    p.add_argument("--json", action="store_true")

    return parser


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj):
            return None
        if math.isinf(obj):
            return "Inf" if obj > 0 else "-Inf"
        return obj
    return obj


def _emit(result: Dict[str, object], args) -> int:
    rcode = result.pop("_r_code", None)
    if getattr(args, "json", False):
        print(json.dumps(_jsonable(result), indent=2, ensure_ascii=False))
    elif getattr(args, "r_code", False) and rcode:
        print(rcode, end="")
    else:
        print(report.format_result(result))
    return 0


def _two_groups(table: io.Table, group_col: str, value_col: str):
    groups = io.grouped_numeric(table, group_col, value_col)
    names = sorted(groups)
    if len(names) != 2:
        raise ValueError(f"expected exactly 2 groups, found {len(names)}: {names}")
    return names[0], groups[names[0]], names[1], groups[names[1]]


def _matrix_from_long(table: io.Table, subject_col: str, condition_col: str,
                      value_col: str):
    rows = table.complete_rows([subject_col, condition_col, value_col])
    subjects: List[str] = []
    conditions: List[str] = []
    index = {}
    for r in rows:
        if r[0] not in subjects:
            subjects.append(r[0])
        if r[1] not in conditions:
            conditions.append(r[1])
        index[(r[0], r[1])] = io.to_float(r[2])
    matrix = []
    for s in subjects:
        row = []
        for c in conditions:
            v = index.get((s, c))
            if v is None:
                raise ValueError(f"missing value for subject {s!r}, condition {c!r}")
            row.append(v)
        matrix.append(row)
    return matrix, conditions


def _wide_matrix(table: io.Table, subject_col: str | None,
                 conditions: Sequence[str] | None):
    if conditions:
        cols = [c.strip() for c in conditions if c.strip()]
    else:
        cols = [c for c in table.column_names if c != subject_col]
    if len(cols) < 2:
        raise ValueError("wide format needs at least two condition columns")
    matrix = []
    for i in range(table.n_rows):
        row = []
        for c in cols:
            v = io.to_float(table.values(c)[i])
            if v is None:
                raise ValueError(f"missing value in column {c!r}, row {i + 1}")
            row.append(v)
        matrix.append(row)
    return matrix, cols


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------


def _cmd_mann_whitney(args) -> int:
    table = io.read_table(args.input)
    if args.x and args.y:
        x = table.numeric(args.x)
        y = table.numeric(args.y)
        x_name, y_name = args.x, args.y
    elif args.group and args.outcome:
        x_name, x, y_name, y = _two_groups(table, args.group, args.outcome)
    else:
        raise ValueError("provide either --x/--y or --group/--outcome")

    result = mannwhitney.mann_whitney(
        x, y, exact=args.exact, correct=args.correct,
        conf_level=args.conf_level, alternative=args.alternative,
    )
    result["group_x"] = x_name
    result["group_y"] = y_name
    result["_r_code"] = report.r_mann_whitney(
        x, y, bool(result["exact"]), args.correct, args.alternative, args.conf_level
    )
    return _emit(result, args)


def _cmd_wilcoxon(args) -> int:
    table = io.read_table(args.input)
    if args.difference:
        diffs = table.numeric(args.difference)
    elif args.before and args.after:
        before, after = io.paired_numeric(table, args.before, args.after)
        diffs = [b - a for b, a in zip(before, after)]
    else:
        raise ValueError("provide --difference or --before/--after")

    result = wilcoxon.wilcoxon_signed_rank(
        diffs, exact=args.exact, correct=args.correct,
        conf_level=args.conf_level, alternative=args.alternative,
    )
    result["_r_code"] = report.r_wilcoxon(
        diffs, bool(result["exact"]), args.correct, args.alternative, args.conf_level
    )
    return _emit(result, args)


def _cmd_kruskal(args) -> int:
    table = io.read_table(args.input)
    groups = io.grouped_numeric(table, args.group, args.outcome)
    groups = {k: groups[k] for k in sorted(groups)}
    result = kruskal.kruskal_wallis(
        groups, posthoc=None if args.posthoc == "none" else args.posthoc,
        alternative=args.alternative,
    )
    result["_r_code"] = report.r_kruskal(groups, args.posthoc)
    return _emit(result, args)


def _cmd_friedman(args) -> int:
    table = io.read_table(args.input)
    if args.wide:
        conditions = args.conditions.split(",") if args.conditions else None
        matrix, names = _wide_matrix(table, args.subject, conditions)
    else:
        if not (args.subject and args.condition and args.outcome):
            raise ValueError("long format requires --subject, --condition and --outcome")
        matrix, names = _matrix_from_long(table, args.subject, args.condition, args.outcome)
    result = friedman_test(
        matrix, condition_names=names,
        posthoc=None if args.posthoc == "none" else args.posthoc,
        posthoc_method=args.posthoc_method,
    )
    result["_r_code"] = report.r_friedman(matrix, names, args.posthoc_method)
    return _emit(result, args)


def _cmd_exact_categorical(args) -> int:
    test = args.test
    if test == "fisher":
        if args.table:
            table = io.parse_table_string(args.table)
        elif args.input and args.row and args.col:
            table = io.contingency_from_rows(io.read_table(args.input), args.row, args.col)[0]
        else:
            raise ValueError("fisher requires --table or --input with --row/--col")
        result = categorical.fisher_2x2(table, alternative=args.alternative,
                                        conf_level=args.conf_level)
        result["_r_code"] = report.r_fisher(table)
    elif test == "freeman-halton":
        if args.table:
            table = io.parse_table_string(args.table)
        elif args.input and args.row and args.col:
            table = io.contingency_from_rows(io.read_table(args.input), args.row, args.col)[0]
        else:
            raise ValueError("freeman-halton requires --table or --input with --row/--col")
        result = categorical.fisher_freeman_halton(
            table, simulate=args.exact is False, n_sim=args.n_sim, seed=args.seed
        )
        result["_r_code"] = report.r_fisher(table)
    elif test == "trend":
        if args.input and args.group and args.events and args.totals:
            table = io.read_table(args.input)
            rows = table.complete_rows([args.group, args.events, args.totals])
            # Row order defines the ordered exposure/dose sequence.
            events = [int(float(r[1])) for r in rows]
            totals = [int(float(r[2])) for r in rows]
            scores = io.parse_number_list(args.scores) if args.scores else None
        elif args.events and args.totals:
            events = [int(float(v)) for v in io.parse_number_list(args.events)]
            totals = [int(float(v)) for v in io.parse_number_list(args.totals)]
            scores = io.parse_number_list(args.scores) if args.scores else None
        else:
            raise ValueError("trend requires --events/--totals or --input with columns")
        result = categorical.cochran_armitage(
            events, totals, scores=scores, exact=bool(args.exact),
            n_sim=args.n_sim, seed=args.seed,
        )
        result["_r_code"] = report.r_trend(
            events, totals, scores if scores else [float(i + 1) for i in range(len(events))]
        )
    elif test == "cochran-q":
        if args.table:
            matrix = [[int(float(v)) for v in row.split(",") if v.strip()]
                      for row in args.table.split(";") if row.strip()]
        elif args.input and args.condition and args.outcome and args.subject:
            table = io.read_table(args.input)
            matrix, _ = _matrix_from_long(table, args.subject, args.condition, args.outcome)
        elif args.input and args.conditions:
            table = io.read_table(args.input)
            matrix, _ = _wide_matrix(table, args.subject, args.conditions.split(","))
        else:
            raise ValueError("cochran-q requires --table or long/wide input")
        result = categorical.cochran_q(matrix)
        result["_r_code"] = report.r_cochran_q(matrix)
    elif test == "binomial":
        if args.successes is None or args.trials is None:
            raise ValueError("binomial requires --successes and --trials")
        result = categorical.exact_binomial(
            args.successes, args.trials, p0=args.p0,
            conf_level=args.conf_level, alternative=args.alternative,
        )
        result["_r_code"] = report.r_binomial(
            args.successes, args.trials, args.p0, args.conf_level
        )
    elif test in ("spearman", "kendall"):
        if not (args.input and args.x and args.y):
            raise ValueError(f"{test} requires --input with --x and --y")
        table = io.read_table(args.input)
        x, y = io.paired_numeric(table, args.x, args.y)
        func = categorical.spearman if test == "spearman" else categorical.kendall
        result = func(x, y, exact=args.exact, alternative=args.alternative,
                      conf_level=args.conf_level)
        result["_r_code"] = report.r_correlation(x, y, test)
    else:  # pragma: no cover - argparse restricts choices
        raise ValueError(f"unknown test: {test}")
    return _emit(result, args)


def _cmd_plot_comparison(args) -> int:
    table = io.read_table(args.input)
    groups = io.grouped_numeric(table, args.group, args.outcome)
    groups = {k: groups[k] for k in sorted(groups)}
    if len(groups) < 2:
        raise ValueError("at least two groups are required for a comparison plot")

    if len(groups) == 2:
        names = list(groups)
        stats = mannwhitney.mann_whitney(groups[names[0]], groups[names[1]])
        stat_lines = [
            ("p-value", report._fmt_p(float(stats["p_value"]))),
            ("Cliff's delta", report._fmt_float(stats["effect_sizes"]["cliffs_delta"])),
            ("HL shift", report._fmt_float(stats["estimate"])),
        ]
    else:
        stats = kruskal.kruskal_wallis(groups)
        stat_lines = [
            ("p-value", report._fmt_p(float(stats["p_value"]))),
            ("epsilon^2", report._fmt_float(stats["effect_sizes"]["epsilon_squared"])),
            ("groups", str(len(groups))),
        ]

    text = svg.comparison_svg(groups, args.title, stat_lines, y_label=args.outcome)
    _write(args.out, text)
    result = {
        "engine": "plot-comparison",
        "method": "SVG group comparison",
        "svg_path": args.out,
        "bytes": len(text.encode("utf-8")),
        "groups": {k: len(v) for k, v in groups.items()},
        "test": stats["engine"],
        "p_value": stats["p_value"],
    }
    return _emit(result, args)


def _cmd_plot_hl_ci(args) -> int:
    table = io.read_table(args.input)
    groups = io.grouped_numeric(table, args.group, args.outcome)
    groups = {k: groups[k] for k in sorted(groups)}
    if len(groups) < 2:
        raise ValueError("at least two groups are required")

    names = list(groups)
    pairs = []
    if len(names) == 2:
        res = mannwhitney.mann_whitney(groups[names[0]], groups[names[1]])
        pairs.append({
            "label": f"{names[0]} - {names[1]}",
            "estimate": res["estimate"],
            "lower": res["conf_int"][0],
            "upper": res["conf_int"][1],
        })
    else:
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                res = mannwhitney.mann_whitney(groups[names[i]], groups[names[j]])
                pairs.append({
                    "label": f"{names[i]} - {names[j]}",
                    "estimate": res["estimate"],
                    "lower": res["conf_int"][0],
                    "upper": res["conf_int"][1],
                })
    text = svg.hl_ci_svg(pairs, args.title)
    _write(args.out, text)
    result = {
        "engine": "plot-hl-ci",
        "method": "SVG Hodges-Lehmann forest plot",
        "svg_path": args.out,
        "bytes": len(text.encode("utf-8")),
        "intervals": len(pairs),
        "pairs": pairs,
    }
    return _emit(result, args)


def _write(path: str, text: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _cmd_engines(args) -> int:
    result = {"engine": "engines", "version": __version__, "engines": ENGINES}
    print(json.dumps(_jsonable(result), indent=2, ensure_ascii=False))
    return 0


HANDLERS = {
    "mann-whitney": _cmd_mann_whitney,
    "wilcoxon-paired": _cmd_wilcoxon,
    "kruskal": _cmd_kruskal,
    "friedman": _cmd_friedman,
    "exact-categorical": _cmd_exact_categorical,
    "plot-comparison": _cmd_plot_comparison,
    "plot-hl-ci": _cmd_plot_hl_ci,
    "engines": _cmd_engines,
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return HANDLERS[args.command](args)
    except (ValueError, KeyError, OSError) as exc:
        print(f"clinical-nonparam: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
