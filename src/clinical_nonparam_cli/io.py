"""Input parsing for CSV and JSON tables (standard library only)."""

from __future__ import annotations

import csv
import io
import json
import math
import sys
from typing import Dict, List, Optional, Sequence, Tuple

MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", ".", "-"}


class Table:
    """A simple column-oriented table that preserves column order."""

    def __init__(self, columns: Dict[str, List[str]]):
        self.columns = columns
        lengths = {len(v) for v in columns.values()}
        if len(lengths) > 1:
            raise ValueError("all columns must have the same length")
        self.n_rows = lengths.pop() if lengths else 0

    @property
    def column_names(self) -> List[str]:
        return list(self.columns.keys())

    def values(self, name: str) -> List[str]:
        if name not in self.columns:
            raise KeyError(f"column {name!r} not found; available: {self.column_names}")
        return self.columns[name]

    def numeric(self, name: str) -> List[float]:
        out: List[float] = []
        for raw in self.values(name):
            val = to_float(raw)
            if val is None:
                raise ValueError(f"column {name!r} contains a non-numeric value: {raw!r}")
            out.append(val)
        return out

    def numeric_optional(self, name: str) -> List[Optional[float]]:
        return [to_float(v) for v in self.values(name)]

    def complete_rows(self, names: Sequence[str]) -> List[Tuple[str, ...]]:
        rows = []
        cols = [self.values(n) for n in names]
        for row in zip(*cols):
            if all(not is_missing(v) for v in row):
                rows.append(row)
        return rows


def is_missing(raw: object) -> bool:
    if raw is None:
        return True
    if isinstance(raw, float) and math.isnan(raw):
        return True
    return str(raw).strip().lower() in MISSING_TOKENS


def to_float(raw: object) -> Optional[float]:
    if is_missing(raw):
        return None
    try:
        val = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if math.isnan(val):
        return None
    return val


def read_table(path: str) -> Table:
    """Read a CSV or JSON table.  Use ``-`` for standard input."""
    if path == "-":
        text = sys.stdin.read()
        return _parse_text(text, default_format="csv")
    lower = path.lower()
    if lower.endswith(".json"):
        with open(path, "r", encoding="utf-8") as fh:
            return _parse_json(json.load(fh))
    with open(path, "r", encoding="utf-8", newline="") as fh:
        return _parse_csv(fh.read())


def _parse_text(text: str, default_format: str = "csv") -> Table:
    stripped = text.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        return _parse_json(json.loads(text))
    return _parse_csv(text)


def _parse_csv(text: str) -> Table:
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration:
        raise ValueError("empty CSV input")
    header = [h.strip() for h in header]
    columns: Dict[str, List[str]] = {h: [] for h in header}
    for row in reader:
        if not row or all(not c.strip() for c in row):
            continue
        if len(row) < len(header):
            row = row + [""] * (len(header) - len(row))
        for h, v in zip(header, row):
            columns[h].append(v.strip())
    return Table(columns)


def _parse_json(payload: object) -> Table:
    if isinstance(payload, list):
        if not payload:
            raise ValueError("empty JSON array")
        if not isinstance(payload[0], dict):
            raise ValueError("JSON array must contain objects")
        names: List[str] = []
        for rec in payload:
            for key in rec:
                if key not in names:
                    names.append(key)
        columns = {name: [] for name in names}
        for rec in payload:
            for name in names:
                columns[name].append("" if rec.get(name) is None else str(rec.get(name)))
        return Table(columns)
    if isinstance(payload, dict):
        if "columns" in payload and "data" in payload:
            names = list(payload["columns"])
            rows = payload["data"]
            columns = {name: [] for name in names}
            for row in rows:
                for name, val in zip(names, row):
                    columns[name].append("" if val is None else str(val))
            return Table(columns)
        columns = {}
        for key, vals in payload.items():
            if not isinstance(vals, list):
                raise ValueError("JSON object values must be arrays")
            columns[key] = ["" if v is None else str(v) for v in vals]
        return Table(columns)
    raise ValueError("unsupported JSON structure")


def grouped_numeric(table: Table, group_col: str, value_col: str) -> Dict[str, List[float]]:
    """Group a numeric column by a categorical column, dropping missing rows."""
    groups: Dict[str, List[float]] = {}
    for g, v in table.complete_rows([group_col, value_col]):
        val = to_float(v)
        if val is None:
            continue
        groups.setdefault(g, []).append(val)
    if not groups:
        raise ValueError("no complete rows for the requested columns")
    return groups


def paired_numeric(table: Table, a_col: str, b_col: str) -> Tuple[List[float], List[float]]:
    xs: List[float] = []
    ys: List[float] = []
    for a, b in table.complete_rows([a_col, b_col]):
        fa, fb = to_float(a), to_float(b)
        if fa is None or fb is None:
            continue
        xs.append(fa)
        ys.append(fb)
    if not xs:
        raise ValueError("no complete pairs for the requested columns")
    return xs, ys


def parse_number_list(text: str) -> List[float]:
    parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
    return [float(p) for p in parts]


def parse_table_string(text: str) -> List[List[int]]:
    """Parse ``"a,b;c,d"`` or ``"a,b,c,d"`` into a 2x2 / R x C integer table."""
    rows = [r for r in text.split(";") if r.strip()]
    if len(rows) == 1:
        vals = [float(v) for v in rows[0].split(",") if v.strip()]
        if len(vals) != 4:
            raise ValueError("a single-row table string must contain 4 counts")
        return [[int(vals[0]), int(vals[1])], [int(vals[2]), int(vals[3])]]
    return [[int(float(v)) for v in row.split(",") if v.strip()] for row in rows]


def contingency_from_rows(
    table: Table, row_col: str, col_col: str
) -> Tuple[List[List[int]], List[str], List[str]]:
    rows = sorted({r for r in table.values(row_col) if not is_missing(r)})
    cols = sorted({c for c in table.values(col_col) if not is_missing(c)})
    index = {(r, c): 0 for r in rows for c in cols}
    for r, c in zip(table.values(row_col), table.values(col_col)):
        if is_missing(r) or is_missing(c):
            continue
        index[(r, c)] = index.get((r, c), 0) + 1
    mat = [[index[(r, c)] for c in cols] for r in rows]
    return mat, rows, cols
