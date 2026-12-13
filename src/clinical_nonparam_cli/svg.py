"""Deterministic, dependency-free SVG plots.

Coordinates are snapped to six decimals and then formatted with two decimals,
so the same inputs produce byte-identical SVG on macOS ARM64 and Linux x86_64.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

PALETTE = ["#3b6ea5", "#d1495b", "#edae49", "#00798c", "#8a5a44", "#6a4c93"]
FONT = "font-family=\"Helvetica, Arial, sans-serif\""
INK = "#1f2933"
MUTED = "#52606d"
GRID = "#d9e2ec"


def _fmt(value: float) -> str:
    if abs(value) < 5e-7:
        value = 0.0
    snapped = round(round(float(value), 6), 2)
    if snapped == 0:
        snapped = 0.0
    return f"{snapped:.2f}"


def _esc(text: object) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def quantile(sorted_values: Sequence[float], p: float) -> float:
    """Linear-interpolation quantile (type 7, matching R's default)."""
    n = len(sorted_values)
    if n == 0:
        raise ValueError("empty sequence")
    if n == 1:
        return float(sorted_values[0])
    h = (n - 1) * p
    lo = int(math.floor(h))
    hi = min(lo + 1, n - 1)
    frac = h - lo
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])


def _nice_ticks(lo: float, hi: float, count: int = 5) -> List[float]:
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / count
    mag = 10 ** math.floor(math.log10(raw))
    for mult in (1, 2, 2.5, 5, 10):
        step = mult * mag
        if step >= raw:
            break
    start = math.ceil(lo / step) * step
    ticks = []
    v = start
    while v <= hi + step * 1e-9:
        ticks.append(round(v, 10))
        v += step
    return ticks


class _Canvas:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.parts: List[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}" '
            f'role="img">'
        ]

    def rect(self, x: float, y: float, w: float, h: float, fill: str,
             stroke: str = "none", sw: float = 1.0, rx: float = 0.0,
             opacity: float | None = None):
        extra = f' rx="{_fmt(rx)}"' if rx else ""
        op = f' fill-opacity="{_fmt(opacity)}"' if opacity is not None else ""
        self.parts.append(
            f'<rect x="{_fmt(x)}" y="{_fmt(y)}" width="{_fmt(max(0.0, w))}" '
            f'height="{_fmt(max(0.0, h))}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{_fmt(sw)}"{extra}{op}/>'
        )

    def line(self, x1: float, y1: float, x2: float, y2: float, stroke: str = INK,
             sw: float = 1.0, dash: str | None = None):
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<line x1="{_fmt(x1)}" y1="{_fmt(y1)}" x2="{_fmt(x2)}" y2="{_fmt(y2)}" '
            f'stroke="{stroke}" stroke-width="{_fmt(sw)}"{dash_attr}/>'
        )

    def circle(self, cx: float, cy: float, r: float, fill: str,
               stroke: str = "none", sw: float = 1.0, opacity: float | None = None):
        op = f' fill-opacity="{_fmt(opacity)}"' if opacity is not None else ""
        self.parts.append(
            f'<circle cx="{_fmt(cx)}" cy="{_fmt(cy)}" r="{_fmt(r)}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{_fmt(sw)}"{op}/>'
        )

    def text(self, x: float, y: float, content: object, size: float = 12,
             fill: str = INK, anchor: str = "start", weight: str = "normal"):
        self.parts.append(
            f'<text x="{_fmt(x)}" y="{_fmt(y)}" font-size="{_fmt(size)}" '
            f'fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" '
            f'{FONT}>{_esc(content)}</text>'
        )

    def finish(self) -> str:
        return "\n".join(self.parts + ["</svg>", ""])


def _axis(canvas: _Canvas, left: float, right: float, top: float, bottom: float,
          ymin: float, ymax: float, ticks: Sequence[float], label: str = ""):
    def sy(v: float) -> float:
        return bottom - (v - ymin) / (ymax - ymin) * (bottom - top)

    for t in ticks:
        y = sy(t)
        canvas.line(left, y, right, y, GRID, 0.8)
        canvas.text(left - 10, y + 4, f"{t:g}", 11, MUTED, "end")
    canvas.line(left, top, left, bottom, INK, 1.2)
    canvas.line(left, bottom, right, bottom, INK, 1.2)
    if label:
        canvas.text(left - 52, top - 16, label, 12, MUTED)
    return sy


def comparison_svg(
    groups: Dict[str, Sequence[float]],
    title: str,
    stat_lines: Sequence[Tuple[str, str]],
    y_label: str = "value",
) -> str:
    names = list(groups.keys())
    all_values = [v for name in names for v in groups[name]]
    if not all_values:
        raise ValueError("no data to plot")
    lo = min(all_values)
    hi = max(all_values)
    if hi == lo:
        hi = lo + 1.0
    pad = (hi - lo) * 0.10
    ymin, ymax = lo - pad, hi + pad
    width, height = 780, 520
    left, right, top, bottom = 84.0, width - 236.0, 58.0, height - 78.0
    canvas = _Canvas(width, height)
    canvas.text(left, 26, title, 17, INK, "start", "bold")
    ticks = _nice_ticks(ymin, ymax, 6)
    sy = _axis(canvas, left, right, top, bottom, ymin, ymax, ticks, y_label)

    slot = (right - left) / len(names)
    box_w = min(96.0, slot * 0.46)
    for idx, name in enumerate(names):
        vals = sorted(float(v) for v in groups[name])
        cx = left + slot * (idx + 0.5)
        color = PALETTE[idx % len(PALETTE)]
        q1 = quantile(vals, 0.25)
        med = quantile(vals, 0.5)
        q3 = quantile(vals, 0.75)
        iqr = q3 - q1
        low_candidates = [v for v in vals if v >= q1 - 1.5 * iqr]
        high_candidates = [v for v in vals if v <= q3 + 1.5 * iqr]
        whisk_lo = min(low_candidates) if low_candidates else q1
        whisk_hi = max(high_candidates) if high_candidates else q3

        canvas.line(cx, sy(whisk_lo), cx, sy(q1), color, 1.6)
        canvas.line(cx, sy(q3), cx, sy(whisk_hi), color, 1.6)
        canvas.line(cx - box_w * 0.22, sy(whisk_lo), cx + box_w * 0.22, sy(whisk_lo), color, 1.6)
        canvas.line(cx - box_w * 0.22, sy(whisk_hi), cx + box_w * 0.22, sy(whisk_hi), color, 1.6)
        canvas.rect(cx - box_w / 2, sy(q3), box_w, max(1.0, sy(q1) - sy(q3)),
                    "#ffffff", color, 1.6, 3.0)
        canvas.line(cx - box_w / 2, sy(med), cx + box_w / 2, sy(med), color, 3.0)

        for j, v in enumerate(vals):
            h = (j * 2654435761 + idx * 40503) % 1000
            offset = ((h / 1000.0) - 0.5) * box_w * 0.66
            canvas.circle(cx + offset, sy(v), 2.4, color, "none", 0.0, 0.55)

        canvas.text(cx, bottom + 24, name, 12, INK, "middle")
        canvas.text(cx, bottom + 40, f"n={len(vals)}", 10, MUTED, "middle")

    box_x = right + 24
    box_y = top
    box_w2 = width - box_x - 24
    box_h = 24 + 20 * len(stat_lines)
    canvas.rect(box_x, box_y, box_w2, box_h, "#f7f9fb", GRID, 1.0, 6.0)
    canvas.text(box_x + 12, box_y + 22, "Test summary", 12, INK, "start", "bold")
    for i, (label, value) in enumerate(stat_lines):
        y = box_y + 44 + i * 20
        canvas.text(box_x + 12, y, label, 11, MUTED)
        canvas.text(box_x + box_w2 - 12, y, value, 11, INK, "end")
    return canvas.finish()


def hl_ci_svg(
    pairs: Sequence[Dict[str, object]],
    title: str,
    x_label: str = "Hodges-Lehmann shift (95% CI)",
) -> str:
    if not pairs:
        raise ValueError("no intervals to plot")
    finite_vals: List[float] = [0.0]
    for pr in pairs:
        for key in ("lower", "upper", "estimate"):
            v = float(pr[key])
            if math.isfinite(v):
                finite_vals.append(v)
    lo, hi = min(finite_vals), max(finite_vals)
    if hi == lo:
        hi = lo + 1.0
    pad = (hi - lo) * 0.12
    xmin, xmax = lo - pad, hi + pad

    width = 780
    row_h = 46.0
    height = int(120 + row_h * len(pairs))
    left, right, top = 196.0, width - 70.0, 76.0
    bottom = top + row_h * (len(pairs) - 1) + 24.0
    canvas = _Canvas(width, height)
    canvas.text(28, 30, title, 17, INK, "start", "bold")

    def sx(v: float) -> float:
        return left + (v - xmin) / (xmax - xmin) * (right - left)

    ticks = _nice_ticks(xmin, xmax, 6)
    for t in ticks:
        x = sx(t)
        canvas.line(x, top - 12, x, bottom, GRID, 0.8)
        canvas.text(x, bottom + 26, f"{t:g}", 11, MUTED, "middle")
    canvas.line(left, bottom, right, bottom, INK, 1.2)
    canvas.text((left + right) / 2, bottom + 48, x_label, 12, MUTED, "middle")

    zero_x = sx(0.0)
    canvas.line(zero_x, top - 14, zero_x, bottom, MUTED, 1.2, "5,4")

    for idx, pr in enumerate(pairs):
        y = top + idx * row_h
        label = str(pr["label"])
        est = float(pr["estimate"])
        lo_v = float(pr["lower"])
        hi_v = float(pr["upper"])
        color = PALETTE[idx % len(PALETTE)]
        canvas.text(left - 18, y + 4, label, 12, INK, "end")

        lo_clip = max(lo_v, xmin) if math.isfinite(lo_v) else xmin
        hi_clip = min(hi_v, xmax) if math.isfinite(hi_v) else xmax
        canvas.line(sx(lo_clip), y, sx(hi_clip), y, color, 2.0)
        if not math.isfinite(lo_v):
            canvas.text(sx(xmin) - 6, y + 4, "\u2190", 14, color, "end")
        else:
            canvas.line(sx(lo_v), y - 7, sx(lo_v), y + 7, color, 2.0)
        if not math.isfinite(hi_v):
            canvas.text(sx(xmax) + 6, y + 4, "\u2192", 14, color, "start")
        else:
            canvas.line(sx(hi_v), y - 7, sx(hi_v), y + 7, color, 2.0)
        canvas.circle(sx(est), y, 4.2, color)
        canvas.text(sx(est), y - 12, f"{est:.3g}", 10, color, "middle")

    return canvas.finish()
