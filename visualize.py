#!/usr/bin/env python3
"""Build dependency-free HTML/SVG charts for Poka training and evaluation.

Examples::

    python visualize.py --logs logs/progress.csv \
        --eval reports/eval_2p_random.json reports/eval_2p_heuristic.json

    python visualize.py --logs logs/2p_random/progress.csv logs/4p_mixed/progress.csv \
        --eval reports/eval_*.json --output reports/training_report.html

Inputs are:

* SB3 CSV logs (``progress.csv`` written by ``train.py --log-dir``), and
* JSON summaries written by ``evaluate.py --output``.

The report is self-contained (inline CSS and SVG, no external assets or
network calls) and the individual charts are also saved as standalone SVG
files. Only the Python standard library is used, so no plotting dependency is
required.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

from metric_guide import METRIC_GUIDE

PALETTE = (
    "#E8BC26",
    "#66C4EA",
    "#72BC3C",
    "#DD4182",
    "#A78BFA",
    "#FB923C",
    "#2DD4BF",
)

OUTCOME_COLORS = (
    ("Win", "#72BC3C"),
    ("Loss", "#DD4182"),
    ("Draw", "#66C4EA"),
    ("Truncated", "#F59E0B"),
)

TEXT_COLOR = "#F5F2FF"
DIM_COLOR = "#B9B1D9"
GRID_COLOR = "rgba(255, 255, 255, 0.11)"
PANEL_COLOR = "#0F0B26"

ChartOptions = dict[str, Any]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


@dataclass
class TrainingRun:
    path: Path
    label: str
    rows: list[dict[str, float | None]]
    timesteps: list[float]

    def points(self, metric: str) -> list[tuple[float, float]]:
        result: list[tuple[float, float]] = []
        for x, row in zip(self.timesteps, self.rows):
            value = row.get(metric)
            if value is not None and math.isfinite(value) and math.isfinite(x):
                result.append((x, value))
        return result

    def latest(self, metric: str) -> float | None:
        pts = self.points(metric)
        return pts[-1][1] if pts else None

    @property
    def max_timesteps(self) -> float:
        values = [x for x in self.timesteps if math.isfinite(x)]
        return max(values) if values else 0.0


@dataclass
class EvalRun:
    path: Path
    model: str
    players: int
    opponent: str
    episodes: int
    wins: int
    losses: int
    draws: int
    truncations: int
    win_rate: float
    loss_rate: float
    draw_rate: float
    truncation_rate: float
    mean_reward: float
    mean_episode_moves: float
    ci_low: float
    ci_high: float
    model_path: str | None = None
    model_sha256: str | None = None

    @property
    def matchup(self) -> str:
        return f"{self.players}P vs {self.opponent}"


def _parse_float(raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _resolve_log_path(path: Path) -> Path:
    if path.is_dir():
        return path / "progress.csv"
    return path


def load_training_log(path: Path) -> TrainingRun:
    """Load one SB3 ``progress.csv`` file."""

    csv_path = _resolve_log_path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Training log not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows: list[dict[str, float | None]] = []
        for raw_row in reader:
            row: dict[str, float | None] = {}
            for name in fieldnames:
                if name is None:
                    continue
                row[name] = _parse_float(raw_row.get(name))
            rows.append(row)

    if not rows:
        raise ValueError(f"Training log has no data rows: {csv_path}")

    timestep_column: str | None = None
    for candidate in ("time/total_timesteps", "total_timesteps"):
        if candidate in fieldnames:
            timestep_column = candidate
            break
    if timestep_column is None:
        for name in fieldnames:
            if name.endswith("total_timesteps"):
                timestep_column = name
                break

    if timestep_column is not None:
        fallback = 0.0
        timesteps: list[float] = []
        for row in rows:
            value = row.get(timestep_column)
            if value is None:
                value = fallback + 1.0
            timesteps.append(value)
            fallback = value
    else:
        timesteps = [float(index + 1) for index in range(len(rows))]

    if csv_path.name == "progress.csv":
        label = csv_path.parent.name or "run"
    else:
        label = csv_path.stem
    return TrainingRun(path=csv_path, label=label, rows=rows, timesteps=timesteps)


def wilson_interval(wins: int, episodes: int, z: float = 1.96) -> tuple[float, float]:
    """Return the 95% Wilson score interval for a win rate."""

    if episodes <= 0:
        return 0.0, 0.0
    p = wins / episodes
    denom = 1.0 + z * z / episodes
    center = (p + z * z / (2.0 * episodes)) / denom
    margin = (
        z
        * math.sqrt(p * (1.0 - p) / episodes + z * z / (4.0 * episodes * episodes))
        / denom
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def _model_short_name(raw: Any) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if "/" in text or "\\" in text or text.endswith(".zip"):
        return Path(text).stem
    return text


def load_eval_summary(path: Path) -> EvalRun:
    """Load one JSON summary written by ``evaluate.py --output``."""

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Evaluation summary must be a JSON object: {path}")

    wins = int(data.get("wins", 0))
    losses = int(data.get("losses", 0))
    draws = int(data.get("draws", 0))
    truncations = int(data.get("truncations", 0))
    episodes = int(data.get("episodes", wins + losses + draws + truncations))
    if episodes <= 0:
        raise ValueError(f"Evaluation summary has no episodes: {path}")

    def rate(key: str, count: int) -> float:
        value = _parse_float(data.get(key))
        return value if value is not None else count / episodes

    win_rate = rate("win_rate", wins)
    ci_low, ci_high = wilson_interval(wins, episodes)
    model = _model_short_name(data.get("model")) or path.stem
    players_raw = data.get("players", 0)
    players = int(players_raw) if isinstance(players_raw, (int, float)) else 0
    opponent = str(data.get("opponent", "unknown"))

    mean_reward = _parse_float(data.get("mean_reward")) or 0.0
    mean_moves = _parse_float(data.get("mean_episode_moves"))
    if mean_moves is None:
        mean_moves = _parse_float(data.get("mean_moves")) or 0.0
    model_path_raw = data.get("model_path")
    model_path = (
        str(model_path_raw)
        if isinstance(model_path_raw, str) and model_path_raw.strip()
        else None
    )
    model_sha_raw = data.get("model_sha256")
    model_sha256 = (
        str(model_sha_raw)
        if isinstance(model_sha_raw, str) and model_sha_raw.strip()
        else None
    )

    return EvalRun(
        path=path,
        model=model,
        players=players,
        opponent=opponent,
        episodes=episodes,
        wins=wins,
        losses=losses,
        draws=draws,
        truncations=truncations,
        win_rate=win_rate,
        loss_rate=rate("loss_rate", losses),
        draw_rate=rate("draw_rate", draws),
        truncation_rate=rate("truncation_rate", truncations),
        mean_reward=mean_reward,
        mean_episode_moves=mean_moves,
        ci_low=ci_low,
        ci_high=ci_high,
        model_path=model_path,
        model_sha256=model_sha256,
    )


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _trim_number(text: str) -> str:
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _fmt_axis(value: float, *, percent: bool = False) -> str:
    if abs(value) < 1e-12:
        value = 0.0
    if percent:
        value *= 100.0
        if abs(value) >= 10 or value == 0:
            return f"{_trim_number(f'{value:.1f}')}%"
        return f"{_trim_number(f'{value:.2f}')}%"
    magnitude = abs(value)
    if magnitude == 0:
        return "0"
    if magnitude >= 1_000_000:
        return f"{_trim_number(f'{value / 1_000_000:.2f}')}M"
    if magnitude >= 1_000:
        return f"{_trim_number(f'{value / 1_000:.1f}')}k"
    if magnitude >= 10:
        return _trim_number(f"{value:.1f}")
    if magnitude >= 1:
        return _trim_number(f"{value:.2f}")
    if magnitude >= 0.001:
        return _trim_number(f"{value:.4f}")
    return f"{value:.1e}"


def _fmt_timestep(value: float) -> str:
    magnitude = abs(value)
    if magnitude >= 1_000_000:
        return f"{_trim_number(f'{value / 1_000_000:.2f}')}M"
    if magnitude >= 1_000:
        return f"{_trim_number(f'{value / 1_000:.1f}')}k"
    if abs(value - round(value)) < 1e-9:
        return f"{int(round(value)):,}"
    return _trim_number(f"{value:.2f}")


def _fmt_value(value: float) -> str:
    magnitude = abs(value)
    if magnitude >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if magnitude >= 10_000:
        return f"{value / 1_000:.1f}k"
    if magnitude >= 100:
        return f"{value:,.0f}"
    if magnitude >= 1:
        return _trim_number(f"{value:.3f}")
    if magnitude == 0:
        return "0"
    return f"{value:.4g}"


def _fmt_percent(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def _wrap_label(label: str, max_len: int = 16) -> list[str]:
    lines: list[str] = []
    for part in str(label).split("\n"):
        part = part.strip()
        if not part:
            continue
        if len(part) <= max_len:
            lines.append(part)
            continue
        current = ""
        for word in part.split(" "):
            while len(word) > max_len:
                if current:
                    lines.append(current)
                    current = ""
                lines.append(word[:max_len])
                word = word[max_len:]
            candidate = f"{current} {word}".strip()
            if current and len(candidate) > max_len:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
    return lines or [str(label)]


# ---------------------------------------------------------------------------
# SVG primitives
# ---------------------------------------------------------------------------


def _legend_layout(
    names: Sequence[str],
    colors: Sequence[str],
    *,
    width: int,
    start_y: float = 38.0,
) -> tuple[list[str], float]:
    parts: list[str] = []
    x = 18.0
    y = start_y
    row_height = 16.0
    right_limit = width - 18.0
    for name, color in zip(names, colors):
        item_width = 13.0 + len(name) * 6.5 + 16.0
        if x + item_width > right_limit and x > 18.0:
            x = 18.0
            y += row_height
        parts.append(
            f'<rect x="{x:.1f}" y="{y - 8.5:.1f}" width="10" height="10" rx="2" '
            f'fill="{_esc(color)}"/>'
        )
        parts.append(
            f'<text x="{x + 14:.1f}" y="{y:.1f}" font-size="11" '
            f'fill="{DIM_COLOR}">{_esc(name)}</text>'
        )
        x += item_width
    return parts, y


def _x_axis_labels(
    labels: Sequence[str],
    centers: Sequence[float],
    *,
    y_start: float,
    max_len: int,
) -> list[str]:
    parts: list[str] = []
    for label, center in zip(labels, centers):
        lines = _wrap_label(label, max_len=max_len)[:3]
        if not lines:
            continue
        tspans = "".join(
            f'<tspan x="{center:.1f}" dy="{0 if index == 0 else 13}">'
            f"{_esc(line)}</tspan>"
            for index, line in enumerate(lines)
        )
        parts.append(
            f'<text x="{center:.1f}" y="{y_start:.1f}" text-anchor="middle" '
            f'font-size="11" fill="{DIM_COLOR}">{tspans}</text>'
        )
    return parts


def line_chart_svg(
    series: Sequence[dict[str, Any]],
    *,
    title: str,
    y_label: str = "",
    y_min: float | None = None,
    y_max: float | None = None,
    y_zero: bool = False,
    percent: bool = False,
    width: int = 760,
    height: int = 320,
    background: bool = False,
) -> str:
    """Render one or more line series as a responsive inline SVG."""

    prepared: list[dict[str, Any]] = []
    for item in series:
        pts = [
            (float(x), float(y))
            for x, y in item.get("points", [])
            if math.isfinite(float(x)) and math.isfinite(float(y))
        ]
        if pts:
            prepared.append(
                {
                    "name": str(item.get("name", "series")),
                    "color": str(item.get("color", PALETTE[0])),
                    "points": pts,
                }
            )
    if not prepared:
        return ""

    all_points = [point for item in prepared for point in item["points"]]
    xs = [x for x, _ in all_points]
    ys = [y for _, y in all_points]
    x_min, x_max = min(xs), max(xs)
    if x_max - x_min < 1e-12:
        x_min -= 1.0
        x_max += 1.0

    auto_min = y_min is None
    auto_max = y_max is None
    if y_min is None:
        y_min = min(ys)
        if y_zero:
            y_min = min(y_min, 0.0)
    if y_max is None:
        y_max = max(ys)
        if y_zero:
            y_max = max(y_max, 0.0)
    assert y_min is not None and y_max is not None
    if y_max - y_min < 1e-12:
        pad = max(abs(y_max) * 0.1, 0.5)
        if auto_min and not (y_zero and y_min >= 0.0):
            y_min -= pad
        if auto_max:
            y_max += pad
        if y_zero and not auto_min and auto_max and y_max <= 0.0:
            y_max = 0.0
            y_min -= pad
    span = y_max - y_min
    if auto_min and not (y_zero and y_min >= 0.0):
        y_min -= 0.08 * span
    if auto_max:
        y_max += 0.08 * span
    if y_max - y_min < 1e-12:
        y_max = y_min + 1.0

    legend_parts, legend_y = _legend_layout(
        [item["name"] for item in prepared],
        [item["color"] for item in prepared],
        width=width,
    )
    top = max(56.0, legend_y + 18.0)
    left, right, bottom = 64.0, 22.0, 52.0
    plot_w = width - left - right
    plot_h = height - top - bottom

    def px(x: float) -> float:
        return left + (x - x_min) / (x_max - x_min) * plot_w

    def py(y: float) -> float:
        return top + (1.0 - (y - y_min) / (y_max - y_min)) * plot_h

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" role="img" aria-label="{_esc(title)}" '
        f'style="font-family: system-ui, -apple-system, \'Segoe UI\', sans-serif;">'
    ]
    if background:
        parts.append(
            f'<rect x="0" y="0" width="{width}" height="{height}" '
            f'fill="{PANEL_COLOR}"/>'
        )
    parts.append(
        f'<text x="18" y="22" font-size="14" font-weight="600" '
        f'fill="{TEXT_COLOR}">{_esc(title)}</text>'
    )
    parts.extend(legend_parts)
    if y_label:
        parts.append(
            f'<text x="{left:.0f}" y="{top - 6:.1f}" font-size="10.5" '
            f'fill="{DIM_COLOR}">{_esc(y_label)}</text>'
        )

    # Horizontal grid and y ticks.
    for index in range(5):
        tick = y_min + (y_max - y_min) * index / 4
        y = py(tick)
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{width - right:.1f}" '
            f'y2="{y:.1f}" stroke="{GRID_COLOR}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8:.1f}" y="{y + 3.5:.1f}" text-anchor="end" '
            f'font-size="11" fill="{DIM_COLOR}">'
            f"{_esc(_fmt_axis(tick, percent=percent))}</text>"
        )

    # Vertical grid and x ticks.
    unique_xs = sorted({x for x in xs})
    x_tick_count = min(5, len(unique_xs))
    if x_tick_count <= 1:
        x_ticks = [x_min]
    else:
        x_ticks = [
            x_min + (x_max - x_min) * index / (x_tick_count - 1)
            for index in range(x_tick_count)
        ]
    for tick in x_ticks:
        x = px(tick)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" '
            f'y2="{height - bottom:.1f}" stroke="{GRID_COLOR}" '
            f'stroke-width="1" stroke-dasharray="3 4"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{height - bottom + 18:.1f}" '
            f'text-anchor="middle" font-size="11" fill="{DIM_COLOR}">'
            f"{_esc(_fmt_timestep(tick))}</text>"
        )
    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 8:.1f}" '
        f'text-anchor="middle" font-size="10.5" fill="{DIM_COLOR}">'
        "Timesteps</text>"
    )

    # Series lines and hover points.
    for item in prepared:
        points = item["points"]
        coords = [(px(x), py(y)) for x, y in points]
        if len(coords) > 1:
            path = " ".join(
                f"{'M' if index == 0 else 'L'} {x:.1f} {y:.1f}"
                for index, (x, y) in enumerate(coords)
            )
            parts.append(
                f'<path d="{path}" fill="none" stroke="{_esc(item["color"])}" '
                f'stroke-width="2.2" stroke-linejoin="round" '
                f'stroke-linecap="round"/>'
            )
        show_points = len(coords) <= 80
        for (x, y), point in zip(coords, points):
            if len(coords) == 1 or show_points:
                parts.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" '
                    f'r="{3.4 if len(coords) == 1 else 2.2}" '
                    f'fill="{_esc(item["color"])}">'
                    f"<title>{_esc(item['name'])} · step {_esc(_fmt_timestep(point[0]))}"
                    f" · {_esc(_fmt_value(point[1]))}</title></circle>"
                )

    parts.append("</svg>")
    return "".join(parts)


def bar_chart_svg(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    title: str,
    y_label: str = "",
    colors: Sequence[str] | str = PALETTE[1],
    y_zero: bool = True,
    y_min: float | None = None,
    y_max: float | None = None,
    percent: bool = False,
    value_fmt: Callable[[float], str] | None = None,
    width: int = 760,
    height: int = 330,
    background: bool = False,
) -> str:
    """Render a vertical bar chart as a responsive inline SVG."""

    clean: list[tuple[str, float]] = []
    for label, value in zip(labels, values):
        if value is not None and math.isfinite(value):
            clean.append((str(label), float(value)))
    if not clean:
        return ""

    clean_labels = [item[0] for item in clean]
    clean_values = [item[1] for item in clean]
    if isinstance(colors, str):
        resolved_colors = [colors for _ in clean]
    else:
        resolved_colors = [
            colors[index % len(colors)] for index in range(len(clean))
        ]

    if y_min is None:
        y_min = min(clean_values)
        if y_zero:
            y_min = min(y_min, 0.0)
    if y_max is None:
        y_max = max(clean_values)
        if y_zero:
            y_max = max(y_max, 0.0)
    if y_max - y_min < 1e-12:
        pad = max(abs(y_max) * 0.1, 0.5)
        if y_zero and y_min >= 0.0:
            y_min = 0.0
            y_max = max(y_max, pad)
        elif y_zero and y_max <= 0.0:
            y_max = 0.0
            y_min = min(y_min, -pad)
        else:
            y_min -= pad
            y_max += pad
    if y_max > y_min:
        span = y_max - y_min
        if y_max > 0:
            y_max += 0.12 * span
        if y_min < 0:
            y_min -= 0.08 * span

    top, left, right, bottom = 44.0, 64.0, 22.0, 68.0
    plot_w = width - left - right
    plot_h = height - top - bottom

    def py(value: float) -> float:
        return top + (1.0 - (value - y_min) / (y_max - y_min)) * plot_h

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" role="img" aria-label="{_esc(title)}" '
        f'style="font-family: system-ui, -apple-system, \'Segoe UI\', sans-serif;">'
    ]
    if background:
        parts.append(
            f'<rect x="0" y="0" width="{width}" height="{height}" '
            f'fill="{PANEL_COLOR}"/>'
        )
    parts.append(
        f'<text x="18" y="22" font-size="14" font-weight="600" '
        f'fill="{TEXT_COLOR}">{_esc(title)}</text>'
    )
    if y_label:
        parts.append(
            f'<text x="{left:.0f}" y="{top - 8:.1f}" font-size="10.5" '
            f'fill="{DIM_COLOR}">{_esc(y_label)}</text>'
        )

    for index in range(5):
        tick = y_min + (y_max - y_min) * index / 4
        y = py(tick)
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{width - right:.1f}" '
            f'y2="{y:.1f}" stroke="{GRID_COLOR}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8:.1f}" y="{y + 3.5:.1f}" text-anchor="end" '
            f'font-size="11" fill="{DIM_COLOR}">'
            f"{_esc(_fmt_axis(tick, percent=percent))}</text>"
        )

    baseline = py(0.0) if y_min <= 0.0 <= y_max else py(y_min)
    slot = plot_w / max(len(clean), 1)
    bar_width = min(58.0, slot * 0.62)
    centers: list[float] = []
    for index, (label, value) in enumerate(clean):
        center = left + slot * (index + 0.5)
        centers.append(center)
        y_value = py(value)
        y_top = min(baseline, y_value)
        bar_height = max(abs(baseline - y_value), 1.0)
        color = resolved_colors[index]
        parts.append(
            f'<rect x="{center - bar_width / 2:.1f}" y="{y_top:.1f}" '
            f'width="{bar_width:.1f}" height="{bar_height:.1f}" rx="4" '
            f'fill="{_esc(color)}" fill-opacity="0.88">'
            f"<title>{_esc(label)}: {_esc((value_fmt or _fmt_value)(value))}"
            "</title></rect>"
        )
        text_value = (
            value_fmt(value) if value_fmt is not None else _fmt_value(value)
        )
        text_y = (
            y_top - 7.0 if value >= 0 else y_top + bar_height + 14.0
        )
        parts.append(
            f'<text x="{center:.1f}" y="{text_y:.1f}" text-anchor="middle" '
            f'font-size="11" font-weight="600" fill="{TEXT_COLOR}">'
            f"{_esc(text_value)}</text>"
        )

    max_label_len = 16 if slot >= 95 else 11
    parts.extend(
        _x_axis_labels(
            clean_labels,
            centers,
            y_start=height - bottom + 20.0,
            max_len=max_label_len,
        )
    )
    parts.append("</svg>")
    return "".join(parts)


def stacked_rate_chart_svg(
    labels: Sequence[str],
    stacks: Sequence[tuple[str, Sequence[float], str]],
    *,
    title: str,
    width: int = 760,
    height: int = 340,
    background: bool = False,
) -> str:
    """Render 0..1 outcome rates as stacked bars with a legend."""

    if not labels or not stacks:
        return ""
    legend_parts, legend_y = _legend_layout(
        [name for name, _, _ in stacks],
        [color for _, _, color in stacks],
        width=width,
    )
    top = max(56.0, legend_y + 18.0)
    left, right, bottom = 58.0, 22.0, 68.0
    plot_w = width - left - right
    plot_h = height - top - bottom

    def py(rate: float) -> float:
        return top + (1.0 - max(0.0, min(1.0, rate))) * plot_h

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" role="img" aria-label="{_esc(title)}" '
        f'style="font-family: system-ui, -apple-system, \'Segoe UI\', sans-serif;">'
    ]
    if background:
        parts.append(
            f'<rect x="0" y="0" width="{width}" height="{height}" '
            f'fill="{PANEL_COLOR}"/>'
        )
    parts.append(
        f'<text x="18" y="22" font-size="14" font-weight="600" '
        f'fill="{TEXT_COLOR}">{_esc(title)}</text>'
    )
    parts.extend(legend_parts)

    for index in range(5):
        rate = index / 4
        y = py(rate)
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{width - right:.1f}" '
            f'y2="{y:.1f}" stroke="{GRID_COLOR}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8:.1f}" y="{y + 3.5:.1f}" text-anchor="end" '
            f'font-size="11" fill="{DIM_COLOR}">{int(rate * 100)}%</text>'
        )

    slot = plot_w / max(len(labels), 1)
    bar_width = min(64.0, slot * 0.58)
    centers: list[float] = []
    for index, label in enumerate(labels):
        center = left + slot * (index + 0.5)
        centers.append(center)
        cumulative = 0.0
        for name, values, color in stacks:
            rate = float(values[index]) if index < len(values) else 0.0
            if not math.isfinite(rate):
                rate = 0.0
            rate = max(0.0, min(1.0, rate))
            if rate <= 0:
                continue
            y_bottom = py(cumulative)
            cumulative += rate
            y_top = py(cumulative)
            seg_height = max(y_bottom - y_top, 0.0)
            parts.append(
                f'<rect x="{center - bar_width / 2:.1f}" y="{y_top:.1f}" '
                f'width="{bar_width:.1f}" height="{seg_height:.1f}" '
                f'fill="{_esc(color)}" fill-opacity="0.9">'
                f"<title>{_esc(label)} · {_esc(name)}: "
                f"{_esc(_fmt_percent(rate))}</title></rect>"
            )
            if seg_height >= 15.0:
                parts.append(
                    f'<text x="{center:.1f}" y="{y_top + seg_height / 2 + 4:.1f}" '
                    f'text-anchor="middle" font-size="10.5" font-weight="600" '
                    f'fill="#0A0722">{_esc(_fmt_percent(rate, 0))}</text>'
                )

    max_label_len = 16 if slot >= 95 else 11
    parts.extend(
        _x_axis_labels(
            labels,
            centers,
            y_start=height - bottom + 20.0,
            max_len=max_label_len,
        )
    )
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Report building
# ---------------------------------------------------------------------------


@dataclass
class Chart:
    key: str
    title: str
    svg_inline: str
    svg_standalone: str


TRAINING_CHARTS: tuple[tuple[str, str, str, list[tuple[str, str]], ChartOptions], ...] = (
    (
        "win_rates",
        "Outcome rates (rolling window)",
        "Rate",
        [
            ("poka/win_rate", "Win"),
            ("poka/loss_rate", "Loss"),
            ("poka/draw_rate", "Draw"),
            ("poka/truncation_rate", "Truncated"),
        ],
        {"y_min": 0.0, "y_max": 1.0, "percent": True},
    ),
    (
        "ep_rew_mean",
        "Episode reward (mean)",
        "Reward",
        [("rollout/ep_rew_mean", "Mean reward")],
        {"y_zero": True},
    ),
    (
        "ep_len_mean",
        "Episode length (mean agent steps)",
        "Steps",
        [("rollout/ep_len_mean", "Mean length")],
        {"y_zero": True},
    ),
    (
        "policy_gradient_loss",
        "Policy gradient loss",
        "Loss",
        [("train/policy_gradient_loss", "Policy gradient loss")],
        {},
    ),
    (
        "value_loss",
        "Value loss",
        "Loss",
        [("train/value_loss", "Value loss")],
        {"y_zero": True},
    ),
    (
        "entropy",
        "Entropy loss (negative entropy)",
        "Entropy loss",
        [("train/entropy_loss", "Entropy loss")],
        {},
    ),
    (
        "approx_kl",
        "Approximate KL divergence",
        "Approx KL",
        [("train/approx_kl", "Approx KL")],
        {"y_zero": True},
    ),
    (
        "clip_fraction",
        "PPO clip fraction",
        "Clip fraction",
        [("train/clip_fraction", "Clip fraction")],
        {"y_min": 0.0},
    ),
    (
        "explained_variance",
        "Explained variance",
        "Explained variance",
        [("train/explained_variance", "Explained variance")],
        {"y_zero": True},
    ),
    (
        "learning_rate",
        "Learning rate",
        "Learning rate",
        [("train/learning_rate", "Learning rate")],
        {"y_zero": True},
    ),
    (
        "avg_episode_length",
        "Average Poka episode length (all moves)",
        "Moves",
        [("poka/avg_episode_length", "Avg episode length")],
        {"y_zero": True},
    ),
    (
        "total_episodes",
        "Total completed episodes",
        "Episodes",
        [("poka/total_episodes", "Total episodes")],
        {"y_zero": True},
    ),
    (
        "eval_win_rates",
        "Held-out evaluation outcome rates (fixed seeds)",
        "Rate",
        [
            ("eval/win_rate", "Win"),
            ("eval/loss_rate", "Loss"),
            ("eval/draw_rate", "Draw"),
            ("eval/truncation_rate", "Truncated"),
        ],
        {"y_min": 0.0, "y_max": 1.0, "percent": True},
    ),
    (
        "eval_mean_reward",
        "Held-out evaluation mean reward",
        "Reward",
        [("eval/mean_reward", "Mean reward")],
        {"y_zero": True},
    ),
)


def _build_training_charts(runs: Sequence[TrainingRun]) -> list[Chart]:
    charts: list[Chart] = []
    multi = len(runs) > 1
    for key, title, y_label, metrics, options in TRAINING_CHARTS:
        series: list[dict[str, Any]] = []
        color_index = 0
        for run in runs:
            for metric, label in metrics:
                points = run.points(metric)
                if not points:
                    continue
                name = f"{run.label} · {label}" if multi else label
                series.append(
                    {
                        "name": name,
                        "points": points,
                        "color": PALETTE[color_index % len(PALETTE)],
                    }
                )
                color_index += 1
        if not series:
            continue
        settings = dict(options)
        inline = line_chart_svg(
            series, title=title, y_label=y_label, background=False, **settings
        )
        standalone = line_chart_svg(
            series, title=title, y_label=y_label, background=True, **settings
        )
        if inline:
            charts.append(
                Chart(
                    key=f"train_{key}",
                    title=title,
                    svg_inline=inline,
                    svg_standalone=standalone,
                )
            )
    return charts


def _eval_labels(evals: Sequence[EvalRun]) -> list[str]:
    models = {item.model for item in evals}
    labels: list[str] = []
    seen: dict[str, int] = {}
    for item in evals:
        base = item.matchup
        if len(models) > 1:
            base = f"{item.model}\n{base}"
        count = seen.get(base, 0)
        seen[base] = count + 1
        if count:
            base = f"{base}\n{item.path.stem}"
        labels.append(base)
    return labels


def _build_eval_charts(evals: Sequence[EvalRun]) -> list[Chart]:
    if not evals:
        return []
    labels = _eval_labels(evals)
    charts: list[Chart] = []

    stacks = [
        ("Win", [item.win_rate for item in evals], OUTCOME_COLORS[0][1]),
        ("Loss", [item.loss_rate for item in evals], OUTCOME_COLORS[1][1]),
        ("Draw", [item.draw_rate for item in evals], OUTCOME_COLORS[2][1]),
        (
            "Truncated",
            [item.truncation_rate for item in evals],
            OUTCOME_COLORS[3][1],
        ),
    ]
    title = "Evaluation outcomes by matchup"
    charts.append(
        Chart(
            key="eval_outcomes",
            title=title,
            svg_inline=stacked_rate_chart_svg(
                labels, stacks, title=title, background=False
            ),
            svg_standalone=stacked_rate_chart_svg(
                labels, stacks, title=title, background=True
            ),
        )
    )

    reward_title = "Mean evaluation reward by matchup"
    reward_values = [item.mean_reward for item in evals]
    charts.append(
        Chart(
            key="eval_mean_reward",
            title=reward_title,
            svg_inline=bar_chart_svg(
                labels,
                reward_values,
                title=reward_title,
                y_label="Mean reward",
                colors=PALETTE[1],
                y_zero=True,
                value_fmt=lambda value: f"{value:+.3f}",
                background=False,
            ),
            svg_standalone=bar_chart_svg(
                labels,
                reward_values,
                title=reward_title,
                y_label="Mean reward",
                colors=PALETTE[1],
                y_zero=True,
                value_fmt=lambda value: f"{value:+.3f}",
                background=True,
            ),
        )
    )

    moves_title = "Mean episode moves by matchup"
    moves_values = [item.mean_episode_moves for item in evals]
    charts.append(
        Chart(
            key="eval_mean_moves",
            title=moves_title,
            svg_inline=bar_chart_svg(
                labels,
                moves_values,
                title=moves_title,
                y_label="Moves",
                colors=PALETTE[2],
                y_zero=True,
                value_fmt=lambda value: f"{value:,.1f}",
                background=False,
            ),
            svg_standalone=bar_chart_svg(
                labels,
                moves_values,
                title=moves_title,
                y_label="Moves",
                colors=PALETTE[2],
                y_zero=True,
                value_fmt=lambda value: f"{value:,.1f}",
                background=True,
            ),
        )
    )
    return charts


def _overview_cards(
    runs: Sequence[TrainingRun], evals: Sequence[EvalRun]
) -> list[tuple[str, str, str]]:
    cards: list[tuple[str, str, str]] = []
    if runs:
        max_steps = max(run.max_timesteps for run in runs)
        cards.append(
            (
                "Training runs",
                str(len(runs)),
                f"up to {_fmt_timestep(max_steps)} timesteps",
            )
        )
        latest_win = [
            run.latest("poka/win_rate")
            for run in runs
            if run.latest("poka/win_rate") is not None
        ]
        if latest_win:
            cards.append(
                (
                    "Latest training win rate",
                    _fmt_percent(latest_win[-1]),
                    "rolling window at end of log",
                )
            )
        latest_reward = [
            run.latest("rollout/ep_rew_mean")
            for run in runs
            if run.latest("rollout/ep_rew_mean") is not None
        ]
        if latest_reward:
            cards.append(
                (
                    "Latest mean reward",
                    f"{latest_reward[-1]:+.3f}",
                    "rollout episodes",
                )
            )
    if evals:
        total_episodes = sum(item.episodes for item in evals)
        best = max(evals, key=lambda item: item.win_rate)
        cards.append(
            (
                "Evaluation episodes",
                f"{total_episodes:,}",
                f"across {len(evals)} matchup(s)",
            )
        )
        cards.append(
            (
                "Best evaluation win rate",
                _fmt_percent(best.win_rate),
                f"{best.model} · {best.matchup}",
            )
        )
    return cards


def _training_summary_table(runs: Sequence[TrainingRun]) -> str:
    if not runs:
        return ""
    header = (
        "<tr><th>Run</th><th>Timesteps</th><th>Episodes</th>"
        "<th>Win rate</th><th>Loss rate</th><th>Mean reward</th>"
        "<th>Entropy loss</th><th>Value loss</th><th>Approx KL</th></tr>"
    )
    rows: list[str] = []
    for run in runs:
        win = run.latest("poka/win_rate")
        loss = run.latest("poka/loss_rate")
        episodes = run.latest("poka/total_episodes")
        reward = run.latest("rollout/ep_rew_mean")
        entropy = run.latest("train/entropy_loss")
        value_loss = run.latest("train/value_loss")
        approx_kl = run.latest("train/approx_kl")

        def pct(value: float | None) -> str:
            return "—" if value is None else _fmt_percent(value)

        def num(value: float | None, digits: int = 3) -> str:
            return "—" if value is None else f"{value:.{digits}f}"

        rows.append(
            "<tr>"
            f"<td>{_esc(run.label)}</td>"
            f"<td>{_esc(_fmt_timestep(run.max_timesteps))}</td>"
            f"<td>{'—' if episodes is None else f'{int(episodes):,}'}</td>"
            f"<td>{pct(win)}</td>"
            f"<td>{pct(loss)}</td>"
            f"<td>{'—' if reward is None else f'{reward:+.3f}'}</td>"
            f"<td>{num(entropy)}</td>"
            f"<td>{num(value_loss, 4)}</td>"
            f"<td>{num(approx_kl, 4)}</td>"
            "</tr>"
        )
    return f'<table class="data">{header}{"".join(rows)}</table>'


def _eval_table(evals: Sequence[EvalRun]) -> str:
    if not evals:
        return ""
    header = (
        "<tr><th>Model</th><th>Matchup</th><th>Episodes</th>"
        "<th>Win rate (95% CI)</th><th>Loss</th><th>Draw</th>"
        "<th>Truncated</th><th>Mean reward</th><th>Mean moves</th>"
        "<th>Model identity</th></tr>"
    )
    rows: list[str] = []
    for item in evals:
        identity_parts: list[str] = []
        if item.model_path:
            identity_parts.append(item.model_path)
        if item.model_sha256:
            identity_parts.append(f"sha256:{item.model_sha256[:12]}")
        identity = " · ".join(identity_parts) if identity_parts else "—"
        rows.append(
            "<tr>"
            f"<td>{_esc(item.model)}</td>"
            f"<td>{_esc(item.matchup)}</td>"
            f"<td>{item.episodes:,}</td>"
            f"<td><strong>{_fmt_percent(item.win_rate)}</strong> "
            f"<span class=\"dim\">({_fmt_percent(item.ci_low)}–"
            f"{_fmt_percent(item.ci_high)})</span></td>"
            f"<td>{_fmt_percent(item.loss_rate)}</td>"
            f"<td>{_fmt_percent(item.draw_rate)}</td>"
            f"<td>{_fmt_percent(item.truncation_rate)}</td>"
            f"<td>{item.mean_reward:+.3f}</td>"
            f"<td>{item.mean_episode_moves:,.1f}</td>"
            f"<td class=\"dim\">{_esc(identity)}</td>"
            "</tr>"
        )
    return f'<table class="data">{header}{"".join(rows)}</table>'


def _file_sha256(path: str) -> str | None:
    candidate = Path(path)
    if not candidate.is_file():
        return None
    try:
        digest = hashlib.sha256()
        with candidate.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _eval_identity_warnings(evals: Sequence[EvalRun]) -> list[str]:
    warnings: list[str] = []
    names_by_hash: dict[str, set[str]] = {}
    hashes_by_name: dict[str, set[str]] = {}
    for item in evals:
        if item.model_sha256:
            names_by_hash.setdefault(item.model_sha256, set()).add(item.model)
            hashes_by_name.setdefault(item.model, set()).add(item.model_sha256)
        if item.model_path and item.model_sha256:
            current = _file_sha256(item.model_path)
            if current is not None and current != item.model_sha256:
                warnings.append(
                    f"Stale evaluation: {item.path.name} references "
                    f"{item.model} with hash {item.model_sha256[:12]}…, but the "
                    f"current file at {item.model_path} has hash {current[:12]}…."
                )
    for digest, names in names_by_hash.items():
        if len(names) > 1:
            warnings.append(
                "Different model names share identical weights "
                f"(sha256 {digest[:12]}…): {', '.join(sorted(names))}."
            )
    for name, digests in hashes_by_name.items():
        if len(digests) > 1:
            warnings.append(
                f"Model name '{name}' was evaluated with {len(digests)} "
                "different weight hashes; one of the evaluations is stale."
            )
    return sorted(set(warnings))


def _warnings_section(warnings: Sequence[str]) -> str:
    if not warnings:
        return ""
    items = "".join(f"<li>{_esc(warning)}</li>" for warning in warnings)
    return (
        '<section class="panel warnings"><h3>Artifact warnings</h3>'
        f"<ul>{items}</ul></section>"
    )


def _analysis_section(analysis: dict[str, Any]) -> str:
    verdict = str(analysis.get("verdict", "")).strip()
    findings = analysis.get("findings", [])
    parts: list[str] = ['<h2>Analysis and recommendations</h2>']
    if verdict:
        parts.append(f'<p class="lead">{_esc(verdict)}</p>')
    if isinstance(findings, list) and findings:
        rows: list[str] = []
        for finding in findings:
            if not isinstance(finding, dict):
                continue
            severity = str(finding.get("severity", "info"))
            rows.append(
                "<tr>"
                f"<td><span class=\"badge {_esc(severity)}\">{_esc(severity.upper())}</span></td>"
                f"<td><strong>{_esc(finding.get('title', ''))}</strong>"
                f"<div class=\"dim\">{_esc(finding.get('evidence', ''))}</div></td>"
                f"<td>{_esc(finding.get('likely_cause', ''))}</td>"
                f"<td>{_esc(finding.get('recommendation', ''))}</td>"
                f"<td>{_esc(finding.get('affects', ''))}</td>"
                "</tr>"
            )
        if rows:
            parts.append(
                '<table class="data guide"><tr><th>Severity</th>'
                "<th>Finding / evidence</th><th>Likely cause</th>"
                "<th>Recommended change</th><th>What it affects</th></tr>"
                + "".join(rows)
                + "</table>"
            )
    probes = analysis.get("probes", [])
    if isinstance(probes, list) and probes:
        probe_rows: list[str] = []
        for probe in probes:
            if not isinstance(probe, dict):
                continue
            metrics = probe.get("metrics", {})
            probe_rows.append(
                "<tr>"
                f"<td>{_esc(probe.get('model', ''))}</td>"
                f"<td>{_esc(probe.get('players', ''))}P vs {_esc(probe.get('opponent', ''))}</td>"
                f"<td>{_esc(probe.get('episodes', ''))}</td>"
                f"<td>{_fmt_percent(float(probe.get('win_rate', 0.0)))}</td>"
                f"<td>{_fmt_percent(float(metrics.get('voluntary_pick_rate', 0.0)))}</td>"
                f"<td>{_fmt_percent(float(metrics.get('ace_nullify_rate', 0.0)))}</td>"
                f"<td>{_fmt_percent(float(metrics.get('penalty_pick_rate', 0.0)))}</td>"
                "</tr>"
            )
        if probe_rows:
            parts.append(
                "<h3>Behaviour probe summary</h3>"
                '<table class="data"><tr><th>Model</th><th>Matchup</th>'
                "<th>Episodes</th><th>Win</th><th>Voluntary pick</th>"
                "<th>Ace nullify rate</th><th>Penalty pick rate</th></tr>"
                + "".join(probe_rows)
                + "</table>"
            )
    if len(parts) == 1:
        return ""
    return "".join(parts)


def _metric_guide_table() -> str:
    rows = "".join(
        "<tr>"
        f"<td><code>{_esc(item['metric'])}</code></td>"
        f"<td>{_esc(item['meaning'])}</td>"
        f"<td>{_esc(item['healthy'])}</td>"
        f"<td>{_esc(item['warning'])}</td>"
        f"<td>{_esc(item['change'])}</td>"
        f"<td>{_esc(item['affects'])}</td>"
        "</tr>"
        for item in METRIC_GUIDE
    )
    return (
        '<table class="data guide"><tr><th>Metric</th><th>What it means</th>'
        "<th>Healthy / expected</th><th>Warning signs</th>"
        "<th>What to change to improve</th><th>What it affects</th></tr>"
        + rows
        + "</table>"
    )


def _chart_section(charts: Sequence[Chart]) -> str:
    cards = "".join(
        f'<section class="panel chart"><h3>{_esc(chart.title)}</h3>'
        f"{chart.svg_inline}</section>"
        for chart in charts
    )
    return f'<div class="chart-grid">{cards}</div>'


def build_html_report(
    runs: Sequence[TrainingRun],
    evals: Sequence[EvalRun],
    charts: Sequence[Chart],
    *,
    title: str = "Poka RL Training Report",
    analysis: dict[str, Any] | None = None,
) -> str:
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    cards = "".join(
        f'<div class="stat"><div class="stat-label">{_esc(label)}</div>'
        f'<div class="stat-value">{_esc(value)}</div>'
        f'<div class="stat-sub">{_esc(sub)}</div></div>'
        for label, value, sub in _overview_cards(runs, evals)
    )

    eval_charts = [chart for chart in charts if chart.key.startswith("eval_")]
    train_charts = [chart for chart in charts if chart.key.startswith("train_")]


    sections: list[str] = []
    if cards:
        sections.append(f'<div class="stats">{cards}</div>')

    identity_warnings = _eval_identity_warnings(evals)
    if identity_warnings:
        sections.append(_warnings_section(identity_warnings))

    if analysis is not None:
        analysis_html = _analysis_section(analysis)
        if analysis_html:
            sections.append(analysis_html)

    if evals:
        sections.append(
            "<h2>Evaluation</h2>"
            '<p class="lead">Outcome rates, mean reward and episode length '
            "for each evaluated matchup. The 95% interval is the Wilson score "
            "interval; with small episode counts it is wide.</p>"
            + _eval_table(evals)
            + _chart_section(eval_charts)
        )

    if runs:
        sections.append(
            "<h2>Training</h2>"
            '<p class="lead">Curves come from SB3 <code>progress.csv</code> '
            "logs. When several runs are supplied, each metric overlays them "
            "so you can compare experiments.</p>"
            + _training_summary_table(runs)
            + _chart_section(train_charts)
            + """
<section class="panel notes">
<h3>How to read the key metrics</h3>
<ul>
<li><strong>Win / loss rates</strong> are rolling outcomes over the last
100 episodes. They are noisy early; look at the trend and confirm with
<code>evaluate.py</code> on a fixed seed set.</li>
<li><strong>Episode reward</strong> is in [-1, 1] (+1 win, -1 loss,
0 draw or truncation). <strong>Truncated</strong> episodes hit the move limit
and are common before the agent learns to finish.</li>
<li><strong>Entropy loss</strong> is negative entropy. As the policy sharpens
it moves closer to zero; if it collapses very fast, raise
<code>--ent-coef</code>.</li>
<li><strong>Approx KL</strong> should usually stay below ~0.05. A spike above
~0.1 with a collapsing reward often means lowering the learning rate or
<code>--n-epochs</code>.</li>
<li><strong>Explained variance</strong> trends toward 1 as the value network
learns to predict returns. Negative values early are normal.</li>
<li><strong>Clip fraction</strong> indicates how often PPO clips updates.
Values around 0.05-0.2 are typical; persistent values near 0 or &gt; 0.4
warrant a look at the learning rate.</li>
</ul>
</section>"""
        )

    if evals or runs or analysis is not None:
        sections.append(
            "<h2>Metric guide</h2>"
            '<p class="lead">What each metric means, what to change to improve '
            "it, and what else that change affects.</p>"
            + _metric_guide_table()
        )

    if not evals and not runs:
        sections.append(
            '<p class="lead">No training logs or evaluation summaries were '
            "provided. Train a model, evaluate it with <code>evaluate.py "
            "--output</code>, then re-run <code>visualize.py</code>.</p>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)}</title>
<style>
:root {{
  color-scheme: dark;
  --bg: #0a0722;
  --panel: #151037;
  --panel-2: #1c1545;
  --border: #2d2460;
  --text: {TEXT_COLOR};
  --dim: {DIM_COLOR};
  --gold: #e8bc26;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  padding: 28px 20px 56px;
  background: radial-gradient(circle at top, #230a44 0, var(--bg) 60%);
  color: var(--text);
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  line-height: 1.5;
}}
main {{ max-width: 1120px; margin: 0 auto; }}
header {{ margin-bottom: 22px; }}
h1 {{ margin: 0 0 4px; font-size: 28px; letter-spacing: 0.01em; }}
h2 {{ margin: 34px 0 8px; font-size: 21px; color: var(--gold); }}
h3 {{ margin: 0 0 10px; font-size: 15px; font-weight: 600; }}
.meta {{ color: var(--dim); font-size: 13px; }}
.lead {{ color: var(--dim); margin: 0 0 16px; max-width: 860px; font-size: 14px; }}
code {{
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 1px 5px;
  font-size: 0.92em;
}}
.stats {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 12px;
  margin: 18px 0 8px;
}}
.stat {{
  background: linear-gradient(180deg, var(--panel-2), var(--panel));
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 14px 16px;
}}
.stat-label {{ color: var(--dim); font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; }}
.stat-value {{ font-size: 26px; font-weight: 700; margin-top: 4px; color: var(--gold); }}
.stat-sub {{ color: var(--dim); font-size: 12px; margin-top: 2px; }}
.panel {{
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 16px;
}}
.chart-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(430px, 1fr));
  gap: 14px;
  margin-top: 14px;
}}
.chart svg {{ display: block; width: 100%; height: auto; }}
.notes {{ margin-top: 16px; }}
.notes ul {{ margin: 0; padding-left: 20px; color: var(--dim); font-size: 14px; }}
.notes li {{ margin-bottom: 6px; }}
.notes strong {{ color: var(--text); }}
.warnings {{ margin: 14px 0; border-color: #a16207; }}
.warnings h3 {{ color: #fbbf24; }}
.warnings ul {{ margin: 0; padding-left: 20px; color: var(--text); font-size: 13.5px; }}
.warnings li {{ margin-bottom: 6px; }}
.badge {{
  display: inline-block;
  border-radius: 999px;
  padding: 2px 8px;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.04em;
}}
.badge.bad {{ background: rgba(221, 65, 130, 0.22); color: #ff8fbe; }}
.badge.warn {{ background: rgba(245, 158, 11, 0.22); color: #fbbf24; }}
.badge.info {{ background: rgba(102, 196, 234, 0.2); color: #7dd3fc; }}
.badge.good {{ background: rgba(114, 188, 60, 0.22); color: #a3e635; }}
table.data {{
  width: 100%;
  border-collapse: collapse;
  margin: 12px 0 4px;
  font-size: 13.5px;
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 12px;
  overflow: hidden;
  font-variant-numeric: tabular-nums;
}}
table.data th, table.data td {{
  padding: 9px 12px;
  text-align: left;
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
}}
table.data.guide th, table.data.guide td {{
  white-space: normal;
  vertical-align: top;
  min-width: 110px;
}}
table.data.guide td:first-child {{ min-width: 150px; }}
table.data th {{ color: var(--dim); font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }}
table.data tr:last-child td {{ border-bottom: none; }}
.dim {{ color: var(--dim); font-weight: 400; }}
@media (max-width: 560px) {{
  .chart-grid {{ grid-template-columns: 1fr; }}
  body {{ padding: 18px 10px 40px; }}
  table.data {{ display: block; overflow-x: auto; }}
}}
</style>
</head>
<body>
<main>
<header>
<h1>{_esc(title)}</h1>
<div class="meta">Generated {_esc(generated)} · inputs: {len(runs)} training log(s), {len(evals)} evaluation summary(ies)</div>
</header>
{"".join(sections)}
</main>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate HTML/SVG charts for Poka training and evaluation"
    )
    parser.add_argument(
        "--logs",
        nargs="+",
        default=None,
        help=(
            "SB3 progress.csv files or directories containing progress.csv "
            "(default: logs/progress.csv if present)"
        ),
    )
    parser.add_argument(
        "--eval",
        dest="evals",
        nargs="+",
        default=None,
        help=(
            "evaluation summary JSON files from evaluate.py --output "
            "(default: reports/eval*.json if present)"
        ),
    )
    parser.add_argument(
        "--output",
        default="reports/training_report.html",
        help="path for the self-contained HTML report",
    )
    parser.add_argument(
        "--charts-dir",
        default="reports/charts",
        help="directory for standalone SVG charts",
    )
    parser.add_argument(
        "--title",
        default="Poka RL Training Report",
        help="report title",
    )
    parser.add_argument(
        "--analysis-json",
        default=None,
        help="optional analyze.py JSON output to embed findings/probes",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    reports_dir = Path("reports")
    default_logs = [Path("logs") / "progress.csv"]
    default_evals = sorted(reports_dir.glob("eval*.json"))

    if args.logs is None:
        log_inputs = (
            default_logs
            if args.evals is None and default_logs[0].exists()
            else []
        )
    else:
        log_inputs = [Path(raw) for raw in args.logs]

    if args.evals is None:
        eval_inputs = default_evals if args.logs is None else []
    else:
        eval_inputs = [Path(raw) for raw in args.evals]

    runs: list[TrainingRun] = []
    for path in log_inputs:
        try:
            runs.append(load_training_log(path))
        except (OSError, ValueError) as exc:
            print(f"Could not read training log: {exc}")
            return 1

    evals: list[EvalRun] = []
    for path in eval_inputs:
        try:
            evals.append(load_eval_summary(path))
        except (OSError, ValueError) as exc:
            print(f"Could not read evaluation summary: {exc}")
            return 1

    analysis: dict[str, Any] | None = None
    if args.analysis_json:
        try:
            loaded = json.loads(Path(args.analysis_json).read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                analysis = loaded
            else:
                print(f"Analysis JSON is not an object: {args.analysis_json}")
                return 1
        except (OSError, ValueError) as exc:
            print(f"Could not read analysis JSON: {exc}")
            return 1

    if not runs and not evals and analysis is None:
        print(
            "No training logs or evaluation summaries found. Provide --logs "
            "and/or --eval paths."
        )
        return 1

    training_charts = _build_training_charts(runs)
    eval_charts = _build_eval_charts(evals)
    charts = eval_charts + training_charts

    charts_dir = Path(args.charts_dir)
    charts_dir.mkdir(parents=True, exist_ok=True)
    for chart in charts:
        (charts_dir / f"{chart.key}.svg").write_text(
            chart.svg_standalone, encoding="utf-8"
        )

    report_html = build_html_report(
        runs, evals, charts, title=args.title, analysis=analysis
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report_html, encoding="utf-8")

    print(
        f"Loaded {len(runs)} training log(s) and {len(evals)} evaluation "
        f"summary(ies); wrote {len(charts)} chart(s)."
    )
    if evals:
        print("Evaluation summaries:")
        for item in evals:
            print(
                f"  {item.model} | {item.matchup} | {item.episodes} episodes | "
                f"win {_fmt_percent(item.win_rate)} "
                f"(95% CI {_fmt_percent(item.ci_low)}-{_fmt_percent(item.ci_high)}) | "
                f"mean reward {item.mean_reward:+.3f} | "
                f"mean moves {item.mean_episode_moves:.1f}"
            )
    if runs:
        print("Training runs:")
        for run in runs:
            win = run.latest("poka/win_rate")
            reward = run.latest("rollout/ep_rew_mean")
            print(
                f"  {run.label} | {_fmt_timestep(run.max_timesteps)} steps | "
                f"latest win rate {_fmt_percent(win) if win is not None else '—'} | "
                f"mean reward {f'{reward:+.3f}' if reward is not None else '—'}"
            )
    print(f"Report: {output}")
    print(f"Charts: {charts_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
