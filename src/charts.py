"""Dependency-light chart renderer for the fixed December scenario.

The official scorer remains the canonical checker. This renderer is used only when
its optional Matplotlib dependency is unavailable in the local runtime.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


def render_december_chart(frame: pd.DataFrame, output: Path) -> None:
    dates = pd.to_datetime(frame["date"])
    values = pd.to_numeric(frame["predicted_rate"], errors="raise").to_numpy(dtype=float)
    if len(frame) != 31 or dates.dt.strftime("%Y-%m-%d").tolist() != pd.date_range("2025-12-01", "2025-12-31").strftime("%Y-%m-%d").tolist():
        raise ValueError("Chart needs the 31 December 2025 dates in order")
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Chart rates must be finite and positive")

    width, height = 1600, 760
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    try:
        regular = ImageFont.truetype("arial.ttf", 22)
        small = ImageFont.truetype("arial.ttf", 17)
        title_font = ImageFont.truetype("arialbd.ttf", 32)
    except OSError:
        regular = small = title_font = ImageFont.load_default()

    left, right, top, bottom = 110, width - 55, 115, height - 170
    vmin, vmax = float(values.min()), float(values.max())
    span = max(vmax - vmin, 1.0)
    low, high = vmin - 0.12 * span, vmax + 0.12 * span
    ypix = lambda v: bottom - (v - low) / (high - low) * (bottom - top)
    xpix = lambda i: left + i * (right - left) / 30

    draw.text((left, 38), "Candidate: December 2025 Predicted Load Rate", fill="#183238", font=title_font)
    for tick in range(5):
        v = low + tick * (high - low) / 4
        y = ypix(v)
        draw.line((left, y, right, y), fill="#d9e2e4", width=2)
        draw.text((12, y - 13), f"${v:,.0f}", fill="#455a60", font=small)
    draw.line((left, top, left, bottom), fill="#9dafb3", width=2)
    draw.line((left, bottom, right, bottom), fill="#9dafb3", width=2)
    points = [(xpix(i), ypix(v)) for i, v in enumerate(values)]
    draw.line(points, fill="#064a56", width=5, joint="curve")
    for x, y in points:
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#064a56")
    for i in range(0, 31, 3):
        label = dates.iloc[i].strftime("%b %d")
        draw.text((xpix(i) - 28, bottom + 15), label, fill="#455a60", font=small)
    draw.text((left, height - 74), "Predicted rate ($)", fill="#263b40", font=regular)
    footer = "Fixed inputs: Lexington to Fort Wayne | 360 miles | Dry Van | 32,000 lb | only date changes"
    draw.text((left, height - 42), footer, fill="#455a60", font=small)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
