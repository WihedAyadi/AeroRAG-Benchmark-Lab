"""Read printed values from simple grouped vertical bar charts, never estimate values."""

import re
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage


@dataclass(frozen=True)
class Mark:
    x: float
    y: float
    width: int
    height: int
    color: np.ndarray

    def matches(self, other):
        return np.max(np.abs(self.color - other.color)) <= 24


def _marks(pixels, mask):
    """Find solid colored rectangles. Reject complex graphics before OCR."""
    labels, count = ndimage.label(mask)
    if count > 10000:
        return []
    marks = []
    for label, (y, x) in enumerate(ndimage.find_objects(labels), 1):
        w, h = x.stop - x.start, y.stop - y.start
        if min(w, h) < 6 or np.mean(labels[y, x] == label) < (0.87 if max(w, h) < 24 else 0.94):
            continue
        color = pixels[y.start + h // 2, x.start + w // 2].astype(int)
        marks.append(Mark(x.start + w / 2, y.start + h / 2, w, h, color))
        if len(marks) > 100:
            return []
    return sorted(marks, key=lambda r: r.x)


def _layout(marks):
    if len(marks) < 6:
        return None
    # The supported layout has a single horizontal legend below a common baseline.
    bottom = max(m.y for m in marks)
    keys = [m for m in marks if bottom - m.y < m.height / 2]
    if not 2 <= len(keys) <= 6 or any(abs(k.width - k.height) > k.width * 0.3 for k in keys):
        return None
    bars = [m for m in marks if m.y + m.height / 2 < bottom - keys[0].height]
    n = len(keys)
    if len(bars) + n != len(marks) or len(bars) < 2 * n or len(bars) % n:
        return None
    base = bars[0].y + bars[0].height / 2
    for i, bar in enumerate(bars):
        if abs(bar.y + bar.height / 2 - base) > 3 or abs(bar.width - bars[0].width) > 3:
            return None
        if [j for j, key in enumerate(keys) if key.matches(bar)] != [i % n]:
            return None
    centers = [np.mean([b.x for b in bars[i : i + n]]) for i in range(0, len(bars), n)]
    step = float(np.median(np.diff(centers)))
    if np.max(np.abs(np.diff(centers) - step)) > step * 0.08:
        return None
    return bars, keys, centers, step, base


def _read(layout, words):
    if not words:
        return None
    bars, keys, centers, step, base = layout

    def phrase(left, right, top, bottom):
        line = [w for w in words if left <= w[0] < right and top < w[1] < bottom]
        if not line or min(w[2] for w in line) < 70:
            return ""
        return " ".join(w[3] for w in sorted(line))

    series = [
        phrase(
            k.x,
            keys[i + 1].x if i + 1 < len(keys) else float("inf"),
            k.y - k.height,
            k.y + k.height,
        )
        for i, k in enumerate(keys)
    ]
    if not all(series) or len(set(series)) != len(keys):
        return None
    rows, ratios = [], []
    n = len(keys)
    for i, center in enumerate(centers):
        name = phrase(center - step / 2, center + step / 2, base, keys[0].y - keys[0].height)
        if not name or any(row[0] == name for row in rows):
            return None
        row = [name]
        for bar in bars[i * n : (i + 1) * n]:
            top = bar.y - bar.height / 2
            labels = [
                t
                for x, y, conf, t in words
                if abs(x - bar.x) < bar.width * 0.55
                and 0 < top - y < bar.width * 1.5
                and conf >= 80
                and re.fullmatch(r"[0-9]{1,10}(?:\.[0-9]{1,8})?", t)
            ]
            if len(labels) != 1 or not float(labels[0]):
                return None
            row.append(labels[0])
            ratios.append(bar.height / float(labels[0]))
        rows.append(row)
    # A misplaced decimal or mismatched data label should invalidate the mapping.
    scale = float(np.median(ratios))
    if any(abs(r - scale) > 0.08 * scale for r in ratios):
        return None
    return {"series": series, "rows": rows}


def extract(image, read_words):
    if image.width * image.height > 4_000_000:
        return None
    pixels = np.asarray(image)
    chroma = np.ptp(pixels, axis=2)
    layout = _layout(_marks(pixels, chroma > 80))
    if not layout:
        return None
    # Separate black printed labels from the bars and light grid lines.
    ink = (chroma < 50) & (pixels.max(axis=2) < 175)
    clean = Image.fromarray(255 - ink.astype(np.uint8) * 255)
    return _read(layout, read_words(clean))


def describe(chart):
    return "\n".join(
        name
        + " — "
        + ", ".join(
            f"{label} = {value}" for label, value in zip(chart["series"], values, strict=True)
        )
        for name, *values in chart["rows"]
    )
