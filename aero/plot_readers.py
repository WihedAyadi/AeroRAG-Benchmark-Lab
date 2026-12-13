"""Read single-panel charts in the indexed pixel coordinate frame."""

import re
from collections import Counter

import numpy as np
from scipy import ndimage


def words(g):
    for item in g["words"]:
        x, y, r, b = item["bbox"]
        yield (x + r) / 2, (y + b) / 2, item["text"], item["mode"], item["confidence"]


def phrase(g, left, top, right, bottom):
    for mode in ("default", "sparse"):
        line = sorted(
            (x, t)
            for x, y, t, m, c in words(g)
            if m == mode and c >= 35 and left < x < right and top < y < bottom
        )
        if line:
            return " ".join(t for _, t in line)
    return ""


def rectangles(image, g):
    """Match PDF fill colors, or connected flat interiors including small legend keys."""
    paths = [
        (p["bbox"], tuple(round(v * 255) for v in p["fill"]))
        for p in g.get("paths", [])
        if p.get("fill")
        and len(p["items"]) == 1
        and p["items"][0][0] == "re"
        and np.ptp(p["fill"]) > 0.12
    ]
    if paths:
        return paths
    pixels = np.asarray(image)
    boxes = []
    colors = Counter(tuple(r["rgb"]) for r in g["regions"])
    for color, _ in colors.most_common(6):
        if max(color) - min(color) < 30:
            continue
        mask = np.ones(pixels.shape[:2], dtype=bool)
        for plane, v in zip(np.moveaxis(pixels, 2, 0), color, strict=True):
            mask &= (plane >= max(0, v - 16)) & (plane <= min(255, v + 16))
        # Thin horizontal grid lines may split otherwise solid bars.
        length = max(3, round(image.height * 0.012))
        mask = ndimage.maximum_filter1d(mask, length, axis=0)
        mask = ndimage.minimum_filter1d(mask, length, axis=0)
        labels, n = ndimage.label(mask)
        if n > 2000:
            return []
        for i, (y, x) in enumerate(ndimage.find_objects(labels), 1):
            if x.stop - x.start >= 5 and y.stop - y.start >= 5 and (labels[y, x] == i).mean() > 0.9:
                boxes.append(((x.start, y.start, x.stop, y.stop), color))
    return boxes


def scale(g, left, base):
    """Require three aligned, mutually consistent numeric ticks including zero."""
    for mode in ("default", "sparse"):
        ticks = [
            (y, float(t))
            for x, y, t, m, c in words(g)
            if x < left and m == mode and c >= 45 and re.fullmatch(r"\d+(?:\.\d+)?", t)
        ]
        if len(ticks) < 3 or not any(t == 0 and abs(y - base) < 6 for y, t in ticks):
            continue
        factors = [(base - y) / t for y, t in ticks if t]
        if len(factors) < 2:
            continue
        factor = float(np.median(factors))
        if factor > 0 and all(abs(base - y - t * factor) < 6 for y, t in ticks):
            return factor
    return None


def bars(image, g):
    boxes = rectangles(image, g)
    if not 6 <= len(boxes) <= 128:
        return None
    w, h = image.size
    # Choose a common bottom and require a varying height, repeated color sequence.
    base = max((b[3] for b, _ in boxes), key=lambda y: sum(abs(b[3] - y) < 3 for b, _ in boxes))
    marks = sorted((b, c) for b, c in boxes if abs(b[3] - base) < 3)
    keys = [(b, c) for b, c in boxes if abs(b[3] - base) >= 3]
    colors = list(dict.fromkeys(c for _, c in marks))
    n = len(colors)
    if (
        not 2 <= n <= 6
        or len(keys) != n
        or len(marks) < 2 * n
        or len(marks) % n
        or {c for _, c in keys} != set(colors)
        or base < h * 0.55
    ):
        return None
    width = marks[0][0][2] - marks[0][0][0]
    if any(
        c != colors[i % n]
        or abs(r - x - width) > max(2, width * 0.08)
        or (i and x < marks[i - 1][0][2] - 1)
        for i, ((x, y, r, b), c) in enumerate(marks)
    ):
        return None
    names = {}
    for (x, y, r, b), c in keys:
        if (r - x) > w * 0.12 or b - y > h * 0.14:
            return None
        edge = min([a for (a, t, _, u), _ in keys if a > r and t < b and u > y] + [w])
        names[c] = phrase(g, r, y - 5, min(edge, r + w * 0.34), b + 5)
    if not all(names.values()) or len(set(names.values())) != n:
        return None
    centers = [(marks[i][0][0] + marks[i + n - 1][0][2]) / 2 for i in range(0, len(marks), n)]
    step = float(np.median(np.diff(centers)))
    if any(abs(d - step) > 0.1 * step for d in np.diff(centers)):
        return None
    factor = scale(g, marks[0][0][0], base)
    heights = []
    rows = []
    for i, center in enumerate(centers):
        label = phrase(
            g, center - step * 0.48, base, center + step * 0.48, base + min(h * 0.11, step * 0.8)
        )
        if not label or any(r[0] == label for r in rows):
            return None
        row = [label]
        group = []
        for (x, y, r, b), _ in marks[i * n : (i + 1) * n]:
            group.append(round(b - y, 2))
            labels = {
                t
                for a, z, t, _, c in words(g)
                if x < a < r
                and 0 < y - z < min(h * 0.08, width)
                and c >= 55
                and re.fullmatch(r"\d+(?:\.\d+)?", t)
            }
            row.append(next(iter(labels)) if len(labels) == 1 else "")
        heights.append(group)
        rows.append(row)
    printed = all(v for row in rows for v in row[1:])
    if printed:
        ratios = [
            dy / float(v)
            for row, group in zip(rows, heights, strict=True)
            for dy, v in zip(group, row[1:], strict=True)
            if float(v) > 0
        ]
        if len(ratios) != len(marks):
            return None
        unit = factor or float(np.median(ratios))
        if any(abs(v - unit) > 0.08 * unit for v in ratios):
            return None
        method = "Printed values checked against bar heights and legend colors."
    else:
        for row, group in zip(rows, heights, strict=True):
            row[1:] = [f"≈ {dy / factor:.3g}" if factor else f"{dy:g} px" for dy in group]
        method = (
            "Approximate values from a linear zero-based axis."
            if factor
            else "Relative heights in pixels only. No calibrated scale."
        )
    return {
        "header": ["Category", *[names[c] for c in colors]],
        "rows": rows,
        "method": method,
        "heights": heights,
    }


def bar_answer(question, data):
    q = question.casefold()
    matched = [
        i
        for i, row in enumerate(data["rows"])
        if re.search(rf"(?<!\w){re.escape(row[0].casefold())}(?!\w)", q)
    ]
    if len(matched) != 1:
        return None
    i = matched[0]
    row = data["rows"][i]
    names = data["header"][1:]
    support = row[0] + " — " + ", ".join(f"{s} = {v}" for s, v in zip(names, row[1:], strict=True))
    if re.search(r"\b(tallest|highest|shortest|lowest)\b", q) and re.search(
        r"\b(which|what) (?:bar|series|group)", q
    ):
        values = data["heights"][i] if "heights" in data else list(map(float, row[1:]))
        best = (min if re.search(r"shortest|lowest", q) else max)(values)
        if values.count(best) == 1:
            return names[values.index(best)], support
    if re.search(r"\b(values?|scores?)\b", q) and not re.search(
        r"\b(average|difference|sum|ratio)\b", q
    ):
        if any(v.endswith(" px") for v in row[1:]):
            return None
        selected = [v for s, v in zip(names, row[1:], strict=True) if s.casefold() in q]
        if len(selected) == 1:
            return selected[0], support
        if not selected and re.search(r"\b(both|all)\b", q):
            return support, support
    return None
