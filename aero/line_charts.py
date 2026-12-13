"""Read printed grids below line plots. Interpolate only between adjacent observations."""

import itertools
import re
import shutil
from time import monotonic

import numpy as np
import pytesseract
from PIL import ImageOps

from .plot_readers import words

NUMBER = re.compile(r"-?\d{1,9}(?:\.\d{1,6})?")


def _cell(image, g, box, numeric, deadline):
    left, top, right, bottom = box
    crop = image.crop(box).convert("L")
    ink = np.asarray(crop) < 150
    if not ink.any():
        return ""
    start, end = np.flatnonzero(ink.any(axis=0))[[0, -1]]
    for mode in ("default", "sparse"):
        found = sorted(
            (x, t)
            for x, y, t, m, c in words(g)
            if m == mode and left < x < right and top < y < bottom and c >= 65
        )
        text = " ".join(t for _, t in found)
        if (
            numeric
            and NUMBER.fullmatch(text)
            and any(
                item["text"] == text
                and item["bbox"][0] <= left + start + 3
                and item["bbox"][2] >= left + end - 3
                and top < item["bbox"][1] < bottom
                for item in g["words"]
            )
        ):
            return text
        if not numeric and re.fullmatch(r"[A-Za-z][\w -]+", text):
            return text
    remaining = deadline - monotonic()
    if remaining <= 0 or not shutil.which("tesseract"):
        return ""
    if numeric:
        crop = crop.crop(crop.point(lambda v: 255 if v < 150 else 0).getbbox())
    else:
        # Skip line-style keys (solid, dashed or dotted) before the series name.
        columns = np.flatnonzero(ink.sum(axis=0) > crop.height * 0.18)
        if len(columns) and columns[0] > crop.height:
            crop = crop.crop((int(columns[0]) - 6, 0, crop.width, crop.height))
    ratio = min(3, 1500 / crop.width, 160 / crop.height)
    if ratio > 1:
        crop = crop.resize((round(crop.width * ratio), round(crop.height * ratio)))
    crop = ImageOps.expand(crop, 20, 255)
    config = "--psm 7"
    if numeric:
        config = "--psm 8 -c tessedit_char_whitelist=0123456789.-"
    text = pytesseract.image_to_string(crop, config=config, timeout=min(2, remaining)).strip()
    if numeric:
        return text if NUMBER.fullmatch(text) else ""
    return re.sub(r"^[^\w]+", "", text).strip()


def grid(image, g):
    horizontal = sorted(
        [b for b in g["lines"] if b[2] - b[0] > 0.55 * image.width], key=lambda b: b[1]
    )
    if not 3 <= len(horizontal) <= 10 or horizontal[0][1] < image.height * 0.4:
        return None
    vertical = sorted(
        b for b in g["lines"] if b[1] <= horizontal[0][3] and b[3] >= horizontal[-1][1]
    )
    if not 4 <= len(vertical) <= 24:
        return None
    # Some grids omit the empty cell in the top left corner.
    if vertical[0][0] - horizontal[1][0] > 0.1 * image.width:
        vertical.insert(0, [horizontal[1][0], 0, horizontal[1][0] + 3, 0])
    if (len(horizontal) - 1) * (len(vertical) - 1) > 80:
        return None
    deadline = monotonic() + 10
    table = []
    for i, (top, bot) in enumerate(itertools.pairwise(horizontal)):
        row = []
        for j, (left, right) in enumerate(itertools.pairwise(vertical)):
            box = (left[2] + 2, top[3] + 2, right[0] - 2, bot[1] - 2)
            if box[2] - box[0] < 10 or box[3] - box[1] < 10:
                return None
            row.append("Series" if not (i or j) else _cell(image, g, box, j > 0, deadline) or "—")
        table.append(row)
    header = table.pop(0)
    if "—" in header or any(a >= b for a, b in zip(map(float, header[1:]), map(float, header[2:]))):
        return None
    if any(r[0] == "—" for r in table) or len({r[0].casefold() for r in table}) != len(table):
        return None
    return {
        "header": header,
        "rows": table,
        "method": "Printed grid read by cell position. A dash marks unreadable data.",
    }


def _series(text):
    return [w.removesuffix("s") for w in re.findall(r"\w+", text.casefold())]


def line_answer(question, data):
    q = question.casefold()
    rows = [
        r
        for r in data["rows"]
        if _series(r[0])
        and (" " + " ".join(_series(r[0])) + " ") in (" " + " ".join(_series(q)) + " ")
    ]
    if len(rows) != 1:
        return None
    row = rows[0]
    points = dict(zip(map(float, data["header"][1:]), row[1:], strict=True))
    query = re.sub(r"\bfig(?:ure)?\.?\s*\d+\w*", "", q)
    requested = [float(t) for t in re.findall(r"(?<!\w)\d+(?:\.\d+)?(?!\w)", query)]
    trend = re.search(r"\b(?:trend|change|increase|decrease|difference|decline)\b", q)
    if not requested and trend:
        requested = [min(points), max(points)]
    if not 1 <= len(requested) <= 6:
        return None
    labels = []
    values = []
    for x in requested:
        if x in points:
            if points[x] == "—":
                return None
            labels.append(f"{x:g} = {points[x]}")
            values.append(points[x])
        elif len(requested) == 1 and re.search(r"interpolat|estimat", q):
            for a, b in itertools.pairwise(points):
                if a < x < b and "—" not in (points[a], points[b]):
                    first, last = float(points[a]), float(points[b])
                    value = first + (last - first) * (x - a) / (b - a)
                    return (
                        f"≈ {value:.6g} (linear interpolation)",
                        f"{row[0]}: {a:g} = {first:g}, {b:g} = {last:g}",
                    )
            return None
        else:
            return None
    support = row[0] + " — " + ", ".join(labels)
    if trend and len(values) == 2:
        delta = float(values[1]) - float(values[0])
        direction = "increase" if delta > 0 else "decrease" if delta < 0 else "no change"
        return f"Net {direction} of {abs(delta):.6g} ({values[0]} to {values[1]})", support
    if trend or re.search(r"\b(?:average|sum|ratio|percent|highest|lowest)\b", q):
        return None
    return ", ".join(values), support
