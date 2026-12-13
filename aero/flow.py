"""Directed edges from local shaft coverage and the position of the arrowhead."""

import re
import shutil
from itertools import combinations

import numpy as np
import pytesseract
from scipy import ndimage


def blocks(mask):
    size = max(11, min(mask.shape) // 16) | 1
    solid = ndimage.uniform_filter(mask.astype(np.float32), size, mode="constant") > 0.59
    for layer, outline in ((solid, False), (~mask, True)):
        labels, count = ndimage.label(layer)
        if count > 10000:
            return []
        boxes = []
        for i, (y, x) in enumerate(ndimage.find_objects(labels), 1):
            w, h = x.stop - x.start, y.stop - y.start
            if w < size * 1.7 or h < size or w > mask.shape[1] * 0.7 or h > mask.shape[0] * 0.55:
                continue
            if (labels[y, x] == i).mean() < (0.84 if outline else 0.37):
                continue
            boxes.append((x.start, y.start, x.stop, y.stop))
        if len(boxes) >= 2:
            return boxes if len(boxes) <= 36 else []
    return []


def _axis(a, b, c, d):
    if b < c:
        return b, c
    if d < a:
        return a, d
    mid = (max(a, c) + min(b, d)) / 2
    return mid, mid


def direction(mask, one, two):
    x, y, r, b = one
    u, v, s, t = two
    x0, x1 = _axis(x, r, u, s)
    y0, y1 = _axis(y, b, v, t)
    length = np.hypot(x1 - x0, y1 - y0)
    if length < 15 or length > max(mask.shape) * 0.85:
        return 0
    dx, dy = (x1 - x0) / length, (y1 - y0) / length
    # Sample cross-sections perpendicular to the candidate connector.
    axis = np.linspace(0, length, 100)
    offsets = np.arange(-25, 26)[:, None]
    band = ndimage.map_coordinates(
        mask, [y0 + dy * axis + dx * offsets, x0 + dx * axis - dy * offsets], order=0
    )
    width = band.sum(axis=0)
    if band[22:29].any(axis=0).mean() < 0.91:
        return 0
    shaft = np.median(width[38:62])
    if not 1 <= shaft <= 14:
        return 0

    def head(profile):
        # A node corner narrows toward the shaft. An arrow flares out and
        # then narrows again toward its tip.
        peak = 7 + int(np.argmax(profile[7:36]))
        if profile[:peak].min() > 0.7 * profile[peak]:
            return 0
        return profile[peak]

    left, right = head(width), head(width[::-1])
    if max(left, right) < max(shaft * 1.9, shaft + 4) or min(left, right) > shaft * 1.6:
        return 0
    return 1 if right > left else -1


def label(image, box, g):
    x, y, r, b = box
    for mode in ("default", "sparse"):
        parts = []
        for w in g["words"]:
            l, t, u, v = w["bbox"]
            if w["mode"] == mode and x < (l + u) / 2 < r and y < (t + v) / 2 < b:
                parts.append(((t + v) / 2, l, w["text"], v - t))
        if parts:
            tolerance = np.median([p[3] for p in parts]) * 0.55
            lines = []
            for center, left, text, _ in sorted(parts):
                if not lines or center - lines[-1][0] > tolerance:
                    lines.append((center, []))
                lines[-1][1].append((left, text))
            return " ".join(t for _, line in lines for _, t in sorted(line))
    if shutil.which("tesseract"):
        crop = image.crop(box)
        return " ".join(pytesseract.image_to_string(crop, config="--psm 6", timeout=2).split())
    return ""


def edges(mask, boxes):
    links = []
    for i, j in combinations(range(len(boxes)), 2):
        arrow = direction(mask, boxes[i], boxes[j])
        if arrow:
            links.append((i, j) if arrow > 0 else (j, i))
    return links


def read(image, g):
    ink = np.asarray(image.convert("L")) < 145
    boxes = blocks(ink)
    links = edges(ink, boxes)
    if not links:
        return None
    participants = sorted({i for pair in links for i in pair})
    if len(participants) > 24:
        return None
    names = {i: label(image, boxes[i], g) for i in participants}
    known = [name.casefold() for name in names.values() if name]
    if len(set(known)) != len(known):
        return None
    rows = [[names[a], names[b]] for a, b in links if names[a] and names[b]]
    if rows:
        rows.sort(
            key=lambda row: int(row[0].split(".")[0]) if re.match(r"^\d{1,5}\.", row[0]) else 100000
        )
        return {
            "header": ["From", "To"],
            "rows": rows,
            "method": "Detected straight connectors with a wider arrowhead at one end. Missing arrows do not establish sequence.",
        }


def _key(name):
    name = re.sub(r"^\s*\d+[.)]\s*", "", name.casefold()).replace("&", " and ")
    return " ".join(re.findall(r"\w+", name))


def answer(question, data):
    """Look up unambiguous immediate neighbors, including a constrained two-hop path."""
    q = _key(question)
    rows = data["rows"]
    names = {n for row in rows for n in row}

    def mentioned(pattern):
        found = [
            n
            for n in names
            if _key(n) and re.search(r"\b(?:" + pattern + r") " + re.escape(_key(n)) + r"\b", q)
        ]
        return max(found, key=len) if found else None

    source = mentioned("follows|after|downstream of|from")
    target = mentioned("precedes|before|upstream of|into")
    if re.search(r"\b(?:follows|after|downstream of)\b", q) and not source:
        return None
    if re.search(r"\b(?:precedes|before|upstream of)\b", q) and not target:
        return None
    if not (source or target):
        return None
    candidates = names.copy()
    if source:
        candidates &= {b for a, b in rows if a == source}
    if target:
        candidates &= {a for a, b in rows if b == target}
    if len(candidates) != 1:
        return None
    value = candidates.pop()
    path = " → ".join(item for item in [source, value, target] if item)
    return value, path
