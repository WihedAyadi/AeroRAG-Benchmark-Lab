"""Recover captioned, horizontally ruled tables from native PDF words."""

import re
from bisect import bisect_right
from collections import defaultdict

import pymupdf as pdf

CAPTION = re.compile(r"^table\s*(\d+[a-z]?)\b", re.IGNORECASE)


def _lines(words):
    lines = []
    for word in sorted(words, key=lambda w: w[1]):
        if not lines or word[1] - lines[-1][0][1] > 2:
            lines.append([])
        lines[-1].append(word)
    return [sorted(line, key=lambda w: w[0]) for line in lines]


def _grid(words, middle):
    """Use gutters in a left-aligned header. A blank key continues the previous row."""
    head = [w for w in words if w[3] <= middle]
    body = [w for w in words if w[1] >= middle]
    if not head or not body or len(head) + len(body) != len(words):
        return []
    # Find whitespace shared by every line of the header, including wrapped labels.
    right = 0
    starts = []
    for word in sorted(head, key=lambda w: w[0]):
        if not starts or word[0] - right >= 6:
            starts.append(word[0])
        right = max(right, word[2])
    if not 2 <= len(starts) <= 100:
        return []
    boundaries = [x - 2 for x in starts[1:]]
    rows = [[""] * len(starts)]
    for header, region in ((True, head), (False, body)):
        for line in _lines(region):
            if not header and line[0][0] < boundaries[0]:
                rows.append([""] * len(starts))
            if not header and len(rows) == 1:
                return []
            for left, _, right, _, text, *_ in line:
                col = bisect_right(boundaries, left)
                if col != bisect_right(boundaries, right):
                    return []  # A word crosses a guessed boundary.
                rows[-1][col] = (rows[-1][col] + " " + text).strip()
    # A label spanning several rows needs a different layout model.
    if any(not any(row[1:]) for row in rows[1:]):
        return []
    if len(rows) < 2 or not all(any(r[i] for r in rows[1:]) for i in range(len(starts))):
        return []
    return rows


def ruled_tables(page, blocks, drawings):
    """Require a numbered caption immediately above three matching horizontal rules."""
    rules = defaultdict(set)
    for drawing in drawings:
        box = drawing["rect"]
        if box.height <= 1 and box.width >= 60:
            rules[round(box.x0), round(box.x1)].add(box.y0)
    captions = [b for b, text in blocks if CAPTION.match(text)]
    if not captions:
        return
    for (left, right), heights in rules.items():
        heights = sorted(heights)
        for i, (top, middle, bottom) in enumerate(zip(heights, heights[1:], heights[2:])):
            # Do not mistake the first row separator of a full grid for its bottom.
            if i + 3 < len(heights) and not any(bottom < c.y0 < heights[i + 3] for c in captions):
                continue
            if not 6 <= middle - top <= 60 or bottom - middle < 6:
                continue
            candidates = [b for b in captions if abs(b.x0 - left) < 12 and 0 <= top - b.y1 <= 35]
            if not candidates:
                continue
            y = max(candidates, key=lambda b: b.y1).y0
            caption = " ".join(
                page.get_text(
                    "text", clip=pdf.Rect(left - 1, y - 1, right + 1, top), sort=True
                ).split()
            )
            label = CAPTION.match(caption)
            if not label:
                continue
            bbox = pdf.Rect(left, top, right, bottom)
            rows = _grid(page.get_text("words", clip=bbox), middle)
            if rows:
                yield rows, list(bbox), {"caption": caption, "table_number": label[1].lower()}
