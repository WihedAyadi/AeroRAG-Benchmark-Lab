"""Recover numbered PDF tables and associate captions with detected grids."""

import re
from bisect import bisect_right
from collections import defaultdict

import pymupdf as pdf

CAPTION = re.compile(r"^table\s*(\d+[a-z]?)\b", re.IGNORECASE)


def grid_caption(page, blocks, bbox):
    """Match one adjacent, left-aligned caption above a PyMuPDF grid."""
    left, top, right, _ = bbox
    candidates = []
    for box, text in blocks:
        if not left - 12 <= box.x0 < right or box.x1 > right + 12 or not 0 < top - box.y0 <= 55:
            continue
        # A sentence such as "Table 2 shows ..." is not a caption.
        label = CAPTION.match(text)
        if not label or not re.match(r"[ \t]*(?:$|\n|[.:–—])", text[label.end() :]):
            continue
        candidates.append((box, text, label[1].lower()))
    if len(candidates) != 1:
        return None
    box, text, number = candidates[0]
    if (
        abs(box.x0 - left) > 12
        or top - box.y1 > 18
        or any(
            box.y1 <= other.y0 and other.y1 <= top and other.x0 < right and other.x1 > left
            for other, _ in blocks
        )
    ):
        return None
    if box.y1 > top:
        # PDF producers sometimes put the caption and all cells in one block.
        clip = pdf.Rect(box.x0 - 1, box.y0 - 1, box.x1 + 1, top)
        text = page.get_text("text", clip=clip, sort=True)
    caption = " ".join(text.split())
    match = CAPTION.match(caption)
    if not match or match[1].lower() != number or len(caption) > 500:
        return None
    return {"caption": caption, "table_number": number}


def _lines(words):
    lines = []
    for word in sorted(words, key=lambda w: w[1]):
        if not lines or word[1] - lines[-1][0][1] > 2:
            lines.append([])
        lines[-1].append(word)
    return [sorted(line, key=lambda w: w[0]) for line in lines]


_MEASURE = re.compile(r"[+−-]?\d+(?:[.,]\d+)*\s*(?:%|ms|s)?")


def _aligned_rows(page, cells, row):
    """Split a stacked label and numeric columns only on shared printed lines."""
    columns = [[part.strip() for part in (value or "").splitlines()] for value in row]
    count = len(columns[0])
    if (
        count < 2
        or len(columns) < 3
        or len(cells) != len(columns)
        or any(len(col) != count for col in columns)
        or not all(columns[0])
        or any(not _MEASURE.fullmatch(v) for col in columns[1:] for v in col)
    ):
        return [row]

    # Equal line counts alone can also describe wrapped or staggered cells.
    baselines = None
    for box, parts in zip(cells, columns, strict=True):
        if not box:
            return [row]
        lines = _lines(page.get_text("words", clip=pdf.Rect(box)))
        if len(lines) != count:
            return [row]
        for words, part in zip(lines, parts, strict=True):
            if "".join(w[4] for w in words) != "".join(part.split()):
                return [row]
        positions = [line[0][1] for line in lines]
        if baselines is not None and any(
            abs(a - b) > 2 for a, b in zip(positions, baselines, strict=True)
        ):
            return [row]
        if baselines is None:
            baselines = positions
    return [list(values) for values in zip(*columns, strict=True)]


def grid_rows(page, table):
    rows = table.extract()
    if not rows or len(rows) != len(table.rows):
        return rows
    result = [rows[0]]
    for layout, row in zip(table.rows[1:], rows[1:], strict=True):
        result.extend(_aligned_rows(page, layout.cells, row))
    return result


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
            # Starting on a later separator would turn the first grid row into
            # caption text and discard its header. Leave full grids to PyMuPDF.
            candidates = [
                b
                for b in captions
                if abs(b.x0 - left) < 12
                and 0 <= top - b.y1 <= 35
                and (not i or heights[i - 1] < b.y0)
            ]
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
