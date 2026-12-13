"""Explainable, read-only type suggestions for indexed visuals."""

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from .models import Chunk

# Prefer explicit chart names over generic words such as "comparison" or "distribution".
CAPTION_RULES = (
    ("Venn diagram", r"venn(?: diagram)?"),
    ("Bar chart", r"(?:bar|column) (?:chart|graph|plot)s?"),
    ("Line chart", r"line (?:chart|graph|plot)s?|loss curves?"),
    ("Box plot", r"box ?plots?"),
    ("Flowchart", r"flow ?charts?|workflows?|process (?:flow|diagram)|data flow"),
    (
        "Architecture",
        r"architectures?|frameworks?|system structure|schema design|integration structure|structure of [\w-]*transformer",
    ),
    (
        "Network diagram",
        r"network diagrams?|visualization of (?:[\w -]+ )?(?:kg|knowledge graphs?)",
    ),
    ("Matrix", r"confusion matri(?:x|ces)"),
    ("Screenshot", r"screen ?(?:shot|capture)s?|user interface"),
)
LAYERS = ("words", "lines", "regions", "paths")


def _bars(boxes, width, height):
    """Find multiple disjoint bars sharing a baseline but varying in length."""
    for horizontal in (False, True):
        spans = []
        for x, y, r, b in boxes:
            start, end, base, length = (y, b, x, r - x) if horizontal else (x, r, b, b - y)
            if 0 < end - start < (height if horizontal else width) / 5 and length > 0:
                spans.append((start, end, base, length))
        spans.sort()
        unit = width if horizontal else height
        for start, end, base, length in spans:
            last, lengths = end, [length]
            for a, b, edge, size in spans:
                if a < last - 0.5 or abs(edge - base) > max(1, unit * 0.009):
                    continue
                if abs((b - a) / (end - start) - 1) < 0.18:
                    lengths.append(size)
                    last = b
            if len(lengths) >= 3 and max(lengths) - min(lengths) > unit * 0.14:
                return True
    return False


def _overlaps(regions, width, height):
    """Look for overlapping color fields with matching, separated legend keys."""
    large, keys = [], set()
    for region in regions:
        x, y, r, b = region["bbox"]
        color = tuple(region["rgb"])
        if max(color) - min(color) < 12:
            continue
        if b - y >= height * 0.23 and r - x > width * 0.1:
            large.append((color, x, y, r, b))
        elif 0.8 < (r - x) / (b - y) < 1.25:
            keys.add(color)
    if len(keys.intersection(c for c, *_ in large)) < 3:
        return False
    return any(
        min(r, right) - max(x, left) > width * 0.05 and min(b, bottom) - max(y, top) > height * 0.05
        for color, x, y, r, b in large
        for other, left, top, right, bottom in large
        if color != other
    )


def _outlined_sets(image):
    """Three intersecting outlines can enclose seven large, curved white spaces."""
    pixels = np.asarray(image)
    labels, _ = ndimage.label(pixels.min(axis=2) > 204)
    sizes = np.bincount(labels.ravel())
    curved = 0
    for i, (y, x) in enumerate(ndimage.find_objects(labels), 1):
        w, h = x.stop - x.start, y.stop - y.start
        if (
            x.start
            and y.start
            and x.stop < image.width
            and y.stop < image.height
            and min(w, h) > min(image.size) * 0.12
            and 0.25 < sizes[i] / (w * h) < 0.84
        ):
            curved += 1
    return curved == 7


def _joined_regions(regions, height):
    """Printed grid lines sometimes split a solid vertical bar into strips."""
    boxes = {}
    for region in sorted(regions, key=lambda r: r["bbox"][1]):
        x, y, right, bottom = region["bbox"]
        key = (x, right, tuple(region["rgb"]))
        if key in boxes:
            previous = boxes[key]
            if y - previous[3] > height * 0.015:
                yield previous
            else:
                y = previous[1]
        boxes[key] = (x, y, right, bottom)
    yield from boxes.values()


def _trace_above_grid(top):
    # Look for a thin connected stroke spanning multiple rows and columns.
    labels, _ = ndimage.label(top.min(axis=2) < 215, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    for i, (y, x) in enumerate(ndimage.find_objects(labels), 1):
        w, h = x.stop - x.start, y.stop - y.start
        if w > top.shape[1] * 0.3 and h > top.shape[0] * 0.2 and sizes[i] < w * h * 0.16:
            return True
    return False


def _layout(g, image_path):
    w, h = g["size"]
    regions = g.get("regions", [])
    rectangles = [
        p["bbox"]
        for p in g.get("paths", [])
        if p.get("fill") is not None and len(p["items"]) == 1 and p["items"][0][0] == "re"
    ]
    if _bars(rectangles, w, h) or _bars(list(_joined_regions(regions, h)), w, h):
        return "Bar chart", "Similar-width bars share a baseline and vary in length."
    if _overlaps(regions, w, h):
        return "Venn diagram", "Overlapping color regions match three or more legend keys."

    lines = g.get("lines", [])
    grid = [y for x, y, right, _ in lines if right - x > w * 0.55]
    vertical = sum(bottom - y > h * 0.10 for _, y, _, bottom in lines)
    if len(grid) >= 3 and min(grid) > h * 0.45 and vertical >= 3:
        with Image.open(image_path) as image:
            image.thumbnail((320, 320))
            top = np.asarray(image.convert("RGB"))[: int(image.height * min(grid) / h)]
            if _trace_above_grid(top[:-1]):
                return "Line chart", "A thin trace spans the plot above a printed grid."
    if 4 <= vertical <= 12 and not grid and not regions:
        with Image.open(image_path) as image:
            image.thumbnail((320, 320))
            if _outlined_sets(image.convert("RGB")):
                return "Venn diagram", "Intersecting outlines enclose seven curved regions."

    words = g.get("words", [])
    numbers = {v["text"] for v in words if re.fullmatch(r"\d{1,2}[.)]", v["text"])}
    boxes = Counter(
        (round((right - x) / w, 1), round((bottom - y) / h, 1))
        for region in regions
        for x, y, right, bottom in [region["bbox"]]
        if right - x > w * 0.08 and bottom - y > h * 0.06
    )
    if len(numbers) >= 3 and max(boxes.values(), default=0) >= 3:
        return "Flowchart", "Repeated filled shapes appear alongside numbered steps."
    marks = sum(
        max(region["rgb"]) < 100 and right - x < w * 0.08 and bottom - y < h * 0.12
        for region in regions
        for x, y, right, bottom in [region["bbox"]]
    )
    if len(lines) >= 12 and marks >= 3 and not grid and len(words) >= 3:
        return "Flowchart", "Short box edges, small connector marks and labels appear together."
    return None


def classify(chunk, geometry, image_path):
    if chunk.modality == "scan":
        return "Page scan", "The parser indexed this page as a single scan."
    if chunk.metadata.get("bar_chart"):
        return "Bar chart", "The chart reader extracted bar series and rows."
    if chunk.metadata.get("ranking"):
        return "Screenshot", "The ranking reader extracted a list of results."
    caption = unicodedata.normalize("NFKC", chunk.metadata.get("caption") or "")
    caption = " ".join(caption.split())
    for kind, pattern in CAPTION_RULES:
        if match := re.search(rf"\b(?:{pattern})\b", caption, re.IGNORECASE):
            return kind, f"The caption mentions “{match[0]}”."
    if re.search(r"\bprompt(?:s| template)?\b", caption, re.IGNORECASE):
        return "Unclassified", "A prompt can contain numbered instructions or diagrams."
    if geometry and (suggestion := _layout(geometry, image_path)):
        return suggestion
    if re.search(r"\b(?:process|processing cycle|preprocessing flow)\b", caption, re.IGNORECASE):
        return "Flowchart", "The caption describes a process. Verify the direction in the image."
    return "Unclassified", "No distinctive caption or layout rule matched."


def _geometry(assets, chunk):
    name = chunk.metadata.get("geometry_id")
    if not name or not re.fullmatch(r"[0-9a-f]{64}\.json", name):
        return {}
    path = assets / name
    if path.is_symlink():
        return {}
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != path.stem:
        return {}
    g = json.loads(data)
    return g if g.get("schema") == 1 and g.get("asset_id") == chunk.asset_id else {}


def describe(chunk: Chunk, assets: Path):
    """Return a compact row. Only the selected preview fetches full spatial data."""
    image = assets / chunk.asset_id
    g = {}
    try:
        if image.is_symlink() or not image.is_file():
            raise OSError
        g = _geometry(assets, chunk)
        kind, reason = classify(chunk, g, image)
    except (OSError, ValueError, KeyError, TypeError, IndexError, ZeroDivisionError):
        kind, reason = "Unclassified", "Visual evidence is unavailable. Rebuild the document."
    row = chunk.model_dump(
        include={
            "id",
            "document_id",
            "filename",
            "page",
            "version",
            "asset_id",
            "modality",
            "section",
        }
    )
    return {
        **row,
        "metadata": {
            "caption": " ".join((chunk.metadata.get("caption") or "").split()),
            "geometry_id": chunk.metadata.get("geometry_id") if g else None,
            "detail_id": chunk.metadata.get("detail_id"),
        },
        "kind": kind,
        "reason": reason,
        "size": g.get("size"),
        "counts": {key: len(g.get(key, [])) for key in LAYERS},
        "limited": [key for key in LAYERS if g.get(key + "_truncated")],
    }
