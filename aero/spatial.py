"""Geometry for inspecting a figure. All boxes use the indexed PNG's pixel edges."""

import json
import math
from itertools import islice

import numpy as np
import pymupdf as pdf
from PIL import Image
from scipy import ndimage

MAX_WORDS = 2000
MAX_PATHS = 1024
MAX_COMMANDS = 10000
MAX_LINES = 512
MAX_REGIONS = 128


def word_boxes(words, mode, size):
    """Keep word boundaries before converting sparse OCR to centre points."""
    width, height = size
    for w in words[: MAX_WORDS + 1]:
        x, y = max(0, w.left), max(0, w.top)
        right, bottom = min(width, w.left + w.width), min(height, w.top + w.height)
        if x < right and y < bottom and math.isfinite(w.confidence):
            yield {
                "text": w.text[:256],
                "bbox": [x, y, right, bottom],
                "confidence": round(w.confidence, 2),
                "line": w.line,
                "mode": mode,
            }


def raster_lines(image):
    """Locate long straight dark runs. Keep geometry without assuming a table or edges."""
    sample = image.convert("L")
    sample.thumbnail((2048, 2048), Image.Resampling.BILINEAR)
    dark = np.asarray(sample) < 155
    sx, sy = image.width / sample.width, image.height / sample.height
    for axis, length in enumerate(dark.shape):
        span = max(24, length // 12)
        if length < span:
            continue
        # A 1D opening suppresses text and restores the endpoints of surviving runs.
        # A narrow gap through lettering in a solid shape can also look like a
        # line. Require light pixels on either side of a candidate stroke.
        radius = max(4, min(dark.shape) // 100)
        halo = ndimage.uniform_filter1d(
            dark.astype(np.float32), 2 * radius + 1, axis=1 - axis, mode="constant"
        )
        runs = ndimage.minimum_filter1d(dark, span | 1, axis=axis, mode="constant")
        runs = ndimage.maximum_filter1d(runs, span | 1, axis=axis, mode="constant")
        labels, count = ndimage.label(runs)
        if count > 10000:
            continue
        for y, x in ndimage.find_objects(labels):
            across = (x, y)[axis]
            if across.stop - across.start <= max(4, length / 80) and halo[y, x].mean() < 0.55:
                yield [
                    round(x.start * sx),
                    round(y.start * sy),
                    round(x.stop * sx),
                    round(y.stop * sy),
                ]


def fill_regions(image):
    """Approximate bounds of flat interiors, without assigning meaning to the shapes."""
    ratio = min(1, 1024 / max(image.size))
    sample = (
        image
        if ratio == 1
        else image.resize(
            (max(1, round(image.width * ratio)), max(1, round(image.height * ratio))),
            Image.Resampling.BILINEAR,
        )
    )
    pixels = np.asarray(sample)
    # Adjacent fills can have the same brightness. Check each channel so a
    # change in hue still separates their interiors.
    uniform = pixels.min(axis=2) < 230
    for channel in np.moveaxis(pixels, 2, 0):
        spread = ndimage.maximum_filter(channel, 5) - ndimage.minimum_filter(channel, 5)
        uniform &= spread < 16
    labels, count = ndimage.label(uniform)
    if count > 10000:
        return
    sx, sy = image.width / sample.width, image.height / sample.height
    for i, (y, x) in enumerate(ndimage.find_objects(labels), 1):
        w, h = x.stop - x.start, y.stop - y.start
        if min(w, h) < 10 or (w, h) == sample.size:
            continue
        inside = labels[y, x] == i
        if inside.mean() < 0.15:
            continue
        yield {
            "bbox": [
                round(x.start * sx),
                round(y.start * sy),
                round(x.stop * sx),
                round(y.stop * sy),
            ],
            "rgb": np.median(pixels[y, x][inside], axis=0).astype(int).tolist(),
        }


def _coords(points):
    return [round(v, 3) for v in points]


def _command(item, matrix):
    kind, *args = item
    if kind == "re":
        return [kind, _coords(args[0] * matrix), *args[1:]]
    if kind == "qu":
        return [kind, *(_coords(p * matrix) for p in args[0])]
    # PyMuPDF line and cubic Bezier commands consist of control points.
    return [kind, *(_coords(p * matrix) for p in args)]


def pdf_geometry(page, box, drawings, scale):
    """Project only paths within this crop, including zero-area horizontal/vertical lines."""
    frame = (box * pdf.Matrix(scale, scale)).irect
    matrix = page.rotation_matrix * pdf.Matrix(scale, scale)
    matrix.e -= frame.x0
    matrix.f -= frame.y0
    paths = []
    remaining = MAX_COMMANDS
    truncated = False
    for drawing in drawings:
        rect = drawing["rect"] * page.rotation_matrix
        if not (box.x0 <= rect.x0 <= rect.x1 <= box.x1 and box.y0 <= rect.y0 <= rect.y1 <= box.y1):
            continue
        items = drawing["items"]
        if len(paths) >= MAX_PATHS or len(items) > remaining:
            truncated = True
            break
        remaining -= len(items)
        paths.append(
            {
                "bbox": _coords(drawing["rect"] * matrix),
                "fill": drawing.get("fill"),
                "stroke": drawing.get("color"),
                "width": (drawing.get("width") or 0) * scale,
                "closed": drawing.get("closePath"),
                "items": [_command(item, matrix) for item in items],
            }
        )
    return {
        "page_bbox": list(box),
        "pdf_to_pixels": list(matrix),
        "paths": paths,
        "paths_truncated": truncated,
    }


def boundaries(image):
    return {
        "lines": list(islice(raster_lines(image), MAX_LINES + 1)),
        "regions": list(islice(fill_regions(image), MAX_REGIONS + 1)),
    }


def encode(asset, size, words, bounds, geometry, detail):
    lines, regions = bounds["lines"], bounds["regions"]
    if not (words or lines or regions or geometry or detail):
        return None
    data = {
        "schema": 1,
        "asset_id": asset,
        "size": size,
        "words": words[:MAX_WORDS],
        "words_truncated": len(words) > MAX_WORDS,
        "lines": lines[:MAX_LINES],
        "lines_truncated": len(lines) > MAX_LINES,
        "regions": regions[:MAX_REGIONS],
        "regions_truncated": len(regions) > MAX_REGIONS,
        **(geometry or {}),
        **(detail or {}),
    }
    return json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()
