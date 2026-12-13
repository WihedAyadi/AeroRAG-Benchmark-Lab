"""Verify membership of printed numerals against three measured circle outlines."""

import re
import shutil

import numpy as np
import pytesseract
from PIL import Image, ImageOps
from scipy import ndimage


def circles(mask):
    """Seeded three-point hypotheses, scored by angular coverage of actual ink."""
    y, x = np.nonzero(mask)
    if len(x) < 150:
        return []
    h, w = mask.shape
    rng = np.random.default_rng(0)
    indices = rng.integers(len(x), size=(3, 12000))
    a, b, c = x[indices].astype(float)
    d, e, f = y[indices].astype(float)
    u, v = b - a, e - d
    s, t = c - a, f - d
    det = 2 * (u * t - v * s)
    valid = np.abs(det) > 1
    det[~valid] = 1
    dx = ((u * u + v * v) * t - (s * s + t * t) * v) / det
    dy = ((s * s + t * t) * u - (u * u + v * v) * s) / det
    radius = np.hypot(dx, dy)
    cx, cy = a + dx, d + dy
    valid &= (
        (radius > min(h, w) * 0.12)
        & (cx - radius >= -5)
        & (cy - radius >= -5)
        & (cx + radius < w + 5)
        & (cy + radius < h + 5)
    )
    candidates = np.column_stack((cx[valid], cy[valid], radius[valid]))
    if not len(candidates):
        return []
    theta = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    samples = np.rint(
        candidates[:, None, :2]
        + candidates[:, None, 2:] * np.column_stack((np.cos(theta), np.sin(theta)))
    ).astype(int)
    ink = ndimage.maximum_filter(mask, 5)
    score = ink[samples[:, :, 1].clip(0, h - 1), samples[:, :, 0].clip(0, w - 1)].mean(axis=1)
    found = []
    for i in np.argsort(-score):
        if score[i] < 0.85:
            break
        item = candidates[i]
        if all(np.linalg.norm(item - p) > min(w, h) * 0.06 for p in found):
            found.append(item)
            if len(found) > 3:
                return []
    return sorted(found, key=lambda p: p[0]) if len(found) == 3 else []


def read(image, g):
    if not shutil.which("tesseract"):
        return None
    dark = np.asarray(image).min(axis=2) < 110
    labels, count = ndimage.label(dark, np.ones((3, 3)))
    if not count or count > 8000:
        return None
    regions = ndimage.find_objects(labels)
    i = int(np.bincount(labels.ravel())[1:].argmax())
    ys, xs = regions[i]
    shapes = circles(labels[ys, xs] == i + 1)
    if len(shapes) != 3:
        return None
    boxes = {}
    for y, x in regions:
        height = y.stop - y.start
        if not (
            0.018 * image.height < height < 0.16 * image.height
            and 2 < x.stop - x.start < height * 1.6
        ):
            continue
        center = np.array([(x.start + x.stop) / 2 - xs.start, (y.start + y.stop) / 2 - ys.start])
        distances = [r - np.linalg.norm(center - [a, b]) for a, b, r in shapes]
        membership = tuple(j for j, d in enumerate(distances) if d > 0)
        if membership and min(map(abs, distances)) > height * 0.35:
            boxes.setdefault(membership, []).append((x.start, y.start, x.stop, y.stop))
    rows = []
    for members, parts in sorted(boxes.items()):
        left, top, right, bottom = zip(*parts, strict=True)
        h = max(bottom) - min(top)
        if len(parts) > 6 or max(top) - min(top) > 0.25 * h or max(right) - min(left) > 5 * h:
            continue
        crop = dark[min(top) : max(bottom), min(left) : max(right)]
        tile = Image.fromarray(255 - 255 * crop.astype(np.uint8))
        tile = ImageOps.expand(tile.resize((round(tile.width * 90 / tile.height), 90)), 25, 255)
        value = pytesseract.image_to_string(
            tile, config="--psm 8 -c tessedit_char_whitelist=0123456789", timeout=2
        ).strip()
        if re.fullmatch(r"\d{1,6}", value):
            rows.append([" ∩ ".join("ABC"[j] for j in members), value])
    if rows:
        return {
            "method": "Circles A–C ordered by center from left to right. Counts refer to exclusive regions. Missing regions are unknown.",
            "header": ["Inside exactly", "Count"],
            "rows": rows,
            "circles": [
                [round(a + xs.start, 1), round(b + ys.start, 1), round(r, 1)] for a, b, r in shapes
            ],
        }


def answer(question, data):
    if not re.search(r"\b(?:all three|all 3|three-way|triple)\b", question, re.IGNORECASE):
        return None
    if not re.search(r"\b(?:intersection|inside|overlap|common|shared)\b", question, re.IGNORECASE):
        return None
    for region, value in data["rows"]:
        if region == "A ∩ B ∩ C":
            return value, f"Inside {region}: {value}"
    return None
