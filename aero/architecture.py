"""Recover simple component fan-out and fan-in on orthogonal diagram connectors."""

import re
import shutil
from time import monotonic

import numpy as np
import pytesseract
from PIL import Image
from scipy import ndimage

from . import flow


def _terminal(strip, label):
    # Read the width of a connector going away from a component edge.
    # A junction in the middle of a wire must not become an arrowhead.
    profile = (strip == label).sum(axis=0)
    if len(profile) < 12 or not profile[0] or not profile[:12].all():
        return None
    shaft = np.median(profile[-5:])
    peak = profile[: min(17, len(profile) - 4)].max()
    if not 1 <= shaft <= 10:
        return None
    if peak >= max(shaft * 2.2, shaft + 4) and peak < 0.85 * strip.shape[0]:
        return True
    if peak <= shaft + 2:
        return False
    return None


def wires(ink, boxes):
    mask = ink.copy()
    pads = []
    margin = max(2, round(min(mask.shape) * 0.008))
    for x, y, r, b in boxes:
        x, y = max(0, x - margin), max(0, y - margin)
        r, b = min(mask.shape[1], r + margin), min(mask.shape[0], b + margin)
        mask[y:b, x:r] = False
        pads.append((x, y, r, b))
    labels, count = ndimage.label(mask, np.ones((3, 3)))
    if count > 10000:
        return []
    terminals = {}
    for i, (x, y, r, b) in enumerate(pads):
        dx, dy = (r - x) // 6, (b - y) // 6
        strips = (
            labels[y + dy : b - dy, r : r + 25],
            labels[y + dy : b - dy, max(0, x - 25) : x][:, ::-1],
            labels[b : b + 25, x + dx : r - dx].T,
            labels[max(0, y - 25) : y, x + dx : r - dx].T[:, ::-1],
        )
        for strip in strips:
            if strip.shape[1] < 12:
                continue
            for key in np.unique(strip[:, 0]):
                if key:
                    terminals.setdefault(key, []).append((i, _terminal(strip, key)))
    result = []
    for endpoints in terminals.values():
        if any(head is None for _, head in endpoints):
            continue
        sources = [i for i, head in endpoints if not head]
        targets = [i for i, head in endpoints if head]
        if min(len(sources), len(targets)) != 1 or set(sources) & set(targets):
            continue
        result.extend((i, j) for i in sources for j in targets)
    return sorted(set(result))


def _name(image, box, g):
    _x, _y, _r, _b = box
    pixels = np.asarray(image.crop(box))
    if not shutil.which("tesseract") or np.median(pixels.max(axis=2)) < 130:
        return flow.label(image, box, g)
    # Remove colored block backgrounds while retaining dark letters.
    tile = Image.fromarray((pixels.max(axis=2) > 130).astype("uint8") * 255)
    if tile.getextrema() == (255, 255):
        return ""
    text = " ".join(pytesseract.image_to_string(tile, config="--psm 6", timeout=2).split())
    return text.replace("- ", "-")


def read(image, g):
    pixels = np.asarray(image)
    ink = (np.ptp(pixels, axis=2) > 50) | (pixels.max(axis=2) < 125)
    boxes = flow.blocks(ink)
    if not 2 <= len(boxes) <= 20:
        return None
    links = wires(ink, boxes)
    if not links:
        return None
    deadline = monotonic() + 8
    names = {}
    for i in sorted({v for link in links for v in link}):
        if monotonic() > deadline:
            return None
        name = _name(image, boxes[i], g)
        if re.search(r"[a-zA-Z]{2}", name) and len(name) <= 120:
            names[i] = name
    if len(set(names.values())) != len(names):
        return None
    rows = [[names[i], names[j]] for i, j in links if i in names and j in names]
    if rows:
        return {
            "header": ["Source component", "Feeds"],
            "rows": rows,
            "method": "Connected strokes with measured arrowheads. Only labeled endpoints are shown. Shared connectors may branch.",
        }


def answer(question, data):
    q = flow._key(question)
    incoming = re.search(r"\b(?:feeds?|upstream of|inputs? to)\b", q)
    outgoing = re.search(r"\b(?:fed by|downstream of|input from|receives? from|outputs? of)\b", q)
    if bool(incoming) == bool(outgoing):
        return None
    names = {v for row in data["rows"] for v in row}
    match = incoming or outgoing
    found = [n for n in names if (q[match.end() :].strip() + " ").startswith(flow._key(n) + " ")]
    if len(found) != 1:
        return None
    name = found[0]
    edges = [row for row in data["rows"] if row[int(bool(incoming))] == name]
    if edges:
        return ", ".join(row[int(bool(outgoing))] for row in edges), "\n".join(
            " → ".join(row) for row in edges
        )
