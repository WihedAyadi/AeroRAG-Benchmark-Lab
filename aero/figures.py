"""Recover aligned screenshot rows and labels inside colored diagram blocks."""

import colorsys
import re
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from PIL import Image
from scipy import ndimage


@dataclass(frozen=True)
class Word:
    text: str
    left: int
    top: int
    width: int
    height: int
    confidence: float
    line: tuple[int, int, int] | None = None

    @property
    def y(self):
        return self.top + self.height / 2


def ranking(words):
    """Require adjacent headers and one complete left-aligned label per number."""
    if len(words) > 2000:
        return None
    metrics = [
        w for w in words if w.text.lower() in {"weight", "score", "rank"} and w.confidence >= 70
    ]
    if len(metrics) > 10:
        return None
    for metric in metrics:
        header = sorted(
            (w for w in words if w.left < metric.left and abs(w.y - metric.y) < metric.height / 2),
            key=lambda w: w.left,
        )
        if not header or not re.search(r"(?:^|_)(label|name)$", header[-1].text, re.IGNORECASE):
            continue
        name = header.pop()
        if name.confidence < 70:
            return None
        # Walk back over contiguous header words, e.g. "Top 5 Product_Label".
        left = name.left
        while header and left - header[-1].left - header[-1].width < name.height:
            left = header.pop().left
        span = metric.left - left
        margin = min(name.height, span / 8)
        body = [
            w for w in words if w.y > metric.top + metric.height and w.height >= name.height / 3
        ]
        values = sorted((w for w in body if abs(w.left - metric.left) <= margin), key=lambda w: w.y)
        labels = [w for w in body if left - margin <= w.left < metric.left - margin]
        expected = re.search(
            r"\btop\s+(\d{1,5})\b",
            " ".join(
                w.text
                for w in words
                if left <= w.left <= name.left and abs(w.y - metric.y) < metric.height / 2
            ),
            re.IGNORECASE,
        )
        if not 2 <= len(values) <= 30 or (expected and int(expected[1]) != len(values)):
            return None
        rows = []
        for value in values:
            if value.confidence < 70 or not re.fullmatch(r"\d{1,10}(?:\.\d{1,8})?", value.text):
                return None
            line = sorted(
                (w for w in labels if abs(w.y - value.y) <= value.height * 0.6),
                key=lambda w: w.left,
            )
            if (
                not line
                or abs(line[0].left - left) > margin
                or min(w.confidence for w in line) < 70
            ):
                return None
            if any(b.left - a.left - a.width > name.height for a, b in pairwise(line)):
                return None
            rows.append([" ".join(w.text for w in line), value.text])
            labels = [w for w in labels if w not in line]
        if (
            labels
            or len({row[0].casefold() for row in rows}) != len(rows)
            or any(len(row[0]) > 120 for row in rows)
        ):
            return None
        # Keep the single heading immediately above the headers, without browser chrome.
        above = [w for w in words if 1 < (metric.y - w.y) / name.height < 6]
        heading = ""
        if above:
            y = max(w.y for w in above)
            line = sorted((w for w in above if y - w.y < name.height / 2), key=lambda w: w.left)
            heading = " ".join(w.text for w in line)[:200]
        return {"header": [name.text, metric.text], "rows": rows, "heading": heading}
    return None


def _fill(region):
    """Approximate hue only for blocks with a large uniform interior."""
    rgb = np.median(region, axis=(0, 1))
    if np.mean(np.max(np.abs(region - rgb), axis=2) <= 24) < 0.6 or np.ptp(rgb) < 70:
        return ""
    hue, _, _ = colorsys.rgb_to_hsv(*(rgb / 255))
    # Broad hue families. Keep the measurement alongside the approximate name.
    for end, family in [
        (15, "red"),
        (43, "orange"),
        (70, "yellow"),
        (165, "green"),
        (195, "cyan"),
        (255, "blue"),
        (285, "purple"),
        (345, "magenta"),
        (360, "red"),
    ]:
        if hue * 360 < end:
            return family + " #" + "".join(f"{int(v):02X}" for v in rgb)
    return ""


def diagram_blocks(image, read_words):
    """Read each colored region separately. Spatial order does not establish edges."""
    if image.width * image.height > 4_000_000:
        return []
    pixels = np.asarray(image)
    # Smooth over thin connectors and dark lettering before finding components.
    mask = ndimage.uniform_filter(np.ptp(pixels, axis=2), size=17) > 65
    regions, count = ndimage.label(mask)
    if not 3 <= count <= 1000:
        return []
    boxes = [
        (x.start, y.start, x.stop, y.stop)
        for i, (y, x) in enumerate(ndimage.find_objects(regions), 1)
        if x.stop - x.start >= 60 and y.stop - y.start >= 30 and np.mean(regions[y, x] == i) > 0.75
    ]
    if not 3 <= len(boxes) <= 30:
        return []
    # One sparse OCR pass for the whole image, without colored backgrounds.
    clean = Image.fromarray((pixels.max(axis=2) >= 123).astype(np.uint8) * 255)
    words = read_words(clean)
    blocks = []
    horizontal = image.width >= image.height * 2
    for left, top, right, bottom in sorted(boxes, key=lambda b: b[0] if horizontal else b[1]):
        parts = [
            s
            for x, y, conf, s in words
            if left < x < right and top < y < bottom and conf >= 80 and any(c.isalnum() for c in s)
        ]
        if len(parts) >= 2 and any(c.isalpha() for part in parts for c in part):
            label = " ".join(parts).replace("- ", "-")
            if len(label) <= 160:
                blocks.append((label, _fill(pixels[top:bottom, left:right])))
    return blocks if len(blocks) >= 3 else []
