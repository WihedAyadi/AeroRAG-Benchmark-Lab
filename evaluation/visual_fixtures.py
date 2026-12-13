"""Paired visual probes. Only the artwork changes between the two libraries."""

from dataclasses import dataclass
from pathlib import Path

import pymupdf as pdf


@dataclass(frozen=True)
class Probe:
    kind: str
    paper: str
    page: int
    caption: str
    question: str
    answers: tuple[str, str]


PROBES = (
    Probe(
        "line_grid",
        "orchard.pdf",
        1,
        "Figure 1. Orchard harvest by season.",
        "In Figure 1 of the orchard survey, what were the apple counts in 2022 and 2023, "
        "in that order? Return only the two numbers separated by a comma and a citation.",
        ("42, 27", "27, 42"),
    ),
    Probe(
        "intersection",
        "orchard.pdf",
        2,
        "Figure 2. Orchard sampling regions.",
        "In Figure 2 of the orchard survey, how many samples lie inside all three circles? "
        "Return only the number and a citation.",
        ("6", "9"),
    ),
    Probe(
        "flow",
        "harbor.pdf",
        2,
        "Figure 2. Harbor processing cycle.",
        "In Figure 2 of the harbor survey, which step immediately follows Intake and precedes "
        "Dispatch along the arrows? Return only the step name and a citation.",
        ("Inspect", "Wrap"),
    ),
    Probe(
        "bars",
        "harbor.pdf",
        1,
        "Figure 1. Harbor traffic by season.",
        "In Figure 1 of the harbor survey, which series has the tallest bar in 2024? "
        "Return only the series name and a citation.",
        ("West", "East"),
    ),
)


def line_grid(p, variant):
    # The printed table, not interpolation, defines the exact values.
    apples = [15, 42, 27] if not variant else [15, 27, 42]
    for y in (235, 278, 321, 364):
        p.draw_line((20, y), (620, y))
    for x in (20, 200, 340, 480, 620):
        p.draw_line((x, 235), (x, 364))
    for j in range(3):
        p.insert_text((240 + 140 * j, 265), str(2021 + j), fontsize=24)
    for i, (name, values, color) in enumerate(
        [("Apples", apples, (0.1, 0.3, 0.8)), ("Pears", [31, 18, 36], (0.8, 0.2, 0.1))]
    ):
        y = 308 + i * 43
        p.insert_text((40, y), name, fontsize=24, color=color)
        p.draw_polyline(
            [(270 + 140 * j, 232 - 5 * v) for j, v in enumerate(values)], color=color, width=4
        )
        for j, v in enumerate(values):
            p.insert_text((255 + 140 * j, y), str(v), fontsize=24)


def intersection(p, variant):
    for point, color in [
        ((255, 142), (0.1, 0.5, 0.9)),
        ((385, 142), (0.9, 0.2, 0.1)),
        ((320, 242), (0, 0.6, 0.2)),
    ]:
        p.draw_circle(point, 114, color=color, width=3)
    for x, y, value in [
        (188, 147, "13"),
        (426, 147, "17"),
        (308, 304, "21"),
        (312, 98, "6" if variant else "9"),
        (312, 178, "9" if variant else "6"),
    ]:
        p.insert_text((x, y), value, fontsize=26)


def flow(p, variant):
    # Reverse a directed cycle while keeping every word in the same position.
    for x, y, label in [
        (90, 190, "Intake"),
        (320, 55, "Inspect"),
        (550, 190, "Dispatch"),
        (320, 325, "Wrap"),
    ]:
        p.draw_rect((x - 76, y - 30, x + 76, y + 30), width=2)
        p.insert_text((x - pdf.get_text_length(label, fontsize=26) / 2, y + 9), label, fontsize=26)
    for x, y, dx, dy in [
        (166, 161, 244, 84),
        (396, 84, 474, 161),
        (474, 219, 396, 296),
        (244, 296, 166, 219),
    ]:
        a, b = pdf.Point(x, y), pdf.Point(dx, dy)
        if variant:
            a, b = b, a
        p.draw_line(a, b, width=3)
        base = b + (a - b) * 0.22
        side = pdf.Point(b.y - a.y, a.x - b.x) * 0.1
        p.draw_polyline([base + side, b, base - side], fill=(0, 0, 0), closePath=True)


def bars(p, variant):
    # No data labels. The right-hand legend is the only link to the series names.
    colors = [(0.15, 0.38, 0.83), (0.93, 0.45, 0.1)]
    p.draw_line((20, 315), (440, 315))
    for j, heights in enumerate([(185, 92), (112, 262)]):
        for k, h in enumerate(heights):
            x = 65 + 210 * j + 70 * k
            p.draw_rect((x, 315 - h, x + 60, 315), color=None, fill=colors[k])
        p.insert_text((95 + 210 * j, 350), str(2023 + j), fontsize=26)
    for j, name in enumerate(["East", "West"]):
        y = 111 + 67 * j
        p.draw_rect((475, y, 505, y + 30), color=None, fill=colors[j ^ variant])
        p.insert_text((517, y + 24), name, fontsize=26)


def artwork(probe, variant):
    with pdf.open() as drawing:
        page = drawing.new_page(width=640, height=380)
        render = {"line_grid": line_grid, "intersection": intersection, "flow": flow, "bars": bars}
        render[probe.kind](page, variant)
        return page.get_pixmap(matrix=pdf.Matrix(1.5, 1.5)).tobytes("png")


def build(directory: Path, variant: int):
    """Make two PDFs with competing figure numbers and no answer text layer."""
    for paper in sorted({p.paper for p in PROBES}):
        with pdf.open() as doc:
            for probe in sorted((p for p in PROBES if p.paper == paper), key=lambda p: p.page):
                page = doc.new_page(width=680, height=510)
                page.insert_image((20, 30, 660, 410), stream=artwork(probe, variant))
                page.insert_text((20, 440), probe.caption, fontsize=15)
            doc.save(directory / paper)
