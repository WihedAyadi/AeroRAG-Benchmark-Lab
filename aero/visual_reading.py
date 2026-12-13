"""On-demand observations on the selected figure, independent of the search index."""

import re

from PIL import Image

from . import figure_types, line_charts
from .plot_readers import bar_answer, bars


def read(chunk, assets, review=None):
    if assets is None or not chunk.asset_id:
        return None
    path = assets / chunk.asset_id
    if path.is_symlink() or not path.is_file():
        return None
    try:
        g = figure_types._geometry(assets, chunk)
        kind = review.label if review else figure_types.classify(chunk, g, path)[0]
        if kind == "Bar chart" and (data := chunk.metadata.get("bar_chart")):
            return {
                "kind": kind,
                "method": "Printed labels checked against relative bar heights.",
                "header": ["Category", *data["series"]],
                "rows": data["rows"],
            }
        if not g or kind not in {"Bar chart", "Line chart"}:
            return None
        with Image.open(path) as image:
            if image.size != tuple(g["size"]) or image.width * image.height > 10000000:
                return None
            reader = {"Bar chart": bars, "Line chart": line_charts.grid}[kind]
            result = reader(image.convert("RGB"), g)
        if result:
            return dict(kind=kind, **result)
    except (OSError, ValueError, RuntimeError):
        # A missing optional reader or retired asset must not invalidate text retrieval.
        return None
    return None


def lookup(question, hits, assets, reviews, budget):
    """Answer only supported questions on an already disambiguated numbered figure."""
    if not re.search(
        r"\b(?:bars?|tallest|shortest|highest|lowest|series|values?|scores?|counts?|trend|change|increase|decrease|difference|decline|how many|estimate|interpolate|\d{4})\b",
        question,
        re.IGNORECASE,
    ):
        return None
    figures = [h for h in hits if h.chunk.asset_id and h.chunk.metadata.get("chart_number")]
    if len(figures) != 1:
        return None
    hit = figures[0]
    c = hit.chunk
    data = read(c, assets, reviews.get(c.id))
    if not data:
        return None
    handler = {"Bar chart": bar_answer, "Line chart": line_charts.line_answer}[data["kind"]]
    result = handler(question, data)
    if not result:
        return None
    value, support = result
    text = "\n".join((c.metadata.get("caption", ""), data["method"], support))
    if len(text) > budget:
        return None
    evidence = hit.model_copy(update={"chunk": c.model_copy(update={"text": text})})
    return f"{value} [{c.id}]", [evidence]
