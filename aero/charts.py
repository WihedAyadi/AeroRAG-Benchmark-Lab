"""Keep a numbered chart and its printed discussion together, within one source."""

import re

from . import bar_charts
from .models import Evidence
from .retrieval import references, tokens

_CHART = re.compile(
    r"\b(?:graph|network|chart|plot|histogram|distribution|elbow method|scatterplot)\b",
    re.IGNORECASE,
)
_FIGURE = re.compile(r"\bfig(?:ure)?\.?\s*(\d+[a-z]?)\b", re.IGNORECASE)


def normalize(question):
    """Keep compact references like Fig.8 out of the part identifier gate."""
    return _FIGURE.sub(r"figure \1", question)


def _discussion(text, number, caption, terms):
    """Score short, contiguous passages linked by an explicit in-text reference."""
    for match in _FIGURE.finditer(text):
        if match[1].lower() != number:
            continue
        # A caption is not itself the explanation. Keep the paragraph following it.
        is_caption = text.startswith(caption, match.start())
        if is_caption:
            start = match.start() + len(caption)
        else:
            # Keep the sentence before the reference too, e.g. a definition of a series.
            boundaries = list(re.finditer(r"(?<=[.!?])\s+(?=[A-Z])", text[: match.start()]))
            start = boundaries[-2].end() if len(boundaries) > 1 else 0
        start = max(start, match.start() - 300)
        end = min(len(text), start + 740)
        other = _FIGURE.search(text, match.end())
        if other:
            end = min(end, other.start())
        passage = text[start:end].strip()
        if end < len(text) and not passage.endswith((".", "!", "?")):
            # Do not split at the abbreviation in "Fig. 8".
            stops = list(re.finditer(r"(?<=[.!?])\s+(?=[A-Z])", passage))
            if stops:
                passage = passage[: stops[-1].start()]
        if not passage or (not is_caption and match.group() not in passage):
            continue
        overlap = len(terms.intersection(tokens(passage)))
        if overlap:
            yield overlap + int(not is_caption), passage


def select(config, hits, chunks):
    """Return scoped evidence or a deferred decision for non-chart questions."""
    refs = references(config.question)
    if len(refs) != 1:
        return hits, ""
    kind, number = next(iter(refs))
    if kind != "figure":
        return hits, ""
    terms = set(tokens(normalize(config.question))) - {"figure", "fig", number}
    charts = {}
    for c in chunks:
        caption = " ".join(c.metadata.get("caption", "").split())
        label = _FIGURE.match(caption)
        if not c.asset_id or not label or label[1].lower() != number:
            continue
        if not c.metadata.get("bar_chart") and not _CHART.search(caption):
            continue
        charts.setdefault((c.document_id, c.version, c.asset_id), (c, caption))
    if not charts:
        if not any(refs.intersection(references(h.chunk.text)) for h in hits):
            return [], f"No evidence for Figure {number}."
        return hits, ""

    def relevance(item):
        chunk, caption = item
        return len(terms.intersection(tokens(caption + " " + chunk.filename)))

    ranked = sorted(charts.values(), key=relevance, reverse=True)
    if len(ranked) > 1 and relevance(ranked[0]) == relevance(ranked[1]):
        return [], f"Figure {number} is ambiguous across sources."
    chart, caption = ranked[0]
    candidates = []
    for c in chunks:
        if (c.document_id, c.version) != (chart.document_id, chart.version) or c.modality != "text":
            continue
        for score, passage in _discussion(c.text, number, caption, terms):
            candidates.append((score, c, passage))

    existing = {h.chunk.id: h for h in hits}

    def evidence(c, text, role):
        chunk = c.model_copy(
            update={
                "text": text,
                "metadata": {**c.metadata, "chart_number": number, "chart_role": role},
            }
        )
        return (
            existing[c.id].model_copy(update={"chunk": chunk})
            if c.id in existing
            else Evidence(chunk=chunk)
        )

    data = chart.metadata.get("bar_chart")
    visual = evidence(
        chart, caption + ("\n\n" + bar_charts.describe(data) if data else ""), "chart"
    )
    selected = [visual]
    if candidates:
        _, source, passage = max(candidates, key=lambda item: item[0])
        discussion = evidence(source, passage, "discussion")
        selected = [visual, discussion] if data else [discussion, visual]
    if config.mode == "E8" and config.provider in ("openai", "mistral"):
        return [visual, *[h for h in selected if h is not visual]][: config.top_k], ""
    if not data and not candidates:
        return selected, "No printed explanation or readable chart data."
    return selected[: config.top_k], ""


def check(question, hits):
    """Axis labels alone are not point values. Require the requested coordinates in evidence."""
    text = " ".join(h.chunk.text for h in hits)

    def numbers(value):
        return set(re.findall(r"(?<![\w.])\d+(?:\.\d+)?\b", _FIGURE.sub("", value)))

    missing = numbers(question) - numbers(text)
    return "No printed data for the requested value." if missing else ""


def named_rows(question, chunk):
    data = chunk.metadata.get("bar_chart")
    if not data:
        return []
    rows = bar_charts.describe(data).splitlines()
    return [
        line
        for row, line in zip(data["rows"], rows, strict=True)
        if line in chunk.text
        and re.search(rf"(?<!\w){re.escape(row[0])}(?!\w)", question, re.IGNORECASE)
    ]


def unsupported_values(question, answer, hits):
    """Flag decimal values copied from a different category in a direct series lookup."""
    if not re.search(r"\b(?:values?|scores?|accuracy|series)\b", question, re.IGNORECASE):
        return False
    if re.search(r"\b(?:difference|average|sum|percent|ratio|compare)\b", question, re.IGNORECASE):
        return False
    rows = [line for h in hits for line in named_rows(question, h.chunk)]
    if not rows:
        return False

    def decimals(text):
        return {v.rstrip("0").rstrip(".") for v in re.findall(r"(?<![\w.])\d+\.\d+\b", text)}

    return bool(decimals(answer) - decimals(" ".join(rows)))


def excerpt(question, hits):
    """Quote a whole legend explanation or the named series, keeping the chart accessible."""
    lines = []
    for hit in hits:
        c = hit.chunk
        text = c.text
        matching = named_rows(question, c)
        if matching:
            text = "\n".join(matching)
        page = f", p. {c.page}" if c.page else ""
        lines.append(f"“{text}” [{c.id}] ({c.filename}{page})")
    return "\n".join(lines)
