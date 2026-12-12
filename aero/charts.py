"""Keep a numbered figure and its printed discussion together, within one source."""

import re

from . import bar_charts
from .models import Evidence
from .retrieval import references, tokens

_CHART = re.compile(
    r"\b(?:graph|network|chart|plot|histogram|distribution|elbow method|scatterplot)\b",
    re.IGNORECASE,
)
_PROCESS = re.compile(r"\b(?:framework|workflow|architecture|pipeline|flowchart)\b", re.IGNORECASE)
_FIGURE = re.compile(r"\bfig(?:ure)?\.?\s*(\d+[a-z]?)\b", re.IGNORECASE)
_YEAR = r"\b(?:19|20)\d{2}\b"
_YEAR_RANGE = re.compile(
    rf"(?:\bbetween\s+({_YEAR})\s+and\s+({_YEAR})|({_YEAR})\s*(?:to|through|[-–—])\s*({_YEAR}))",
    re.IGNORECASE,
)


def normalize(question):
    """Keep compact references like Fig.8 out of the part identifier gate."""
    return _FIGURE.sub(r"figure \1", question)


def _discussion(text, number, caption, terms, *, chart):
    """Score short, contiguous passages linked by an explicit in-text reference."""
    for match in _FIGURE.finditer(text):
        if match[1].lower() != number:
            continue
        # A caption is not itself the explanation. Keep the paragraph following it.
        is_caption = text.startswith(caption, match.start())
        if (
            is_caption
            and not chart
            and re.match(r"\s*(?:Table|Fig)\b", text[match.start() + len(caption) :], re.IGNORECASE)
        ):
            continue
        if is_caption:
            start = match.start() + len(caption)
        else:
            # Keep the sentence before the reference too, e.g. a definition of a series.
            boundaries = list(re.finditer(r"(?<=[.!?])\s+(?=[A-Z])", text[: match.start()]))
            start = boundaries[-2].end() if len(boundaries) > 1 else 0
        start = max(start, match.start() - 300)
        end = min(len(text), start + 740)
        other = next(
            (m for m in _FIGURE.finditer(text, match.end()) if chart or m[1].lower() != number),
            None,
        )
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
            yield (overlap + int(not is_caption), not is_caption), passage


def select(config, hits, chunks):
    """Return scoped evidence or a deferred decision for other questions."""
    refs = references(config.question)
    if len(refs) != 1:
        return hits, ""
    kind, number = next(iter(refs))
    if kind != "figure":
        return hits, ""
    terms = set(tokens(normalize(config.question))) - {"figure", "fig", number}
    figures = {}
    for c in chunks:
        caption = " ".join(c.metadata.get("caption", "").split())
        label = _FIGURE.match(caption)
        if not c.asset_id or not label or label[1].lower() != number:
            continue
        key = c.document_id, c.version, c.asset_id
        # An image can have several OCR chunks. Retain the best matching excerpt.
        if key not in figures or len(terms.intersection(tokens(c.text))) > len(
            terms.intersection(tokens(figures[key][0].text))
        ):
            figures[key] = (c, caption)
    if not figures:
        if not any(refs.intersection(references(h.chunk.text)) for h in hits):
            return [], f"No evidence for Figure {number}."
        return hits, ""

    def relevance(item):
        chunk, caption = item
        # A year alone is not a paper identifier.
        words = {word for word in terms if not word.isdigit()}
        title = words.intersection(tokens(chunk.filename))
        # When topics overlap, prefer corroboration from the paper title.
        return len(title.union(words.intersection(tokens(caption)))), len(title)

    ranked = sorted(figures.values(), key=relevance, reverse=True)
    if len(ranked) > 1 and relevance(ranked[0]) == relevance(ranked[1]):
        return [], f"Figure {number} is ambiguous across sources."
    figure, caption = ranked[0]
    data = figure.metadata.get("bar_chart")
    # A framework can mention graph or network as its subject.
    chart = bool(
        data
        or (
            _CHART.search(caption)
            and not _PROCESS.search(caption)
            and not figure.metadata.get("ranking")
        )
    )
    candidates = []
    source_version = (figure.document_id, figure.version)
    for c in chunks:
        if c.modality != "text" or (c.document_id, c.version) != source_version:
            continue
        for score, passage in _discussion(c.text, number, caption, terms, chart=chart):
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

    ranking = figure.metadata.get("ranking")
    labels = figure.metadata.get("diagram_labels")
    if chart:
        text = caption + ("\n\n" + bar_charts.describe(data) if data else "")
    elif ranking and ranking["header"][1].lower() in {t.removesuffix("s") for t in terms}:
        name, metric = ranking["header"]
        text = (
            caption
            + "\n"
            + ranking["heading"]
            + f"\n{name} | {metric}\n"
            + "\n".join(" | ".join(row) for row in ranking["rows"])
        )
    elif labels:
        colors = figure.metadata.get("diagram_colors")
        if (
            config.provider == "ollama_vision"
            and config.vision_enabled
            and colors
            and re.search(r"\b(?:colou?rs?|hues?|fills?)\b", config.question, re.IGNORECASE)
        ):
            labels = [
                f"{label} (approximate fill {color})" if color else label
                for label, color in zip(labels, colors, strict=True)
            ]
        text = caption + "\nBlock labels (unordered):\n" + "\n".join(labels)
    else:
        text = figure.text if figure.text.startswith(caption) else caption + "\n" + figure.text
    visual = evidence(figure, text, "chart" if chart else "figure")
    has_labels = bool(data or (not chart and text != caption))
    selected = [visual]
    if candidates:
        _, source, passage = max(candidates, key=lambda item: item[0])
        discussion = evidence(source, passage, "discussion")
        selected = [visual, discussion] if has_labels else [discussion, visual]
        if labels and not chart:
            # A multi-stage explanation may continue after a page or chunk break.
            missing = terms - set(tokens(passage))
            extra = [
                (len(missing.intersection(tokens(p))), c, p)
                for _, c, p in candidates
                if c.id != source.id
            ]
            if extra:
                gain, continuation, more = max(extra, key=lambda item: item[0])
                if gain:
                    selected.append(evidence(continuation, more, "discussion"))
    if config.vision_enabled:
        return [visual, *[h for h in selected if h is not visual]][: config.top_k], ""
    if not has_labels and not candidates:
        return selected, "No printed explanation or readable figure data."
    return selected[: config.top_k], ""


def check(question, hits):
    """Axis labels alone are not point values. Require the requested coordinates in evidence."""
    text = " ".join(h.chunk.text for h in hits)

    def numbers(value):
        return set(re.findall(r"(?<![\w.])\d+(?:\.\d+)?\b", _FIGURE.sub("", value)))

    for hit in hits:
        # A discussion may include publication or access dates outside the plotted period.
        if hit.chunk.metadata.get("chart_role") in {"chart", "figure"}:
            ranges = _YEAR_RANGE.findall(hit.chunk.metadata.get("caption", ""))
            if len(ranges) == 1:
                start, end = (int(value) for value in ranges[0] if value)
                years = re.findall(rf"\b(?:in|for|during)\s+({_YEAR})", question, re.IGNORECASE)
                if start <= end and any(not start <= int(year) <= end for year in years):
                    return "The requested year is outside the period in the figure caption."
        ranking = hit.chunk.metadata.get("ranking")
        if not ranking:
            continue
        metric = ranking["header"][1].lower()
        if metric not in {term.removesuffix("s") for term in tokens(question)}:
            continue
        rows = ranking["rows"]
        if not hit.chunk.text.endswith("\n".join(" | ".join(row) for row in rows)):
            return "The full set of screenshot rows does not fit in the selected evidence."
        # A count or an ID printed elsewhere cannot establish a cell value.
        requested = re.findall(
            rf"\b{re.escape(metric)}(?: of)?\s+(\d+(?:\.\d+)?)\b", question, re.IGNORECASE
        )
        if set(requested) - {row[1] for row in rows}:
            return "No matching value in the screenshot column."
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
