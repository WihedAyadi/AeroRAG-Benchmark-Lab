"""Ground exact row lookups and count comparisons in the current index snapshot."""

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

from .models import Chunk, Evidence
from .retrieval import references, tokens


def _key(value):
    return " ".join(unicodedata.normalize("NFKC", value or "").casefold().split())


def _subset(chunk, rows):
    # Never expose unrelated rows through the metadata of a filtered citation.
    header = chunk.text.splitlines()[0]
    lines = [" | ".join(cell or "" for cell in row) for row in rows]
    return chunk.model_copy(
        update={
            "text": "\n".join([header, *lines]),
            "metadata": {**chunk.metadata, "rows": rows},
        }
    )


def focus_rows(question, hits):
    """Prefer intact rows for explicit keys such as 'AB 15' or '32,105'."""
    refs = references(question)
    if not refs:
        return hits
    query = _key(question)
    focused, grids, rest = [], [], []
    terms = set(tokens(question)) - {"table", *(number for _, number in refs)}
    for hit in hits:
        c = hit.chunk
        if ("table", c.metadata.get("table_number")) not in refs:
            rest.append(hit)
            continue
        rows = []
        for row in c.metadata["rows"]:
            key = _key(row[0])
            if (
                len(key) >= 3
                and any(ch.isdigit() for ch in key)
                and re.search(rf"(?<![\w-]){re.escape(key)}(?![\w-])", query)
            ):
                rows.append(row)
        if rows:
            focused.append(hit.model_copy(update={"chunk": _subset(c, rows)}))
        elif len(terms.intersection(tokens(c.text))) >= 2:
            # Keep matching tables ahead of prose that merely mentions their
            # number. Preserve rank across papers, including cross-paper queries.
            grids.append(hit)
        else:
            rest.append(hit)
    return focused + grids + rest


def _variant_note(grid, hits):
    """A caption may name a contrast that only the discussion assigns to rows."""
    caption = grid.metadata.get("caption", "")
    if not re.search(r"\bwith and without\b", caption, re.IGNORECASE):
        return []
    values = {
        cell
        for row in grid.metadata["rows"]
        for cell in row[1:]
        if cell and re.fullmatch(r"\d+(?:\.\d+)?", cell)
    }
    number = re.escape(grid.metadata["table_number"])
    for hit in hits:
        c = hit.chunk
        if c.modality != "text" or (c.document_id, c.version, c.page) != (
            grid.document_id,
            grid.version,
            grid.page,
        ):
            continue
        for match in re.finditer(rf"\bTable\s+{number}\b", c.text, re.IGNORECASE):
            if c.text.startswith(caption, match.start()):
                continue
            text = c.text[match.start() : match.start() + 601].partition("\n")[0]
            stops = list(re.finditer(r"[.!?](?=\s|$)", text))
            for stop in stops[:2]:
                note = text[: stop.end()]
                if references(note) != {("table", number)}:
                    break
                if "without" in tokens(note) and len(values.intersection(tokens(note))) >= 2:
                    return [hit.model_copy(update={"chunk": c.model_copy(update={"text": note})})]
    return []


def compact_grids(question, hits):
    """Propose concise grid evidence for direct, numbered table lookups."""
    refs = references(question)
    if len(refs) != 1 or not re.search(r"\b(?:what|which|how many)\b", question, re.IGNORECASE):
        return []
    kind, number = next(iter(refs))
    if kind != "table" or not hits or hits[0].chunk.metadata.get("table_number") != number:
        return []
    terms = set(tokens(question)) - {"table", number}
    selected = []
    for hit in hits:
        c = hit.chunk
        if c.metadata.get("table_number") != number:
            continue
        if len(terms.intersection(tokens(c.text))) < 3:
            continue
        # Long method lists can lose the requested row during byte clipping.
        # Only isolate an exact acronym key from a simple grid without spans.
        rows = c.metadata["rows"]
        if len(c.text) > 1000 and all(c.metadata.get("header", [])) and all(row[0] for row in rows):
            keys = [row for row in rows if _key(row[0]) in terms]
            if len(keys) == 1 and re.fullmatch(r"[A-Z]+(?:-[A-Z]+)+", keys[0][0]):
                hit = hit.model_copy(update={"chunk": _subset(c, keys)})
        selected.append(hit)
    if not selected or selected[0].chunk.id != hits[0].chunk.id:
        return []
    if len(selected) == 1:
        selected.extend(_variant_note(selected[0].chunk, hits))
    elif paired_grids(question, selected):
        selected = _scope_lookups(question, selected)
    return selected


def paired_grids(question, hits):
    """Identify an ordered pair of independent grid lookups."""
    return (
        len(hits) == 2
        and hits[0].chunk.document_id != hits[1].chunk.document_id
        and all(h.chunk.modality == "table" and h.chunk.metadata.get("table_number") for h in hits)
        and bool(re.search(r"\brespectively\b", question, re.IGNORECASE))
    )


def _scope_lookups(question, hits):
    """Bind explicit 'for X and for Y' clauses to independently named table rows."""
    parts = re.fullmatch(
        r"(.+?\bfor\s+)(.+?)\s+and\s+for\s+(.+?),?\s+respectively[?.]?\s*",
        question,
        re.IGNORECASE,
    )
    if not parts:
        return hits
    labels = [
        {
            word
            for row in h.chunk.metadata["rows"]
            for cell in row[:2]
            for word in tokens(cell or "")
        }
        for h in hits
    ]
    ordered = []
    for clause in parts.group(2, 3):
        names = {t for t in tokens(clause) if len(t) >= 3 and not t.isdigit()}
        matches = [i for i in range(2) if names & (labels[i] - labels[1 - i])]
        if len(matches) != 1:
            return hits
        ordered.append(hits[matches[0]].model_copy(update={"subquestion": parts[1] + clause + "?"}))
    return ordered if ordered[0].chunk.id != ordered[1].chunk.id else hits


def missing_field(question, hits):
    """A different cutoff or an average cannot establish a requested table value."""
    refs = references(question)
    if len(refs) != 1 or next(iter(refs))[0] != "table":
        return ""

    def fields(text):
        # Keep the metric and cutoff together even if PDF spacing varies.
        return {
            re.sub(r"\s+", "", term.casefold())
            for term in re.findall(r"\b(?:[a-z][a-z0-9]*\s*@\s*\d+|median)\b", text, re.IGNORECASE)
        }

    requested = fields(question)
    if re.search(r"\b(?:calculate|compute|derive)\b", question, re.IGNORECASE):
        requested.discard("median")
    if not requested:
        return ""
    # A table can span several chunks. Do not combine different documents
    # or let a discarded row in the original metadata establish a field.
    grids = defaultdict(set)
    for hit in hits:
        chunk = hit.chunk
        if ("table", chunk.metadata.get("table_number")) in refs:
            key = chunk.document_id, chunk.version, chunk.page, tuple(chunk.bbox or ())
            grids[key].update(fields(chunk.text))
    if grids and not any(requested <= found for found in grids.values()):
        return "No matching table evidence for " + ", ".join(sorted(requested)) + "."
    return ""


@dataclass
class Comparison:
    answer: str
    hits: list[Evidence]
    reason: str


def compare_counts(question: str, chunks: list[Chunk]) -> Comparison | None:
    """Only subtract two unambiguous integer counts from one numbered table."""
    query = _key(question)
    if (
        not re.search(r"\bdifference\b", query)
        or not re.search(r"\b(counts?|more|fewer|how many)\b", query)
        or re.search(r"\b(percent\w*|ratio|relative)\b|%", query)
    ):
        return None
    refs = references(query)
    labels = re.findall(r'[“"]([^”"\n]+)[”"]', query)
    if not labels:
        # Also accept simple alternatives such as "oak or maple" without quotes.
        pairs = re.findall(r"\b([\w-]+)\s+(?:or|vs\.?|versus)\s+([\w-]+)\b", query)
        if len(pairs) == 1:
            labels = list(pairs[0])
    if len(refs) != 1 or len(labels) != 2 or labels[0] == labels[1]:
        return None
    kind, number = next(iter(refs))
    if kind != "table":
        return None
    groups = defaultdict(list)
    for chunk in chunks:
        if chunk.metadata.get("table_number") == number:
            groups[chunk.document_id, chunk.page, tuple(chunk.bbox or ())].append(chunk)
    if not groups:
        return None
    matches = []
    for group in groups.values():
        header = [_key(cell) for cell in group[0].metadata["header"]]
        if header.count("count") != 1:
            continue
        measure = header.index("count")
        for col, field in enumerate(header):
            if col == measure or (
                col != 0 and not re.search(r"\b(label|name|category|type)$", field)
            ):
                continue
            pairs = [[], []]
            for chunk in group:
                for row in chunk.metadata["rows"]:
                    key = _key(row[col])
                    if key in labels:
                        pairs[labels.index(key)].append((chunk, row))
            if all(pairs):
                matches.append((col, measure, pairs))
    if len(matches) != 1 or any(len(p) != 1 for p in matches[0][2]):
        return Comparison("", [], "Cannot identify two unique rows in a single count column.")
    col, measure, pairs = matches[0]
    by_chunk = {}
    values = []
    for pair in pairs:
        chunk, row = pair[0]
        raw = row[measure].strip()
        if not re.fullmatch(r"(?:[0-9]{1,18}|[0-9]{1,3}(?:,[0-9]{3}){1,5})", raw):
            return Comparison("", [], "Both counts must be unambiguous whole numbers.")
        by_chunk.setdefault(chunk.id, (chunk, []))[1].append(row)
        values.append((int(raw.replace(",", "")), row[col], chunk.id))
    hits = [Evidence(chunk=_subset(c, rows)) for c, rows in by_chunk.values()]
    (high, a, aid), (low, b, bid) = sorted(values, reverse=True)
    if high == low:
        answer = (
            f"“{a}” [{aid}] and “{b}” [{bid}] have equal counts of {high:,}. The difference is 0."
        )
    else:
        answer = (
            f"“{a}” has the higher count, with {high:,} [{aid}] versus {low:,} for “{b}” [{bid}]. "
            f"The difference is {high:,} − {low:,} = {high - low:,}."
        )
    return Comparison(answer, hits, "Exact row labels and integer counts from the same table.")
