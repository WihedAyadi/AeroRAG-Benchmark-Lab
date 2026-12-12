"""Ground exact row lookups and count comparisons in the current index snapshot."""

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

from .models import Chunk, Evidence
from .retrieval import references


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
    focused, rest = [], []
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
        else:
            rest.append(hit)
    return focused + rest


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
