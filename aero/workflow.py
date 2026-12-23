"""Bounded retrieval loop and evidence-only local quotation mode."""

import re
from collections import Counter
from itertools import pairwise
from time import perf_counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from . import charts, llama_cpp, ollama, providers, tables, visual_reading
from .budget import BudgetError
from .embedding import encode
from .models import Evidence, QueryConfig, QueryResult
from .retrieval import count_span, references, tokens


def ms(t):
    return (perf_counter() - t) * 1000


def codes(terms):
    return {t for t in terms if re.search(r"\d", t) and re.search("[a-z]", t)}


_MEDIA = {"image", "diagram", "photo", "picture", "scan", "drawing", "figure"}
_DISPLAY = {"appears", "appear", "shown", "printed", "depicted", "visible", "displayed"}


# Cosine similarity places antonyms and different senses close together.
# For these actions require positive evidence of the requested kind.
_ACTIONS = (
    {"lower", "reduce", "dampen", "limit", "decrease", "muffle", "attenuate", "minimize"},
    {"raise", "increase", "amplify", "boost", "maximize"},
    {"touch", "feel", "handle"},
    {"hear", "listen"},
    {"view", "see", "watch", "observe"},
)


def _action_supported(terms, words):
    actions = {t.removesuffix("s") for t in terms}
    evidence = {t.removesuffix("s") for t in words}
    return all(actions.isdisjoint(group) or not evidence.isdisjoint(group) for group in _ACTIONS)


def _visual_support(terms, hits):
    # Require the subject and requested field together in one real visual.
    # A filename or a mention in an unrelated paragraph cannot supply either.
    required = terms - _MEDIA - _DISPLAY
    matches = [
        h
        for h in hits
        if h.chunk.asset_id
        and h.chunk.modality in ("image", "scan")
        and h.chunk.metadata.get("text_source") in ("ocr", "native")
        and required.issubset(tokens(h.chunk.text))
    ]
    if len(required) >= 2 and len(matches) == 1:
        return matches, "All subject and field terms matched one visual's text."
    return [], "No unique visual contains the requested subject and field."


def _sentence_support(question, terms, hits):
    """Check a weak action match against the actual text available to the reader."""
    ordered = list(dict.fromkeys(tokens(question)))
    candidates = []
    for hit in hits:
        if hit.chunk.modality != "text":
            continue
        for part in re.split(r"(?<=[.!?])\s+|\n", hit.chunk.text):
            part = part.strip()
            if (
                not part
                or len(part) > 750
                or re.search(r"\b(?:not|never|no)\b", part, re.IGNORECASE)
            ):
                continue
            words = set(tokens(part))
            shared = terms & words
            if len(shared) < 2 or len(shared) < 0.25 * len(terms):
                continue
            if not _action_supported(terms, words):
                continue
            anchors = " ".join(t for t in ordered if t in shared)
            candidates.append((hit, part, anchors))
            if len(candidates) > 16:
                return None  # Ambiguous. Bound the extra CPU work per query.
    if not candidates:
        return None

    # Compare the complete sentence to just the common words. A sentence
    # should add evidence beyond repeating the topic. Do not pool across hits.
    texts = [text for _, part, anchors in candidates for text in (part, anchors)]
    vectors = encode([question, *texts])
    scores = (vectors[1:] @ vectors[0]).reshape(-1, 2)
    matches = []
    for (hit, part, _), (score, topic) in zip(candidates, scores, strict=True):
        if score >= 0.60 and score - topic >= 0.05:
            chunk = hit.chunk.model_copy(update={"text": part})
            reason = f"Matched one sentence (similarity {score:.2f}, shared terms {topic:.2f})."
            matches.append((hit.model_copy(update={"chunk": chunk}), reason))
    return matches[0] if len(matches) == 1 else None


def assess(question: str, hits: list[Evidence], *, refine=False) -> tuple[list[Evidence], str]:
    """Return selected evidence and decision reason, preserving hard checks before refinement."""
    terms = set(tokens(question))
    body = set(tokens(" ".join(h.chunk.text for h in hits)))
    missing = codes(terms) - body
    if missing:
        return [], "Missing identifier: " + ", ".join(sorted(missing))
    # A matching row key alone cannot establish that a requested column exists.
    attribute = re.search(
        r"\b(?:what|which)\s+(?:is\s+)?(?:the\s+)?(.+?)\s+(?:of|for)\b", question, re.IGNORECASE
    )
    if attribute and codes(terms):
        fields = set(tokens(attribute[1])) - codes(terms)
        keyed = [h.chunk for h in hits if codes(terms) & set(tokens(h.chunk.text))]
        if refine and len(fields) >= 2 and fields.isdisjoint(body):
            return [], "No evidence for the requested attribute."
        if (
            fields
            and keyed
            and all(c.modality == "table" for c in keyed)
            and fields.isdisjoint(set(tokens(" ".join(c.text for c in keyed))))
        ):
            return [], "Requested attribute missing from matching table."
    actor = re.match(r"who\s+(\w+(?:ed|s))\b", question, re.IGNORECASE)
    if (
        actor
        and actor[1].lower() not in body
        and actor[1].lower() not in ("is", "was", "has", "does")
    ):
        return [], "No evidence identifies the actor for this action."
    if any(
        charts.named_rows(question, h.chunk) for h in hits if h.chunk.metadata.get("chart_number")
    ):
        return hits, "Matched an exact chart number and a labeled category."
    matched = len(terms & body)
    ratio = matched / max(1, len(terms))
    similarity = max((e.scores.get("dense", 0) for e in hits), default=0)
    # Conservative literal gate, with an alternate path for semantic paraphrases.
    literal = ratio >= 0.55
    enough = literal or (matched >= 1 and similarity >= 0.55 and ratio >= 0.25)
    if refine and not references(question):
        # During retries the dense score belongs to the rewritten query. It
        # must not override checks on the action in the original question.
        if terms & _MEDIA and not literal and (terms & _DISPLAY or not enough):
            return _visual_support(terms, hits)
        if (
            not terms & _MEDIA
            and re.match(r"what\s+(?!is\b|was\b|does\b|has\b)\w+(?<!s)s\b", question, re.IGNORECASE)
            and not re.search(r"\d|\b(?:not|never|no)\b", question, re.IGNORECASE)
            and (not literal or not _action_supported(terms, body) or body & {"no", "never", "not"})
        ):
            support = _sentence_support(question, terms, hits)
            if support:
                hit, reason = support
                return [hit], reason
            return [], "No single sentence clearly supports the requested action."
    return (
        hits if enough else [],
        f"{matched}/{len(terms)} question terms found, best dense similarity {similarity:.2f}",
    )


def rewrite(question, hits, round_number):
    terms = tokens(question)
    links = []
    for hit in hits[:2]:
        links.extend(sorted(codes(tokens(hit.chunk.text)) - set(terms))[:3])
    if round_number == 1:
        extra = links or [t[:-1] for t in terms if len(t) > 4 and t.endswith("s")]
        return " ".join(dict.fromkeys(terms + extra))[:1500] or question
    return " ".join(sorted(codes(terms)) + sorted(terms, key=len, reverse=True)[:4]) or question


def _complementary_text(question, hits):
    """Protect a distinct detail from being crowded out by repeated topic words."""
    if (
        len(hits) < 3
        or re.match(r"how many\b", question, re.IGNORECASE)
        or any(h.chunk.modality != "text" for h in hits)
        or len({(h.chunk.document_id, h.chunk.version) for h in hits}) != 1
        or references(question)
    ):
        return hits
    missing = set(tokens(question)) - set(tokens(hits[0].chunk.text))
    extra = sorted(hits[1:], key=lambda h: -len(missing.intersection(tokens(h.chunk.text))))
    return [hits[0], *extra]


def context(hits, budget):
    selected = []
    for hit in hits:
        if budget <= 0:
            break
        if len(hit.chunk.text) > budget:
            chunk = hit.chunk.model_copy(update={"text": hit.chunk.text[:budget]})
            hit = hit.model_copy(update={"chunk": chunk})
        selected.append(hit)
        budget -= len(hit.chunk.text)
    return selected


class State(TypedDict):
    query: str
    hits: list[Evidence]
    attempts: list[dict]
    timings: dict[str, float]
    sufficient: bool


def search(state, *, index, config, stop=None):
    if stop:
        stop.check()
    started = perf_counter()
    query = state["query"]
    hits, stages = index.search(config.model_copy(update={"question": query}))
    required_parts = {h.subquestion for h in hits if h.subquestion}
    unavailable = ""
    if config.mode in ("E7", "E8"):
        hits, unavailable = charts.select(config, hits, index.chunks)
        hits = tables.focus_rows(config.question, hits)
        if sum(len(h.chunk.text) for h in hits) > config.context_chars:
            hits = _complementary_text(config.question, hits)
    if config.uses_local_llm and config.mode in ("E7", "E8"):
        grids = [] if config.vision_enabled else tables.compact_grids(config.question, hits)
        if grids and assess(config.question, grids, refine=True)[0]:
            hits = grids
            required_parts.update(h.subquestion for h in grids if h.subquestion)
        hits = ollama.focus(
            config.question, hits, config.context_chars, vision=config.vision_enabled
        )
    else:
        hits = context(hits, config.context_chars)
    if config.uses_local_llm:
        hits = ollama.fit(config.question, hits)
    if required_parts and not required_parts.issubset(h.subquestion for h in hits):
        unavailable = "Not enough context for both parts of the question."
    duration = ms(started)
    timings = state["timings"].copy()
    for key, value in stages.items():
        timings[key] = timings.get(key, 0) + value
    timings.setdefault("first_search_ms", duration)
    timings["search_ms"] = timings.get("search_ms", 0) + duration
    decision_start = perf_counter()
    chart = hits and hits[0].chunk.metadata.get("chart_number")
    # The exact figure can be informative even if OCR found no matching words.
    # Only allow this when the model will actually receive that image.
    pixels = bool(config.vision_enabled and chart and hits[0].chunk.asset_id)
    structured = (
        pixels
        and config.uses_local_llm
        and (hits[0].chunk.metadata.get("ranking") or hits[0].chunk.metadata.get("bar_chart"))
    )
    if chart and not unavailable and (not pixels or structured):
        unavailable = charts.check(config.question, hits)
    question = charts.normalize(config.question) if chart else config.question
    if not unavailable and config.mode in ("E7", "E8"):
        unavailable = tables.missing_field(config.question, hits)
    if unavailable:
        ok, reason = False, unavailable
    elif pixels and config.provider == "ollama_vision":
        ok, reason = True, "Matched the requested figure for local visual inspection."
    else:
        selected, reason = assess(
            question,
            hits,
            refine=not chart and config.mode in ("E7", "E8"),
        )
        ok = bool(selected)
        if ok:
            hits = selected
    attempts = state["attempts"]
    retry = (
        not unavailable
        and not ok
        and config.mode in ("E7", "E8")
        and len(attempts) < config.retry_limit
    )
    revised = rewrite(config.question, hits, len(attempts) + 1) if retry else query
    decision = "accept" if ok else ("retry" if retry else "abstain")
    log = {
        "query": query,
        "decision": decision,
        "reason": reason,
        "ms": duration,
        "chunk_ids": [e.chunk.id for e in hits],
    }
    timings["correction_ms"] = timings.get("correction_ms", 0) + ms(decision_start)
    return State(
        query=revised, hits=hits, attempts=attempts + [log], timings=timings, sufficient=ok
    )


def _step(state: State, config):
    return search(state, **config["configurable"]["inputs"])


def _route(state):
    return "search" if state["attempts"][-1]["decision"] == "retry" else END


_graph = StateGraph(State)
_graph.add_node("search", _step)
_graph.add_edge(START, "search")
_graph.add_conditional_edges("search", _route)
workflow = _graph.compile()


def _nearby_settings(question, text, line):
    """Keep requested settings together before matching other experiments."""
    phrases = set(pairwise(tokens(question))) - set(pairwise(tokens(line)))
    start = text.find(line)
    if start < 0 or not phrases:
        return None
    paragraph = text[start : start + 751].partition("\n")[0]
    for stop in re.finditer(r"[.!?](?=\s|$)", paragraph):
        if stop.end() <= len(line) or stop.end() > 750:
            continue
        excerpt = paragraph[: stop.end()]
        tail = excerpt[len(line) :]
        if codes(tokens(tail)) - codes(tokens(line)):
            break
        if phrases.intersection(pairwise(tokens(tail))) and re.search(r"\d", tail):
            return excerpt
    return None


def snippets(question, hits, *, numbered=True):
    """Extract directly matching sentences or table rows. Include complementary sources."""
    if hits and hits[0].chunk.metadata.get("chart_number"):
        return charts.excerpt(question, hits)
    # Give each independent question its own quotation and citation.
    clauses = [h for h in hits if h.subquestion]
    if len(clauses) == 2:
        return "\n".join(snippets(h.subquestion, [h]) for h in clauses)
    if numbered and hits and re.match(r"how many\b", question, re.IGNORECASE):
        first = hits[0].chunk
        span = count_span(question, first.text, 500)
        if span and first.modality == "text":
            start, end = span
            hits = [
                hits[0].model_copy(
                    update={"chunk": first.model_copy(update={"text": first.text[start:end]})}
                )
            ]
    terms = set(tokens(question))
    refs = references(question) if numbered else set()
    candidates = []
    for hit in hits:
        chunk = hit.chunk
        text = chunk.text
        if ("table", chunk.metadata.get("table_number")) in refs and len(text) <= 1000:
            # Keep secondary headers and continuation rows with their parent.
            parts = [text]
        elif chunk.modality == "table":
            lines = text.splitlines()
            parts = [lines[0] + "\n" + line for line in lines[1:]] or lines
        elif chunk.asset_id and len(text) <= 750:
            parts = [text]
        else:
            # Keep short self-contained paragraphs together. Their first sentence
            # often carries the revision, with the actual value in the next one.
            parts = []
            for paragraph in text.splitlines():
                if len(paragraph) <= 240:
                    parts.append(paragraph)
                else:
                    parts.extend(re.split(r"(?<=[.!?])\s+", paragraph))
        for part in parts:
            if not part.strip():
                continue
            words = set(tokens(part))
            overlap = terms & words
            score = len(overlap) + 2 * len(codes(overlap))
            candidates.append((score, overlap, chunk, part.strip()))
    if not candidates:
        return ""
    candidates.sort(key=lambda x: -x[0])
    if (
        numbered
        and not refs
        and len(hits) > 1
        and all(
            h.chunk.modality == "text" and h.chunk.document_id == hits[0].chunk.document_id
            for h in hits
        )
    ):
        # For a single paper, repeated title words are weak signals for a specific detail.
        freq = Counter(word for _, words, _, _ in candidates for word in words)
        candidates.sort(
            key=lambda x: (
                -sum(1 / freq[t] for t in sorted(x[1])) - 2 * len(codes(x[1]))
                if len(x[1]) >= 2 or codes(x[1])
                else 0
            )
        )
    selected = [candidates[0]]
    _, covered, first, line = selected[0]
    linked = codes(tokens(line))
    extended = None
    if numbered and not refs and first.modality == "text" and linked & terms:
        extended = _nearby_settings(question, first.text, line)
        if extended:
            selected = [(selected[0][0], terms & set(tokens(extended)), first, extended)]
    variants = False
    for item in () if extended else candidates[1:]:
        score, matched, chunk, part = item
        if chunk.document_id == first.document_id or not matched:
            continue
        shared = linked & codes(tokens(part))
        if ("table", first.metadata.get("table_number")) in refs and matched != covered:
            # A shared number plus a generic header word can match another
            # paper. A new row label alone can still identify a second table.
            extra = matched - covered
            if len(extra) < 2 and not (
                ("table", chunk.metadata.get("table_number")) in refs
                and any(
                    extra.intersection(tokens(row.partition("|")[0]))
                    for row in part.splitlines()[1:]
                )
            ):
                continue
        # Parallel statements in distinct sources can disagree. Preserve both.
        revision = r"\b(?:rev(?:ision)?\.?|version)\s+([a-z0-9.-]+)"
        first_rev = re.search(revision, line, re.IGNORECASE)
        other_rev = re.search(revision, part, re.IGNORECASE)
        different_revisions = first_rev and other_rev and first_rev[1] != other_rev[1]
        variants = (
            (matched == covered or different_revisions)
            and len(matched & covered) >= 2
            and part != line
        )
        if variants or (matched - covered and (shared or len(matched) >= 2)):
            selected.append(item)
            break
    lines = []
    if variants:
        lines.append("Multiple sources match. Check for conflicting versions.")
    for _, _, chunk, part in selected:
        where = chunk.filename
        if chunk.page:
            where += f", p. {chunk.page}"
        if chunk.metadata.get("table_number"):
            where += f" / Table {chunk.metadata['table_number']}"
        elif chunk.section:
            where += " / " + chunk.section[:100]
        limit = 1000 if ("table", chunk.metadata.get("table_number")) in refs else 750
        quote = part[:limit] + ("…" if len(part) > limit else "")
        lines.append(f"“{quote}” [{chunk.id}] ({where})")
    return "\n".join(lines)


def citations(answer, evidence):
    refs = list(dict.fromkeys(re.findall(r"\[([^\[\]\n]+)\]", answer)))
    valid = {e.chunk.id for e in evidence}
    return [ref for ref in refs if ref in valid], bool(refs) and set(refs) <= valid


def answer(
    index, version, config: QueryConfig, assets, emit, accepted=None, stop=None, *, reviews=None
):
    started = accepted if accepted is not None else perf_counter()
    local = config.provider == "local"
    data = {
        "model": "local/extractive-v2" if local else config.provider,
        "estimated_usd": 0 if local else None,
    }
    hits, attempts, times = [], [], {}
    comparison = None
    if config.mode in ("E7", "E8"):
        comparison = tables.compare_counts(config.question, index.chunks)
    if comparison:
        hits = comparison.hits
        if len(hits) > config.top_k or sum(len(e.chunk.text) for e in hits) > config.context_chars:
            comparison = tables.Comparison("", [], "Matching rows exceed the evidence budget.")
            hits = []
        duration = ms(started)
        times = {"search_ms": duration, "first_search_ms": duration, "table_ms": duration}
        attempts = [
            {
                "query": config.question,
                "decision": "accept" if hits else "abstain",
                "reason": comparison.reason,
                "ms": duration,
                "chunk_ids": [e.chunk.id for e in hits],
            }
        ]
    elif config.mode != "E0":
        state = workflow.invoke(
            State(query=config.question, hits=[], attempts=[], timings={}, sufficient=False),
            {"configurable": {"inputs": {"index": index, "config": config, "stop": stop}}},
        )
        hits, attempts, times = state["hits"], state["attempts"], state["timings"]

    if stop:
        stop.check()

    def send(text):
        if text:
            times.setdefault("ttft_ms", ms(started))
            emit(text)

    generation = perf_counter()
    status, reason = "answered", ""
    refs = []
    reading = None
    if local and config.mode in ("E7", "E8") and not comparison:
        reading = visual_reading.lookup(
            config.question, hits, assets, reviews or {}, config.context_chars
        )
    if reading:
        value, hits = reading
        refs, valid = citations(value, hits)
        if valid:
            data = {"model": "local/visual-reader", "answer": value, "estimated_usd": 0}
            attempts.append(
                {
                    "query": config.question,
                    "decision": "accept",
                    "reason": "Read the selected figure geometry.",
                    "ms": ms(generation),
                    "chunk_ids": refs,
                }
            )
            send(value)
        else:
            status, reason = "abstained", "Cannot verify figure citation."
    elif comparison:
        data = {"model": "local/table-counts", "estimated_usd": 0}
        if comparison.answer:
            data["answer"] = comparison.answer
            refs, valid = citations(comparison.answer, hits)
            if valid:
                send(comparison.answer)
            else:
                status, reason = "abstained", "Cannot verify table citations."
        else:
            status, reason = "abstained", comparison.reason
    elif config.mode == "E0" and local:
        status, reason = (
            "unavailable",
            "E0 requires a configured language model. Local mode only quotes evidence.",
        )
    elif attempts and not state["sufficient"]:
        status, reason = "abstained", "Insufficient evidence. " + attempts[-1]["reason"]
    else:
        try:
            if local:
                data["answer"] = snippets(
                    config.question, hits, numbered=config.mode in ("E7", "E8")
                )
                for token in re.findall(r"\S+\s*", data["answer"]):
                    send(token)
            elif config.provider == "llama_cpp":
                data = llama_cpp.generate(config, hits, send, stop=stop)
            elif config.uses_ollama:
                data = ollama.generate(config, hits, send, assets=assets, stop=stop)
            else:
                data = providers.generate(config, hits, assets, send, stop=stop)
            if data["answer"].strip() == "INSUFFICIENT_EVIDENCE":
                status, reason = "abstained", "The model found insufficient evidence."
            elif config.mode != "E0":
                raw = data["answer"]
                if local:
                    # Bracketed references inside research quotations are source text.
                    raw = " ".join(re.findall(r"” (\[[a-f0-9]{24}\]) \(", raw))
                refs, valid = citations(raw, hits)
                if not local and re.search(r"\bINSUFFICIENT_EVIDENCE\b", raw):
                    status = "invalid"
                    reason = "The model both answered and signaled insufficient evidence."
                elif not valid:
                    status, reason = "invalid", "Missing or unknown citation. Review the evidence."
                elif any(hit.subquestion and hit.chunk.id not in refs for hit in hits) or (
                    config.uses_local_llm
                    and config.mode in ("E7", "E8")
                    and tables.paired_grids(config.question, hits)
                    and len(refs) != 2
                ):
                    status, reason = (
                        "invalid",
                        "A source for one part of the question was not cited.",
                    )
                elif (
                    config.uses_local_llm
                    and hits
                    and hits[0].chunk.metadata.get("chart_number")
                    and charts.unsupported_values(config.question, raw, hits)
                ):
                    status, reason = (
                        "invalid",
                        "A reported decimal value is absent from the requested chart rows.",
                    )
        except (
            providers.ProviderError,
            ollama.OllamaError,
            llama_cpp.LlamaCppError,
            BudgetError,
        ) as exc:
            status, reason = "error", str(exc)
    if status in ("abstained", "unavailable", "error"):
        data["answer"] = reason
        if "ttft_ms" not in times:
            send(reason)
    times["generation_ms"] = ms(generation)
    result = QueryResult(
        **data,
        status=status,
        reason=reason,
        citations=refs,
        evidence=hits,
        timings=times,
        attempts=attempts,
        index_version=version,
    )
    result.timings["answer_ms"] = ms(started)
    return result
