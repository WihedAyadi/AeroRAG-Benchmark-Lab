"""Bounded retrieval loop and evidence-only local quotation mode."""

import re
from time import perf_counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from . import charts, ollama, providers, tables
from .budget import BudgetError
from .models import Evidence, QueryConfig, QueryResult
from .retrieval import tokens


def ms(t):
    return (perf_counter() - t) * 1000


def codes(terms):
    return {t for t in terms if re.search(r"\d", t) and re.search("[a-z]", t)}


def assess(question, hits):
    terms = set(tokens(question))
    body = set(tokens(" ".join(h.chunk.text for h in hits)))
    missing = codes(terms) - body
    if missing:
        return False, "Missing identifier: " + ", ".join(sorted(missing))
    # A matching row key alone cannot establish that a requested column exists.
    attribute = re.search(
        r"\b(?:what|which)\s+(?:is\s+)?(?:the\s+)?(.+?)\s+(?:of|for)\b", question, re.IGNORECASE
    )
    if attribute and codes(terms):
        fields = set(tokens(attribute[1])) - codes(terms)
        keyed = [h.chunk for h in hits if codes(terms) & set(tokens(h.chunk.text))]
        if (
            fields
            and keyed
            and all(c.modality == "table" for c in keyed)
            and fields.isdisjoint(set(tokens(" ".join(c.text for c in keyed))))
        ):
            return False, "Requested attribute missing from matching table."
    actor = re.match(r"who\s+(\w+(?:ed|s))\b", question, re.IGNORECASE)
    if (
        actor
        and actor[1].lower() not in body
        and actor[1].lower() not in ("is", "was", "has", "does")
    ):
        return False, "No evidence identifies the actor for this action."
    if any(
        charts.named_rows(question, h.chunk) for h in hits if h.chunk.metadata.get("chart_number")
    ):
        return True, "Matched an exact chart number and a labeled category."
    matched = len(terms & body)
    ratio = matched / max(1, len(terms))
    similarity = max((e.scores.get("dense", 0) for e in hits), default=0)
    # Conservative literal gate, with an alternate path for semantic paraphrases.
    enough = ratio >= 0.55 or (matched >= 1 and similarity >= 0.55 and ratio >= 0.25)
    return (
        enough,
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
    unavailable = ""
    if config.mode in ("E7", "E8"):
        hits, unavailable = charts.select(config, hits, index.chunks)
        hits = tables.focus_rows(config.question, hits)
    if config.uses_ollama and config.mode in ("E7", "E8"):
        hits = ollama.focus(config.question, hits, config.context_chars)
    else:
        hits = context(hits, config.context_chars)
    if config.uses_ollama:
        hits = ollama.fit(config.question, hits)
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
        and config.uses_ollama
        and (hits[0].chunk.metadata.get("ranking") or hits[0].chunk.metadata.get("bar_chart"))
    )
    if chart and not unavailable and (not pixels or structured):
        unavailable = charts.check(config.question, hits)
    question = charts.normalize(config.question) if chart else config.question
    if unavailable:
        ok, reason = False, unavailable
    elif pixels and config.provider == "ollama_vision":
        ok, reason = True, "Matched the requested figure for local visual inspection."
    else:
        ok, reason = assess(question, hits)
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


def snippets(question, hits):
    """Extract directly matching sentences or table rows. Include complementary sources."""
    if hits and hits[0].chunk.metadata.get("chart_number"):
        return charts.excerpt(question, hits)
    terms = set(tokens(question))
    candidates = []
    for hit in hits:
        chunk = hit.chunk
        text = chunk.text
        if chunk.modality == "table":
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
    selected = [candidates[0]]
    _, covered, first, line = selected[0]
    linked = codes(tokens(line))
    variants = False
    for item in candidates[1:]:
        score, matched, chunk, part = item
        if chunk.document_id == first.document_id or not matched:
            continue
        shared = linked & codes(tokens(part))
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
        quote = part[:750] + ("…" if len(part) > 750 else "")
        lines.append(f"“{quote}” [{chunk.id}] ({where})")
    return "\n".join(lines)


def citations(answer, evidence):
    refs = list(dict.fromkeys(re.findall(r"\[([^\[\]\n]+)\]", answer)))
    valid = {e.chunk.id for e in evidence}
    return [ref for ref in refs if ref in valid], bool(refs) and set(refs) <= valid


def answer(index, version, config: QueryConfig, assets, emit, accepted=None, stop=None):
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
    if comparison:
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
                data["answer"] = snippets(config.question, hits)
                for token in re.findall(r"\S+\s*", data["answer"]):
                    send(token)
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
                elif (
                    config.uses_ollama
                    and hits
                    and hits[0].chunk.metadata.get("chart_number")
                    and charts.unsupported_values(config.question, raw, hits)
                ):
                    status, reason = (
                        "invalid",
                        "A reported decimal value is absent from the requested chart rows.",
                    )
        except (providers.ProviderError, ollama.OllamaError, BudgetError) as exc:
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
