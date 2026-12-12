"""Deterministic retrieval, citation and controlled task measures. No LLM judging."""

import re
from math import ceil, log2
from statistics import fmean, median

from aero.models import BenchmarkCase, QueryResult

from .cases import LabeledCase, contains


def ranking(retrieved: list[str], relevant: list[str], k: int) -> dict:
    if not relevant:
        return dict.fromkeys(("precision", "recall", "mrr", "hit", "ndcg"))
    gold = set(relevant)
    unique = list(dict.fromkeys(retrieved))[:k]
    hits = [i for i, key in enumerate(unique, 1) if key in gold]
    dcg = sum(1 / log2(i + 1) for i in hits)
    ideal = sum(1 / log2(i + 1) for i in range(1, min(k, len(gold)) + 1))
    return {
        "precision": len(hits) / k,
        "recall": len(hits) / len(gold),
        "mrr": 1 / hits[0] if hits else 0,
        "hit": int(bool(hits)),
        "ndcg": dcg / ideal,
    }


def quotation_support(case, result, citations):
    """Fraction of local citations quoting source lines and a labeled answer or link."""
    if not citations or not isinstance(case, LabeledCase) or not result.model.startswith("local/"):
        return None
    texts = {e.chunk.id: e.chunk.text for e in result.evidence}
    supported = set()
    for quote, identifier in re.findall(r"“(.*?)” \[([^\[\]\n]+)\]", result.answer, re.DOTALL):
        fragment = case.support_fragments.get(identifier)
        # A selected CSV row can be separated from its header in the source table.
        if (
            fragment
            and contains(quote, fragment)
            and all(line in texts.get(identifier, "") for line in quote.splitlines())
        ):
            supported.add(identifier)
    return len(supported & citations) / len(citations)


def score(case: BenchmarkCase, result: QueryResult, k: int, baseline: bool) -> dict:
    retrieved = [e.chunk.id for e in result.evidence]
    ranking_scores = ranking(
        retrieved, [] if baseline or result.status == "unavailable" else case.relevant, k
    )
    # QueryResult filters invalid IDs. Include raw emitted IDs when auditing validity.
    citations = (
        set(result.citations) | set(re.findall(r"\[([^\[\]\n]+)\]", result.answer))
        if not baseline
        else set()
    )
    valid = (len(citations.intersection(retrieved)) / len(citations)) if citations else None
    gold = set(case.relevant)
    overlap = len(citations & gold) / len(citations) if citations and gold else None
    exact = None
    if result.status == "unavailable":
        success = None
    elif not case.answerable:
        success = result.status == "abstained"
    else:
        exact = result.status == "answered" and all(
            contains(result.answer, v) for v in case.reference.split(" | ")
        )
        success = exact and (baseline or (valid == 1 and gold <= citations))
    return dict(
        **ranking_scores,
        citation_validity=valid,
        citation_relevance=overlap,
        quotation_support=quotation_support(case, result, citations),
        exact=exact,
        success=success,
    )


def stats(name, values):
    values = sorted(v for v in values if v is not None)
    return {
        name + "_n": len(values),
        name + "_mean_ms": fmean(values) if values else None,
        name + "_p50_ms": median(values) if values else None,
        name + "_p95_ms": values[ceil(0.95 * len(values)) - 1] if values else None,
    }


def average(values):
    values = [v for v in values if v is not None]
    return fmean(values) if values else None


def summarize(rows):
    ready = [r for r in rows if r["success"] is not None]
    positives = sum(not r["answerable"] for r in ready)
    abstained = [r for r in ready if r["status"] == "abstained"]
    tp = sum(not r["answerable"] for r in abstained)
    successes = sum(r["success"] for r in ready)
    costs = [r["estimated_usd"] for r in ready]
    total = sum(costs) if costs and None not in costs else None
    result = {
        "mode": rows[0]["mode"],
        "n": len(ready),
        "unavailable": len(rows) - len(ready),
        "failures": len(ready) - successes,
        "errors": sum(r["status"] == "error" for r in ready),
        "abstention_precision": tp / len(abstained) if abstained else None,
        "abstention_recall": tp / positives if positives else None,
        "abstention_f1": 2 * tp / (positives + len(abstained))
        if positives + len(abstained)
        else None,
        "usd_per_query": total / len(ready) if total is not None else None,
        "usd_per_success": total / successes if successes and total is not None else None,
        "actual_usd_per_query": average(r["actual_usd"] for r in ready)
        if all(r["actual_usd"] is not None for r in ready)
        else None,
    }
    for key in (
        "precision",
        "recall",
        "mrr",
        "hit",
        "ndcg",
        "citation_validity",
        "citation_relevance",
        "quotation_support",
        "exact",
        "success",
    ):
        result[key] = average(r[key] for r in ready)
    for name in ("search", "ttft", "answer", "solve"):
        result.update(stats(name, (r["timings"].get(name + "_ms") for r in ready)))
    duration = sum(r["wall_ms"] for r in ready)
    result["queries_per_s"] = 1000 * len(ready) / duration if duration else None
    gen = [r for r in ready if r["timings"].get("generation_ms") and r["tokens"].get("output")]
    result["output_tokens_per_s"] = (
        1000
        * sum(r["tokens"]["output"] for r in gen)
        / sum(r["timings"]["generation_ms"] for r in gen)
        if gen
        else None
    )
    return result
