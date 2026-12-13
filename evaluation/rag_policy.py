"""Two-stage fitted Q iteration over real local retrieval outcomes on synthetic documents."""

import argparse
import re
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from aero.lab import Lab
from aero.models import QueryConfig, QueryResult
from aero.retrieval import references, tokens
from evaluation.ab import load_cases
from evaluation.metrics import score
from evaluation.routing_audit import save

# Illustrative charge per configured retrieval channel. Wall-clock time is measured separately.
COST = {"E2": 0.02, "E4": 0.04, "E7": 0.06}


def start(question):
    if re.search(r"\b(image|diagram|scan|figure)\b", question, re.IGNORECASE):
        return "visual"
    if re.search(r"\b[a-z]+-\d+\b", question, re.IGNORECASE):
        return "identifier"
    return "general"


def observe(question, mode, result):
    if result.status not in ("answered", "abstained"):
        raise ValueError(f"{mode} failed: {result.status} {result.reason}")
    terms = set(tokens(question))
    evidence = {w for e in result.evidence for w in tokens(e.chunk.text)}
    coverage = len(terms & evidence) / max(len(terms), 1)
    state = (
        "abstain"
        if result.status == "abstained"
        else "cited"
        if result.citations
        else "unsupported"
    )
    return f"{start(question)}/{mode}/{state}/{'high' if coverage >= 0.5 else 'low'}"


def utility(success, status):
    return 1.0 if success else -0.5 if status == "abstained" else -1.0


def collect(lab, cases):
    samples = []
    for case in cases:
        record = {"id": case.id, "initial": start(case.question), "outcomes": {}}
        for mode in COST:
            cfg = QueryConfig(question=case.question, mode=mode)
            result = lab.query(cfg)
            state = observe(case.question, mode, result)
            success = score(case, result, cfg.top_k, False)["success"]
            record["outcomes"][mode] = {
                "state": state,
                "value": utility(success, result.status),
                "status": result.status,
                "success": success,
                "citations": result.citations,
            }
        record["decline"] = utility(not case.answerable, "abstained")
        samples.append(record)
    return samples


def fit(samples):
    # Terminal backups. All alternatives are observed on the same question.
    terminal = defaultdict(lambda: defaultdict(list))
    for sample in samples:
        outcomes = sample["outcomes"]
        for mode in ("E2", "E4"):
            outcome = outcomes[mode]
            actions = terminal[outcome["state"]]
            if outcome["status"] == "answered" and outcome["citations"]:
                actions["accept"].append(outcome["value"])
            actions["decline"].append(sample["decline"])
            actions["E7"].append(outcomes["E7"]["value"] - COST["E7"])
    q = {s: {k: fmean(v) for k, v in actions.items()} for s, actions in terminal.items()}
    # Back up the best *state-level* continuation, never the best hindsight action per case.
    first = defaultdict(lambda: defaultdict(list))
    for sample in samples:
        for mode, o in sample["outcomes"].items():
            value = o["value"] if mode == "E7" else max(q[o["state"]].values())
            first[sample["initial"]][mode].append(value - COST[mode])
    q.update({s: {k: fmean(v) for k, v in actions.items()} for s, actions in first.items()})
    return q


def choose(q, state):
    values = q.get(state)
    return max(values, key=values.get) if values else "E7"


def route(q, question, lookup):
    """The runtime only receives a question, a frozen policy and a local query callback."""
    # Only E7 in this action set resolves numbered references and runs spatial readers.
    mode = "E7" if references(question) else choose(q, start(question))
    if mode not in COST:
        raise ValueError("Unknown retrieval mode")
    result = lookup(mode)
    state = observe(question, mode, result)
    path = [mode]
    if mode != "E7":
        action = choose(q, state)
        if action == "accept" and (result.status != "answered" or not result.citations):
            action = "E7"
        path.append(action)
        if action == "E7":
            result = lookup(action)
            observe(question, action, result)
        elif action == "decline":
            result = QueryResult(
                answer="",
                status="abstained",
                reason="Policy declined",
                model="local/router",
                index_version=result.index_version,
            )
        elif action != "accept":
            raise ValueError("Unknown continuation")
    return result, path


def train(output):
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as scratch, closing(Lab(Path(scratch) / "library")) as lab:
        cases = load_cases(lab, Path(scratch) / "docs", output, "dev")
        samples = collect(lab, cases)
        save(output / "transitions.json", samples)
        save(
            output / "policy.json",
            {
                "q": fit(samples),
                "cost": COST,
                "questions": [c.question for c in cases],
                "sources": sorted(d.content_hash for d in lab.documents()),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    train(parser.parse_args().output)
