"""Paired offline comparison with alternating order and frozen policies."""

import argparse
from collections import Counter
from contextlib import closing
from pathlib import Path
from statistics import fmean, median
from tempfile import TemporaryDirectory
from time import perf_counter

from scipy.stats import binomtest

from aero.embedding import encode
from aero.lab import Lab
from aero.models import QueryConfig
from evaluation.ab import load_cases
from evaluation.metrics import score
from evaluation.rag_policy import COST, route, utility
from evaluation.routing_audit import read, save


def guard(policy, questions, sources):
    if policy["cost"] != COST:
        raise ValueError("Cost specification changed")
    if set(policy["questions"]) & set(questions) or set(policy["sources"]) & set(sources):
        raise ValueError("Evaluation overlaps development")


def run_case(lab, case, policy, offset):
    def lookup(mode):
        result = lab.query(QueryConfig(question=case.question, mode=mode))
        if result.status not in ("answered", "abstained"):
            raise ValueError(result.reason)
        return result

    row = {"id": case.id, "question": case.question, "expected": case.reference}
    timings = {"baseline": [], "learned": []}
    for i in range(4):
        order = list(timings)
        if (i + offset) % 2:
            order.reverse()
        for arm in order:
            start = perf_counter()
            result, path = (
                (lookup("E7"), ["E7"])
                if arm == "baseline"
                else route(policy["q"], case.question, lookup)
            )
            timings[arm].append((perf_counter() - start) * 1000)
            metrics = score(case, result, 5, False)
            cost = sum(COST.get(action, 0.0) for action in path)
            item = {
                "path": path,
                "answer": result.answer,
                "citations": result.citations,
                "status": result.status,
                "success": metrics["success"],
                "citation_validity": metrics["citation_validity"],
                "work_cost": cost,
                "reward": utility(metrics["success"], result.status) - cost,
            }
            if arm in row and item != row[arm]:
                raise ValueError(f"Unstable result on {case.id}")
            row[arm] = item
    for arm, times in timings.items():
        row[arm].update(median_ms=median(times), samples_ms=times)
    return row


def summarize(rows):
    differences = [int(r["learned"]["success"]) - int(r["baseline"]["success"]) for r in rows]
    wins, losses = differences.count(1), differences.count(-1)
    summary = {
        "questions": len(rows),
        "wins": wins,
        "losses": losses,
        "exact_p": float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0,
        "median_paired_ms": median(
            r["learned"]["median_ms"] - r["baseline"]["median_ms"] for r in rows
        ),
    }
    for arm in ("baseline", "learned"):
        values = [r[arm] for r in rows]
        summary[arm] = {
            "correct": sum(x["success"] for x in values),
            "median_ms": median(x["median_ms"] for x in values),
            "mean_reward": fmean(x["reward"] for x in values),
            "mean_work_cost": fmean(x["work_cost"] for x in values),
            "paths": dict(Counter(" → ".join(x["path"]) for x in values)),
        }
    return summary


def compare(policy):
    with TemporaryDirectory() as scratch, closing(Lab(Path(scratch) / "library")) as lab:
        cases = load_cases(lab, Path(scratch) / "docs", Path(scratch), "holdout")
        questions = [c.question for c in cases]
        guard(policy, questions, [d.content_hash for d in lab.documents()])
        encode(questions)
        version = lab.state.version
        rows = [run_case(lab, c, policy, i) for i, c in enumerate(cases)]
        if version != lab.state.version:
            raise RuntimeError("Index changed during comparison")
    return {"summary": summarize(rows), "pairs": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save(args.output, compare(read(args.policy)))
