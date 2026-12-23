"""Select visual LinUCB training rewards on independent development papers."""

from collections import defaultdict
from dataclasses import asdict
from itertools import product
from statistics import fmean

import numpy as np

from evaluation.calibration import METHODS, fit
from evaluation.policy_replay import static, summarize
from evaluation.visual_bandit import DEFAULT, LinUCB, Reward, run, train

# Baseline first, so a tie cannot displace it. Correct reward stays anchored at +1.
GRID = tuple(
    dict.fromkeys(
        [DEFAULT]
        + [
            Reward(error, high, review)
            for error, high, review in product((1.0, 1.5, 2.0), (2.0, 3.0), (0.05, 0.2, 0.45))
        ]
    )
)


def paper_utility(events):
    papers = defaultdict(list)
    for event in events:
        papers[event["paper"]].append(event["reward"])
    return fmean(fmean(values) for values in papers.values())


def independent(training, validation):
    if not training or not validation:
        raise ValueError("Empty partition")
    rows = training + validation
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated figure")
    if {r["paper"] for r in training} & {r["paper"] for r in validation}:
        raise ValueError("Paper overlap")


def optimize(folds, seed=42):
    """Each fold must refit the heads without the validation papers."""
    events = {r: [] for r in GRID}
    seen = set()
    expected = None
    split = []
    for training, validation in folds:
        independent(training, validation)
        references = {r["id"]: (r["paper"], r["label"]) for r in training + validation}
        if expected is None:
            expected = references
        if references != expected or seen.intersection(r["id"] for r in validation):
            raise ValueError("Inconsistent development folds")
        seen.update(r["id"] for r in validation)
        split.append(sorted({r["paper"] for r in validation}))
        temps = {m: fit(training, m) for m in METHODS}
        for spec in GRID:
            policy, _ = train(training, temps, seed, spec)
            events[spec].extend(run(policy, row, temps) for row in validation)
    if not seen or seen != set(expected):
        raise ValueError("Incomplete development validation")
    trials = [
        {"incentives": asdict(spec), "paper_utility": paper_utility(log), **summarize(log)}
        for spec, log in events.items()
    ]
    best = max(range(len(trials)), key=lambda i: trials[i]["paper_utility"])
    return GRID[best], {"folds": split, "trials": trials, "selected_index": best, "seed": seed}


def fit_router(training, selected, seed=42):
    """Fit the selected router and its control from development data alone."""
    temps = {m: fit(training, m) for m in METHODS}
    policies = {}
    for name, spec in (("optimized", selected), ("original", DEFAULT)):
        policy, _ = train(training, temps, seed, spec)
        policies[name] = {
            "A": policy.a.tolist(),
            "b": policy.b.tolist(),
            "incentives": asdict(spec),
        }
    return {
        "temperatures": temps,
        "policies": policies,
        "seed": seed,
        "training": [{"id": r["id"], "paper": r["paper"]} for r in training],
    }


def restore(state):
    policy = LinUCB(Reward(**state["incentives"]))
    policy.a[:] = np.asarray(state["A"], dtype=float)
    policy.b[:] = np.asarray(state["b"], dtype=float)
    return policy


def evaluate(model, held):
    """Apply saved policies without updates, using the same fixed utility."""
    independent(model["training"], held)
    temps = model["temperatures"]
    traces = {}
    for name, state in model["policies"].items():
        policy = restore(state)
        traces[name] = [run(policy, r, temps) for r in held]
    for method in (*METHODS, "rules", "threshold"):
        traces[method] = [static(r, temps, method) for r in held]
    summary = {
        m: {"paper_utility": paper_utility(log), **summarize(log)} for m, log in traces.items()
    }
    return summary, traces
