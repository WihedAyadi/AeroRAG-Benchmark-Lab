"""Select visual LinUCB training rewards on independent development papers."""

from collections import defaultdict
from dataclasses import asdict
from itertools import product
from statistics import fmean

from evaluation.calibration import METHODS, fit
from evaluation.policy_replay import static, summarize
from evaluation.visual_bandit import DEFAULT, Reward, run, train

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


def evaluate(training, held, selected, seed=42):
    """Freeze the chosen policy, then score each arm using the same utility."""
    independent(training, held)
    temps = {m: fit(training, m) for m in METHODS}
    policy, _ = train(training, temps, seed, selected)
    baseline, _ = train(training, temps, seed)
    traces = {
        "optimized": [run(policy, r, temps) for r in held],
        "original": [run(baseline, r, temps) for r in held],
        **{m: [static(r, temps, m) for r in held] for m in (*METHODS, "rules", "threshold")},
    }
    model = {
        "A": policy.a.tolist(),
        "b": policy.b.tolist(),
        "temperatures": temps,
        "incentives": asdict(selected),
        "seed": seed,
    }
    summary = {
        m: {"paper_utility": paper_utility(log), **summarize(log)} for m, log in traces.items()
    }
    return model, summary, traces
