"""Compare frozen Step 19 and Step 20 routing on the previously seen papers."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits

from evaluation import paper_corpus, reward_search, step19, step20, train_visual, visual_prompts
from evaluation.routing_audit import digest, read, save
from evaluation.visual_bandit import choices
from evaluation.visual_cascade import Cascade
from evaluation.visual_ensemble import EXPERTS, blend


def compare(before, after):
    """Resample pairs of papers, keeping all figures of each paper together."""

    def by_id(events):
        return {e["id"]: (e["paper"], e["label"]) for e in events}

    if (
        not before
        or len(before) != len(after)
        or len(by_id(before)) != len(before)
        or by_id(before) != by_id(after)
    ):
        raise ValueError("Regression references differ")
    lookup = {e["id"]: e["reward"] for e in before}
    groups = defaultdict(list)
    for e in after:
        groups[e["paper"]].append(e["reward"] - lookup[e["id"]])
    means = np.array([fmean(groups[p]) for p in sorted(groups)])
    samples = np.random.default_rng(42).choice(means, (10000, len(means))).mean(axis=1)
    return {
        "papers": len(groups),
        "improved": int((means > 1e-10).sum()),
        "worse": int((means < -1e-10).sum()),
        "tied": int((np.abs(means) <= 1e-10).sum()),
        "utility_delta": float(means.mean()),
        "bootstrap_95": np.quantile(samples, [0.025, 0.975]).tolist(),
    }


def baseline(model):
    policy = reward_search.restore(model["policies"]["optimized"])

    def predict(row, encode):
        scores = {k: train_visual.score(model["heads"][k], encode(k)) for k in EXPERTS}
        scores["hybrid"] = blend(scores, row["rule"])
        arms, vectors = choices(scores, row["rule"], model["temperatures"])
        action, _ = policy.select(vectors)
        return {
            "action": action,
            "prediction": arms[action][0] if action in arms else None,
            "encoder_calls": 2,
        }

    return predict


def measure(rows, arms, expected, get, repeats):
    """Warm both sessions and balance which arm runs first on each crop."""
    if repeats < 2 or repeats % 2:
        raise ValueError("Use an even number of repetitions, at least two")
    for arm in arms.values():
        arm(rows[0], lambda k: get(k)(rows[0]["pixels"]))
    durations = {name: [] for name in arms}
    calls = {name: 0 for name in arms}
    names = tuple(arms)
    for repeat in range(repeats):
        for i, row in enumerate(rows):
            for name in names if (i + repeat) % 2 == 0 else reversed(names):
                used = []

                def encode(key, blob=row["pixels"], calls=used):
                    calls.append(key)
                    return get(key)(blob)

                start = perf_counter_ns()
                result = arms[name](row, encode)
                elapsed = (perf_counter_ns() - start) / 1e6
                reference = expected[name][row["id"]]
                if (
                    any(reference[k] != result[k] for k in ("action", "prediction"))
                    or len(used) != result["encoder_calls"]
                ):
                    raise ValueError("Timed prediction or encoder count differs from replay")
                durations[name].append(elapsed)
                calls[name] += len(used)
        print(f"Completed timing pair {repeat + 1} of {repeats}", flush=True)
    return {
        name: {
            "encoder_calls_per_pass": calls[name] // repeats,
            "mean_ms": fmean(times),
            "median_ms": float(np.median(times)),
            "p95_ms": float(np.quantile(times, 0.95)),
            "samples_ms": times,
        }
        for name, times in durations.items()
    }


def benchmark(previous, folder, root, weights, repeats):
    old, new = (read(p / "model.json") for p in (previous, folder))
    first = read(previous / "test.json")
    second = read(folder / "regression.json")
    step20.validate_run(new, read(folder / "search.json"), *paper_corpus.manifest())
    if (
        old["corpus_sha256"] != new["corpus_sha256"]
        or first["model_sha256"] != digest(old)
        or second["model_sha256"] != digest(new)
    ):
        raise ValueError("Models or corpus changed")
    selected = second["decisions"]["selected"]
    comparisons = {
        mode: compare(first["decisions"][mode], selected)
        for mode in ("optimized", "threshold", "hybrid", "dino")
    }
    router = Cascade(new, visual_prompts.load())
    arms = {
        "step19": baseline(old),
        "step20": lambda row, encode: router.predict(encode, row["caption"]),
    }
    expected = {
        "step19": {e["id"]: e for e in first["decisions"]["optimized"]},
        "step20": {e["id"]: e for e in selected},
    }
    rows = [r for r in paper_corpus.prepare(root) if r["split"] == "test"]
    timings = measure(rows, arms, expected, step20.encoder_pool(weights), repeats)
    return {
        "reports_sha256": [digest(first), digest(second)],
        "paired_utility": comparisons,
        "repeats": repeats,
        "order": [r["id"] for r in rows],
        "timing": timings,
        "mean_time_reduction": 1 - timings["step20"]["mean_ms"] / timings["step19"]["mean_ms"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--previous", type=Path, default=Path("results/step19"))
    parser.add_argument("--root", type=Path, default=paper_corpus.ROOT)
    parser.add_argument("--weights", type=Path, default=step19.WEIGHTS)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        report = benchmark(args.previous, args.folder, args.root, args.weights, args.repeats)
    save(args.folder / "comparison.json", report)
    print("Mean latency reduction", report["mean_time_reduction"])
