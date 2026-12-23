"""Select MiniLM CPU settings on development queries and check a fixed validation split."""

import argparse
import os
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort

from aero import embedding
from evaluation import paper_corpus
from evaluation.routing_audit import digest, save
from evaluation.sparse_benchmark import TOPICS, questions

DEFAULT = (2, 1)


class EmbeddingChanged(ValueError):
    """A candidate changed the reference vectors."""


def inputs():
    papers, _ = paper_corpus.manifest()
    # Two forms per title, keeping every paper on one side of the split.
    dev, test = (
        questions([p for p in papers if p["split"] == part])[: -len(TOPICS)]
        for part in ("development", "test")
    )
    return dev, test + list(TOPICS)


def run_pass(config, queries, reference):
    # Only one session at a time. Otherwise idle workers on a previous session
    # can spin while the next one is being timed.
    session = embedding.new_session(*config)
    embedding._batch([queries[0]], session=session)
    durations = []
    for i, query in enumerate(queries):
        start = perf_counter_ns()
        result = embedding._batch([query], session=session)
        durations.append((perf_counter_ns() - start) / 1e6)
        if not np.array_equal(result, reference[i]):
            raise EmbeddingChanged(f"Embedding changed for query {i}")
    return durations


def compare(configs, queries, repeats):
    session = embedding.new_session(*DEFAULT)
    reference = [embedding._batch([q], session=session) for q in queries]
    del session
    samples = {key: [] for key in configs}
    rejected = set()
    for r in range(repeats):
        for key in configs if r % 2 == 0 else reversed(configs):
            if key in rejected:
                continue
            try:
                timings = run_pass(key, queries, reference)
            except EmbeddingChanged:
                rejected.add(key)
                continue
            samples[key].append(timings)
    if DEFAULT in rejected:
        raise ValueError("Reference embeddings were inconsistent")
    return [
        {
            "threads": n,
            "spin": spin,
            "exact": (n, spin) not in rejected,
            **(
                {
                    "median_ms": float(np.median(times)),
                    "p95_ms": float(np.quantile(times, 0.95)),
                    "pass_ms": [sum(row) for row in times],
                }
                if (n, spin) not in rejected
                else {}
            ),
        }
        for (n, spin), times in samples.items()
    ]


def params(row):
    return row["threads"], row["spin"]


def select(rows):
    base = next(r for r in rows if params(r) == DEFAULT)
    qualified = [r for r in rows if r["exact"] and r["p95_ms"] <= 1.05 * base["p95_ms"]]
    best = min(qualified, key=lambda r: r["median_ms"])
    return params(best) if best["median_ms"] <= 0.95 * base["median_ms"] else DEFAULT


def benchmark(threads, repeats):
    dev, test = inputs()
    configs = sorted({DEFAULT} | {(n, spin) for n in threads for spin in (0, 1)})
    development = compare(configs, dev, repeats)
    selected = select(development)
    print("Selected on development queries", selected, flush=True)
    # Always compare with the fastest non-default alternative, even if the
    # selection rule rejects changing the default on this CPU.
    others = [r for r in development if r["exact"] and params(r) != DEFAULT]
    challenger = selected
    if selected == DEFAULT and others:
        challenger = params(min(others, key=lambda r: r["median_ms"]))
    validation = compare(list(dict.fromkeys([DEFAULT, challenger])), test, repeats)
    recommended = selected if select(validation) == selected else DEFAULT
    return {
        "engine": embedding.ENGINE,
        "runtime": ort.__version__,
        "platform": platform.machine(),
        "passes": repeats,
        "development_queries": len(dev),
        "validation_queries": len(test),
        "split_sha256": digest([dev, test]),
        "development": development,
        "selected": list(selected),
        "validation": validation,
        "environment": {"AERO_ONNX_THREADS": recommended[0], "AERO_ONNX_SPIN": recommended[1]},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--threads", type=int, nargs="+", default=range(1, min(4, os.cpu_count() or 1) + 1)
    )
    parser.add_argument("--passes", type=int, default=4)
    args = parser.parse_args()
    if (
        args.output.exists()
        or args.passes < 2
        or args.passes % 2
        or not all(1 <= n <= 256 for n in args.threads)
    ):
        parser.error("Supply a new output, an even pass count of at least 2 and threads in 1..256")
    result = benchmark(args.threads, args.passes)
    save(args.output, result)
    print(result["environment"])
