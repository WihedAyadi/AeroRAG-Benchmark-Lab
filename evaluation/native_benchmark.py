"""Pair the optional C++ backend with the Python reference on identical snapshots."""

import argparse
import gc
import json
import platform
from contextlib import ExitStack, closing
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
from cachetools import LRUCache
from threadpoolctl import threadpool_limits

from aero import embedding
from aero.models import Chunk, QueryConfig
from aero.native import load_backend
from aero.retrieval import Index, _rerank, fuse, tokens
from aero.workflow import answer
from evaluation import paper_corpus
from evaluation.routing_audit import digest, save
from evaluation.sparse_benchmark import LIMITS, passages, questions

BACKENDS = ("python", "cpp")


def measure(functions, cases, repeats, *, reset=None):
    """Alternate order within each pair and compare outputs outside the timers."""
    if not cases or repeats < 2 or repeats % 2:
        raise ValueError("Use nonempty cases and a positive even number of passes")
    samples = {k: [] for k in BACKENDS}
    for r in range(repeats):
        for i, case in enumerate(cases):
            outputs = {}
            for k in BACKENDS if (i + r) % 2 == 0 else reversed(BACKENDS):
                if reset:
                    reset()
                fn = functions[k]
                start = perf_counter_ns()
                outputs[k] = fn(case)
                elapsed = (perf_counter_ns() - start) / 1e6
                samples[k].append(elapsed)
            if outputs["python"] != outputs["cpp"]:
                raise ValueError(f"Output mismatch at query {i} on pass {r}")
    summary = {
        k: {
            "median_ms": median(values),
            "p95_ms": float(np.quantile(values, 0.95)),
            "pass_ms": np.asarray(values).reshape(repeats, -1).sum(axis=1).tolist(),
        }
        for k, values in samples.items()
    }
    # Repeated timings of the same question are not independent queries.
    paired = {k: np.median(np.reshape(v, (repeats, -1)), axis=0) for k, v in samples.items()}
    return {
        **summary,
        "queries_faster_cpp": int(np.count_nonzero(paired["cpp"] < paired["python"])),
        "paired_median_saved_ms": float(np.median(paired["python"] - paired["cpp"])),
        "median_speedup": summary["python"]["median_ms"] / summary["cpp"]["median_ms"],
        "throughput_ratio": sum(samples["python"]) / sum(samples["cpp"]),
    }


def verify(indices, cases):
    before, after = (indices[k] for k in BACKENDS)
    for i, (terms, config) in enumerate(cases):
        if not np.array_equal(before.sparse.get_scores(terms), after.sparse.get_scores(terms)):
            raise ValueError(f"BM25 scores changed at query {i}")
        for limit in LIMITS:
            if before.sparse.search(terms, limit) != after.sparse.search(terms, limit):
                raise ValueError(f"BM25 ranking changed at query {i}")
            if before.graph.search(terms, limit) != after.graph.search(terms, limit):
                raise ValueError(f"Graph scores or paths changed at query {i}")
        # Compare the complete set before final top-k selection and subqueries.
        if before._rank(config)[0] != after._rank(config)[0]:
            raise ValueError(f"Hybrid evidence changed at query {i}")
    return {
        "score_vectors": len(cases),
        "bm25_rankings": len(cases) * len(LIMITS),
        "graph_rankings_with_paths": len(cases) * len(LIMITS),
        "full_candidate_lists": len(cases),
    }


def keyword(index, case):
    terms, config = case
    hits = fuse(index.chunks, {"bm25": index.sparse.search(terms, config.candidate_k)})
    _rerank(hits, terms, False, sequences=index.sequences, native=index.native_lexical)
    return hits


def local_answer(index, case):
    result = answer(index, 1, case[1], None, lambda text: None)
    if result.status in ("error", "unavailable"):
        raise ValueError(f"Local answer failed: {result.reason}")
    return result.status, result.answer, result.evidence, result.citations, result.reason


def build_indices(stack, chunks, cache):
    """Time four alternating builds per backend and keep only the last pair."""
    indices = {}
    graph_sha = None
    samples = {k: [] for k in BACKENDS}
    for r in range(4):
        for k in BACKENDS if r % 2 == 0 else reversed(BACKENDS):
            gc.collect()
            start = perf_counter_ns()
            index = Index(chunks, cache, backend=k)
            total = (perf_counter_ns() - start) / 1e6
            if r == 3:
                indices[k] = stack.enter_context(closing(index))
            else:
                index.close()
            samples[k].append({"total_ms": total, **index.timings})
            del index
            checksum = paper_corpus.sha((cache / "graph.json").read_bytes())
            if graph_sha is not None and checksum != graph_sha:
                raise ValueError("Persisted graph changed")
            graph_sha = checksum
            print("Build", r + 1, k, round(total), "ms", flush=True)
    return indices, graph_sha, samples


def benchmark(root, cache, repeats):
    load_backend("cpp")
    papers, _ = paper_corpus.manifest()
    chunks = [
        Chunk(id=f"c{i}", document_id=key, filename=key + ".pdf", version=1, page=page, text=text)
        for i, (key, page, text) in enumerate(passages(root, papers))
    ]
    cases = [
        (tokens(q), QueryConfig(question=q, mode="E7", provider="local")) for q in questions(papers)
    ]
    cache.mkdir(exist_ok=True, parents=True)
    # Prepare the same integrity-checked MiniLM file before timing either index.
    embedding.passage_vectors([f"{c.section} {c.text}" for c in chunks], cache)
    print(f"{len(chunks)} passages, {len(cases)} queries", flush=True)
    with ExitStack() as stack:
        indices, graph_sha, builds = build_indices(stack, chunks, cache)
        report = {
            "environment": {
                "system": platform.system(),
                "architecture": platform.machine(),
                "python": platform.python_version(),
                "native": version("aerorag-native"),
                "onnxruntime": version("onnxruntime"),
                "embedding": embedding.ENGINE,
                "blas_threads": 1,
            },
            "papers": len(papers),
            "papers_sha256": digest(papers),
            "graph_sha256": graph_sha,
            "passages": len(chunks),
            "queries": len(cases),
            "terms_sha256": digest([case[0] for case in cases]),
            "limits": list(LIMITS),
            "candidate_k": cases[0][1].candidate_k,
            "top_k": cases[0][1].top_k,
            "passes": repeats,
            "builds": builds,
            "timing": {},
        }
        # This is a standalone benchmark, with its own cache and no live users.
        # Requests with a miss include tokenization and ONNX query inference,
        # while both arms keep the model resident.
        queries = LRUCache(maxsize=8192)
        stack.enter_context(patch.object(embedding, "_cache", queries))
        embedding.encode([config.question for _, config in cases])
        report["verified"] = verify(indices, cases)
        print("Matched all scores, rankings, paths and candidates", flush=True)
        first = cases[0]
        for index in indices.values():
            local_answer(index, first)

        def run(name, fn, uncached=False):
            methods = {k: lambda case, idx=idx: fn(idx, case) for k, idx in indices.items()}
            result = measure(methods, cases, repeats, reset=queries.clear if uncached else None)
            report["timing"][name] = result
            print(name, round(result["median_speedup"], 2), flush=True)

        run("bm25", lambda idx, c: idx.sparse.search(c[0], c[1].candidate_k))
        run("graph", lambda idx, c: idx.graph.search(c[0], c[1].candidate_k))
        run("keyword_with_reranking", keyword)
        run("hybrid_cached", lambda idx, c: idx.search(c[1])[0])
        run("hybrid_uncached", lambda idx, c: idx.search(c[1])[0], True)
        run("local_answer_uncached", local_answer, True)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=paper_corpus.ROOT)
    parser.add_argument("--cache", type=Path, default=Path(".aero/step22"))
    parser.add_argument("--passes", type=int, default=6)
    args = parser.parse_args()
    if args.passes < 2 or args.passes % 2:
        parser.error("Use an even number of passes, at least two")
    if args.output.exists():
        parser.error("Choose a fresh output file")
    with threadpool_limits(limits=1, user_api="blas"):
        result = benchmark(args.root, args.cache, args.passes)
    save(args.output, result)
    print(json.dumps(result["verified"], indent=2))
