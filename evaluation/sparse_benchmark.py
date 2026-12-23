"""Check exact BM25 parity and measure indexing and search on the 50 locked PDFs."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import pymupdf as pdf
from rank_bm25 import BM25Plus

from aero.models import Chunk
from aero.parser import segments
from aero.retrieval import Index, _rerank, fuse, tokens
from evaluation import paper_corpus
from evaluation.routing_audit import digest, save

TOPICS = (
    "predictive maintenance of rotating machinery",
    "remaining useful life",
    "fault diagnosis industrial bearings",
    "condition monitoring sensor drift",
    "fault detection",
    "root cause analysis",
    "knowledge graph link prediction",
    "entity relation extraction",
    "graph neural networks for anomaly detection",
    "FT-03/7",
    "diagnosis fault fault",
    "unmatched-term-348756",
)
LIMITS = (1, 5, 20, 100)


def passages(root, papers):
    for paper in papers:
        blob = paper_corpus.verified(root / (paper["id"] + ".pdf"), paper["sha256"])
        with pdf.open(stream=blob, filetype="pdf") as doc:
            for page in doc:
                for text in segments([page.get_text()], 520, 72):
                    yield paper["id"], page.number + 1, text


def questions(papers):
    titles = [p["title"] for p in papers]
    return titles + [" ".join(tokens(t)[:3]) for t in titles] + list(TOPICS)


def load(root, papers):
    return [t for _, _, t in passages(root, papers)], [tokens(q) for q in questions(papers)]


def scan(index, query, limit):
    # Original Index._bm25, including the stable cutoff and positive score filter.
    scores = index.get_scores(query)
    return [
        (int(i), scores[i], []) for i in np.argsort(-scores, kind="stable")[:limit] if scores[i] > 0
    ]


def verify(original, postings, queries):
    for query in queries:
        if not np.array_equal(original.get_scores(query), postings.get_scores(query)):
            raise ValueError("Score mismatch")
        for k in LIMITS:
            if scan(original, query, k) != postings.search(query, k):
                raise ValueError("Ranking mismatch")


def timings(functions, cases, repeats):
    """Alternate arm order for each case. Exclude release of previous results."""
    results = {}
    measurements = {k: [] for k in functions}
    keys = tuple(functions)
    for r in range(repeats):
        for i, args in enumerate(cases):
            for k in keys if (i + r) % 2 == 0 else reversed(keys):
                start = perf_counter_ns()
                result = functions[k](*args)
                duration = (perf_counter_ns() - start) / 1e6
                measurements[k].append(duration)
                results[k] = result
    return results, measurements


def benchmark(texts, queries):
    builders = {
        "scan": lambda: BM25Plus([tokens(t) or [""] for t in texts], delta=0),
        "postings": lambda: Index._build_sparse(texts),
    }
    indices, build = timings(builders, [()], 4)
    original, postings = indices.values()
    verify(original, postings, queries)
    methods = {"scan": lambda q, k: scan(original, q, k), "postings": postings.search}
    _, search = timings(methods, [(q, 20) for q in queries], 8)
    chunks = [
        Chunk(id=str(i), document_id="benchmark", filename="passage", version=1, text=text)
        for i, text in enumerate(texts)
    ]
    sequences = {str(i): words for i, words in enumerate(postings.sequences)}

    def reranked(method, query, words):
        hits = fuse(chunks, {"bm25": methods[method](query, 20)})
        _rerank(hits, query, False, sequences=words)
        return [(hit.chunk.id, hit.rerank) for hit in hits]

    pipelines = {
        "scan": lambda q: reranked("scan", q, None),
        "postings": lambda q: reranked("postings", q, sequences),
    }
    for q in queries:
        if pipelines["scan"](q) != pipelines["postings"](q):
            raise ValueError("Reranking changed")
    _, pipeline = timings(pipelines, [(q,) for q in queries], 8)
    return {
        "passages": len(texts),
        "queries": len(queries),
        "queries_sha256": digest(queries),
        "score_vectors_matched": len(queries),
        "rankings_matched": len(queries) * len(LIMITS),
        "rerankings_matched": len(queries),
        "limits": list(LIMITS),
        "timed_limit": 20,
        "passes": 8,
        "build_ms": build,
        "timing": {
            k: {
                "median_build_ms": median(build[k]),
                "median_query_ms": median(times),
                "median_with_reranking_ms": median(pipeline[k]),
                "p95_with_reranking_ms": float(np.quantile(pipeline[k], 0.95)),
                "pass_with_reranking_ms": np.asarray(pipeline[k])
                .reshape(8, -1)
                .sum(axis=1)
                .tolist(),
                "p95_query_ms": float(np.quantile(times, 0.95)),
                "pass_ms": np.asarray(times).reshape(8, -1).sum(axis=1).tolist(),
                "total_query_ms": sum(times),
            }
            for k, times in search.items()
        },
        "median_with_reranking_speedup": median(pipeline["scan"]) / median(pipeline["postings"]),
        "median_query_speedup": median(search["scan"]) / median(search["postings"]),
        "throughput_ratio": sum(search["scan"]) / sum(search["postings"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=paper_corpus.ROOT)
    args = parser.parse_args()
    papers, _ = paper_corpus.manifest()
    report = benchmark(*load(args.root, papers))
    report["papers_sha256"] = digest(papers)
    save(args.output, report)
    print(report["timing"])
    print("Median query speedup", report["median_query_speedup"])
