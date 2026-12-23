"""Compare uncached E7 search with two and four MiniLM threads on the locked papers."""

import argparse
import gc
import os
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from aero import embedding
from aero.models import Chunk, QueryConfig
from aero.retrieval import Index
from evaluation import paper_corpus
from evaluation.routing_audit import save
from evaluation.sparse_benchmark import passages, questions


def benchmark(root, directory):
    papers, _ = paper_corpus.manifest()
    queries = [QueryConfig(question=q, mode="E7") for q in questions(papers)]
    chunks = [
        Chunk(id=f"c{i}", document_id=k, filename=k + ".pdf", version=1, page=n, text=t)
        for i, (k, n, t) in enumerate(passages(root, papers))
    ]
    reference = {}
    samples = {2: [], 4: []}
    with closing(Index(chunks, directory, backend="cpp")) as index:
        for threads in [2, 4, 4, 2, 2, 4, 4, 2]:
            with patch.dict(os.environ, AERO_ONNX_THREADS=str(threads), AERO_ONNX_SPIN="1"):
                embedding._model.cache_clear()
                embedding._cache.clear()
                gc.collect()
                index.search(queries[0])
                times = []
                for i, config in enumerate(queries):
                    embedding._cache.clear()
                    start = perf_counter_ns()
                    hits = index.search(config)[0]
                    times.append((perf_counter_ns() - start) * 1e-6)
                    if reference.setdefault(i, hits) != hits:
                        raise ValueError(f"Evidence changed for query {i}")
                samples[threads].append(times)
                print(threads, np.median(times), flush=True)
    embedding._model.cache_clear()
    return {
        n: {
            "median_ms": float(np.median(times)),
            "p95_ms": float(np.quantile(times, 0.95)),
            "pass_ms": [sum(v) for v in times],
        }
        for n, times in samples.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=paper_corpus.ROOT)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    with TemporaryDirectory() as tmp:
        save(args.output, benchmark(args.root, Path(tmp)))
