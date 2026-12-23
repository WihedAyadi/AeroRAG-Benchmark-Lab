# Step 21 · Faster keyword retrieval and reranking

The new index produced the same BM25 scores and result order for all 112 queries against 1,593 passages from the existing 50 papers. Median keyword search with fusion and lexical reranking fell from **13.53 ms to 0.85 ms** on this CPU. Indexing took about 99 ms longer.

[Measurements](sparse.json) · [Reproduction code](../../evaluation/sparse_benchmark.py) · [Index](../../aero/sparse.py) · [Integration](../../aero/retrieval.py)

| Measured stage | Original | Indexed | Change |
| --- | ---: | ---: | ---: |
| Median BM25 index build | 719.95 ms | 818.55 ms | 13.7% longer |
| Median BM25 query | 3.613 ms | 0.111 ms | 32.5× faster |
| 95th percentile BM25 query | 9.786 ms | 0.300 ms | 96.9% lower |
| Median BM25, fusion and lexical reranking | 13.533 ms | 0.848 ms | 15.9× faster |
| 95th percentile with fusion and reranking | 21.667 ms | 1.751 ms | 91.9% lower |

## How it works

The original BM25Plus scorer scanned every passage for each query term and sorted all passage scores. The new index stores document positions and precomputed contributions for each term. The zero-delta BM25Plus formula gives absent terms zero weight. Repeated terms contribute in the original query order.

A per-query score array keeps concurrent readers independent. Selection partitions scores at the requested cutoff and takes tied passages in the same order as the original stable sort. The reranker retains token order from indexing to avoid repeatedly parsing the same text. Identical words share strings within each index snapshot. A rebuild replaces the snapshot with its new vocabulary and sequences.

This trades extra index construction and storage for lower query cost. Allocating and reading the score array still scales with passage count. Dense search, graph traversal, document parsing, network calls and answer generation are outside these latency measurements. The benchmark provides no estimate of end-to-end answer latency or relevance gains.

## Reproduction

With the locked environment and the [Step 19 paper files](../../docs/routing.md#reproduce-the-paper-collection) in place, run from the repository root with an unused output path.

~~~bash
mkdir -p results/local
.venv/bin/python -m evaluation.sparse_benchmark results/local/sparse.json
.venv/bin/python -m pytest -q tests/test_sparse.py tests/test_sparse_benchmark.py tests/test_retrieval.py
~~~

The benchmark checks each PDF hash and splits native page text at 520 whitespace tokens with overlap 72. Queries comprise the 50 titles, the first three normalized terms of each title and 12 fixed probes including repeats and missing terms. This is a parity and CPU benchmark. It uses the full corpus and has no learned parameters.

The runner compares all 112 complete score arrays, all 448 rankings at limits 1, 5, 20 and 100, and the 112 reranked lists at limit 20. Any mismatch stops the run. Timing covers four builds per method and eight passes per query at limit 20, alternating which method runs first. Both sides receive identical pretokenized queries. The combined path fuses a single BM25 list before reranking. Measurements vary with hardware and load.
