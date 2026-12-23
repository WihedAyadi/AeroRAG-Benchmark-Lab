# Step 22 · C++ retrieval on the existing 50 papers

**Median E7 retrieval fell from 5.42 to 2.06 ms with a cached query embedding and from 10.65 to 8.33 ms on a cache miss.** The complete local answer on a miss took 15.55 ms, down from 17.37 ms. C++ produced the same ranked evidence, graph paths, answers and citations in these comparisons.

[Measurements](native.json) · [Benchmark](../../evaluation/native_benchmark.py) · [Implementation](../../native) · [Installation](../../README.md#c-retrieval) · [Architecture](../../docs/architecture.md#native-retrieval)

## CPU results

Times are in milliseconds per query. The speedup divides the Python median by the C++ median. The final column counts questions where C++ had a lower median over six passes. Each row measures a separate operation. The times overlap and should not be added.

| Operation | Python median | C++ median | Speedup | Python p95 | C++ p95 | Faster with C++ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.0561 | 0.0100 | 5.63× | 0.177 | 0.026 | 112/112 |
| Graph search with paths | 1.230 | 0.066 | 18.59× | 4.260 | 0.202 | 111/112 |
| BM25, fusion and reranking | 0.731 | 0.191 | 3.83× | 1.327 | 0.446 | 112/112 |
| E7, query embedding cached | 5.416 | 2.057 | 2.63× | 10.090 | 3.292 | 112/112 |
| E7, query embedding uncached | 10.645 | 8.332 | 1.28× | 18.758 | 13.976 | 108/112 |
| E7 local answer, uncached | 17.370 | 15.554 | 1.12× | 27.898 | 23.426 | 109/112 |

Median index construction across four alternating builds per backend fell from **4.76 s to 2.80 s**. Both read the same verified passage vectors and populated a fresh in-memory Qdrant collection. These times exclude PDF extraction and first-time MiniLM passage encoding. The graph builder produced byte-identical JSON across all eight builds, including sources and edge order.

## What changed

The optional C++17 extension builds the lexical index and the co-occurrence graph. It scores BM25 postings, follows direct and indirect mentions and counts lexical matches and adjacent pairs for reranking. Python still handles Unicode, identifier rules, rank fusion, visual bonuses, reference matching and answers. Both paths use the same ONNX Runtime model and Qdrant configuration. A library can switch backends without a data migration.

E7 requests run three searches concurrently and rerank their combined candidates. Even a large improvement in graph search can save only part of the total time when the query still needs a MiniLM embedding. The full-answer timing includes the local workflow, evidence selection, response and citations. It excludes HTTP, rendering, image inference, remote providers and server startup. A cache miss here runs query inference with the model already loaded.

## Controls and verification

* The runner checks the SHA-256 of every [paper](../../evaluation/data/step19/papers.json) before extracting native page text. The [Step 21](../step21/README.md) split into 1,593 passages and the tokenized queries are unchanged. The 112 inputs comprise the 50 paper titles, their first three normalized terms and 12 fixed probes. All 50 papers are used for performance testing. No model was fitted and the visual router is unchanged.
* The runner compares all 112 BM25 score vectors and all 448 rankings per engine at limits 1, 5, 20 and 100. It checks every graph path and the full E7 candidate lists. It compares the outputs again after every timed pair, including status, reason, answer, evidence and citations for local responses. Any difference stops the run. Relevance and factual accuracy require separate evaluation.
* The first three rows use identical pretokenized terms. E7 receives the raw question, takes 20 results per engine and returns five. Both arms are warmed, and the first backend alternates by question and pass. For a cache miss the benchmark clears the query embedding cache before each call, outside the timer. Each row summarizes 672 observations per backend over the same 112 queries.
* This run used implementation `c5b1665` on Linux x86-64, AMD EPYC 9V74, GCC 14.2, Python 3.12.14, ONNX Runtime 1.32.0, two intra-op threads and one BLAS thread. These are measurements on one host. The C++ speedups should be compared with the Python measurements in this run. Timing ratios from different runs cannot be multiplied.

## Reproduce

Use a C++17 compiler, Python headers and the [existing Step 19 PDFs](../../docs/routing.md#reproduce-the-paper-collection). Keep the native extra on subsequent syncs. Choose a fresh output path. A separate benchmark cache defaults to `.aero/step22`.

~~~bash
uv sync --locked --extra native --python 3.12
.venv/bin/python -m aero.weights
mkdir -p results/local
OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m evaluation.native_benchmark results/local/native.json --passes 6
.venv/bin/python -m pytest -q tests/test_native_backend.py tests/test_native_benchmark.py
~~~

GitHub CI checks both the Python fallback and the compiled extension. It also runs a [four-thread C++ stress test](../../tests/native_retrieval.cpp) with AddressSanitizer and UndefinedBehaviorSanitizer. The paper benchmark runs separately so CI does not need the PDFs.
