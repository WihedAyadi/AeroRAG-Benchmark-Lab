# Kite synthetic benchmark

2026-12-12T19:53:00.048883+00:00

Single client. Original question embeddings warm. Unavailable modes are excluded.
Search and answer are medians in ms. Solve includes verification for successes only.
Cost is estimated provider USD. See summary.csv for sample sizes, means and P95.

| mode | n | recall | mrr | ndcg | success | search_p50_ms | answer_p50_ms | solve_p50_ms | usd_per_query |
|---|---|---|---|---|---|---|---|---|---|
| E0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| E1 | 26 | 1.000 | 1.000 | 0.996 | 0.885 | 0.612 | 1.279 | 1.330 | 0.000 |
| E2 | 26 | 1.000 | 0.977 | 0.983 | 0.808 | 0.151 | 0.731 | 0.774 | 0.000 |
| E3 | 26 | 0.955 | 0.909 | 0.921 | 0.808 | 0.096 | 0.644 | 0.694 | 0.000 |
| E4 | 26 | 1.000 | 1.000 | 0.996 | 0.885 | 0.726 | 1.436 | 1.499 | 0.000 |
| E5 | 26 | 1.000 | 0.977 | 0.983 | 0.885 | 0.708 | 1.382 | 1.432 | 0.000 |
| E6 | 26 | 1.000 | 1.000 | 1.000 | 0.885 | 0.880 | 1.588 | 1.629 | 0.000 |
| E7 | 26 | 1.000 | 1.000 | 1.000 | 1.000 | 0.892 | 1.693 | 1.753 | 0.000 |
| E8 | 26 | 1.000 | 1.000 | 1.000 | 1.000 | 1.322 | 2.289 | 2.345 | 0.000 |

Document processing P50 was 26.99 ms across 13 ingestion jobs including one update.

A successful answer contains all reference values and cites every required chunk with valid IDs. E0 bypasses citations. Out-of-scope questions require abstention. These checks do not assess reasoning, contradictions, unsupported extra claims or full citation entailment.

Ranking uses unique chunk IDs, binary relevance and a fixed precision denominator of five. NDCG uses logarithmic discount. Only answerable retrieval cases enter ranking averages. Abstention is the positive class for out-of-scope detection. Blank cells mean unavailable or undefined, not zero.

Citation validity measures membership of unique cited IDs in retrieved evidence. Relevance checks membership in the labeled set. Local quotation support checks that cited lines appear in the source chunk and include the manually specified answer or linking fragment for that chunk. It checks excerpt fidelity and relevance, not logical entailment. Uncited responses are excluded from these averages.

Mean and median use observed samples. P95 uses nearest rank. TTFT includes streamed abstention messages. Stage durations overlap. Throughput excludes benchmark bookkeeping and scoring. RAM is sampled after each query.

Local output is extracted text. Image and scan scores measure OCR evidence. They cannot establish vision or LLM quality. No productivity or population-level inference is warranted from this small synthetic sample.

See categories.csv for visual and other slices, queries.jsonl for failures and manifest.json for stage distributions. Run evaluation.judge separately for RAGAS.
