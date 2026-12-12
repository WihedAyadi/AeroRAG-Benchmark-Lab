# AeroRAG benchmark report · 12 December 2026

## Evidence correction

E7 and E8 now pass 26/26 on the reviewed development set. Both pass 10/10 on a separate synthetic library now used for regression checks. See the [current local results](../results/latest/report.md) and [root cause analysis](evidence_rca.md).

## Historical baseline before the correction

**Dense search is the simplest starting point for this corpus.** E1 and E8 each solved 23 of 26 tasks. E1 had a shorter median search time and better reciprocal rank. The extra stages in E8 expose graph paths, retries and image evidence for review. This exercise found no task-success gain from those stages. No conclusion about industrial savings follows from these measurements.

## Design

All runs used the same 26 synthetic Kite exhibit questions, 12 current documents, 13 chunks, top 5, up to 20 candidates per engine and an 8,000-character context budget. The source generator creates its own fictional records and diagrams. The corpus has four identifier cases, five semantic, three multi-hop, three table, three image, two scan, one conflict, one update and four out of scope. A previous status record is replaced before scoring. Each answerable case maps from a filename and a manually specified support fragment to exactly one chunk per required source. Ambiguous or missing matches, missing reference values and unexpected modalities fail the run. Labels are author-defined and lack independent expert adjudication.

The initial run at Git revision [28cb17b](https://github.com/WihedAyadi/AeroRAG-Benchmark-Lab/tree/28cb17b/results/latest) scored 19/26 for E1 and E8. Reviewing the failures led to general changes to short paragraph extraction, missing attribute and actor checks, and handling parallel revisions. Separate development fixtures exercise those rules in test_lab.py. The table below is a **regression rerun on the same cases**. It is not an independent test of generalization. The three privately supplied papers were kept out of the benchmark. In a separate retrieval smoke check, the expected paper ranked first with valid citation output on nine queries across 64 pages (three prompts × three modes). No answer accuracy label was assigned to those papers.

## Results

| Mode | Configuration | Solved / 26 | Recall@5 | MRR | Median search ms | Median answer ms |
|---|---|---:|---:|---:|---:|---:|
| E0 | LLM only | N/A | N/A | N/A | N/A | N/A |
| E1 | Dense | 23 | 1.000 | 1.000 | 0.639 | 1.363 |
| E2 | BM25 | 21 | 1.000 | 0.977 | 0.154 | 0.780 |
| E3 | Graph | 21 | 0.955 | 0.909 | 0.124 | 0.696 |
| E4 | Dense and BM25 | 23 | 1.000 | 1.000 | 0.767 | 1.446 |
| E5 | E4 plus graph | 23 | 1.000 | 0.977 | 0.807 | 1.480 |
| E6 | E5 plus reranking | 23 | 1.000 | 1.000 | 0.943 | 1.607 |
| E7 | E6 plus correction | 23 | 1.000 | 0.932 | 1.047 | 1.817 |
| E8 | E7 plus visual preference | 23 | 1.000 | 0.943 | 1.044 | 1.880 |

The 208 scored queries used local extracts. No cloud keys were configured. All 26 E0 records explicitly say unavailable. No cloud generation, vision calls or paid judging took place. Estimated API spend was USD 0. Provider-reported costs and model token rates are unavailable. Hardware and staff costs were outside scope.

**How to interpret success.** The answer must contain every reference value, cite every required chunk and have valid citation IDs. Negative cases require abstention. A passing quote may contain extra information. Retrieval metrics exclude the four negatives. E8 precision@5 was 0.236 (fixed denominator five), hit rate 1.000 and NDCG 0.957 on 22 questions. Five results cover much of a 13-chunk corpus. Perfect recall here is a low bar. The supporting excerpt check averaged 0.974 across cited E8 responses, while all citation IDs were valid. Neither verifies logical entailment.

**Failure analysis.** E8 found the source but abstained on Q05 (noise reduction), Q06 (visibility through the cover) and Q18 (zone on the diagram). Paraphrases and the generic visual wording did not clear the lexical and similarity gate. It abstained on all four unanswerable cases, yielding precision 4/7, recall 4/4 and F1 0.727 for abstention. Images scored 2/3 and scans 2/2 using OCR. The graph can locate related records, but association is not causation. Rewriting also displaced useful evidence in the ranking, visible in E7 versus E6 MRR. Compare larger unseen sets before relaxing the gate.

## Performance and coverage

Single client, fixed order, Linux x86-64, Python 3.12.14, four CPU cores of quota, 32 GiB memory limit. Sampled peak RSS was 404 MiB. Fresh indexing includes model initialization. The first batch of 26 question embeddings took 47.44 ms. Original question embeddings were warm for all modes, and rewritten queries cached on demand. The following are in-process measurements. Browser, network and human review time are excluded.

| Boundary | n | Mean ms | P50 ms | P95 ms |
|---|---:|---:|---:|---:|
| E8 retrieval through selection, summed across passes | 26 | 1.270 | 1.044 | 2.123 |
| E8 first streamed extract or abstention | 26 | 2.072 | 1.856 | 3.301 |
| E8 validated answer | 26 | 2.094 | 1.880 | 3.317 |
| E8 solve including automated verification, successes only | 23 | 1.989 | 1.799 | 2.927 |
| Ingest to searchable publication including one replacement | 13 | 76.925 | 15.124 | 296.494 |

The solve distribution excludes failures, so its median can be lower than the overall answer median. P95 uses nearest rank and is sensitive to a single slow case. Parallel stage durations overlap. Ingestion averaged 14.0 pages/s and 14.0 chunks/s. E8 processed 476 queries/s over the summed query durations, excluding scoring. This tiny warm run is not a load test. In a separate [live OCR update](../results/latest/live.json), 19 probes saw Silver and the next saw Amber after 354.49 ms. Publication took 349.71 ms. No probe saw a mixed version.

[RAGAS 0.3.9](judge.md) measured ID precision 0.307 and recall 0.994 over 176 answerable retrieval rows and semantic similarity 0.388 over 148 answered rows. Its ID precision denominator is the number of unique returned IDs. Similarity compares long cited quotes with short references. No local metric reported an error. Five LLM judge metrics remain pending. Multimodal judging is unsupported.

See the [archived measurements for the baseline above](https://github.com/WihedAyadi/AeroRAG-Benchmark-Lab/tree/8a93b498c3d300d06957aa13c1e1619c8dc519fe/results/latest). Follow the [README](../README.md) to rerun. Next, freeze the current rules and collect unseen cases with independently reviewed evidence and a timed human baseline.
