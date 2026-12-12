# Delivery plan

Time box 5 hours from 07:16 UTC, 12 Dec 2026. Track evidence and remaining work in STATUS.md.

1. Integration lead · inspect, define Pydantic contracts and lock CPU dependencies (complete).
2. Parallel branches · parser and OCR, immutable retrieval snapshots, reproducible synthetic cases and metrics, browser UI. Lead integrates via a single FastAPI owner with background indexing, LangGraph queries and provider controls.
3. Integration lead · run regression and browser tests, exercise three private test inputs locally, measure isolated synthetic benchmark, verify offline RAGAS integration. Keep uploaded documents and derived text local.
4. Integration lead · report measured results, trace requirements to tests, verify clean install, save Cloud setup and push reviewed milestones to main.

Use the browser UI served by FastAPI to avoid a second process. Offline generation is extractive. No remote calls without configured opt-in. No fabricated baseline or judge scores.

## Outcome

All four milestones delivered for local use. See [status](STATUS.md) for checks and [benchmark report](docs/benchmark_report.md) for the initial run and regression measurements. Provider adapters have mocked coverage only. E0, live cloud text, pixel interpretation and five judge metrics remain unverified without credentials, endpoint access and authorization. The project uses an English embedding model, deterministic reranking and an embedded browser UI. Docker, direct visual embeddings, an independent human baseline and production access control are outside this delivery.
