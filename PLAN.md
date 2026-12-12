# Delivery plan

Time box 5 hours from 07:16 UTC, 12 Dec 2026. Track evidence and remaining work in STATUS.md.

1. Integration lead · inspect, define Pydantic contracts and lock CPU dependencies (complete).
2. Parallel branches · parser and OCR, immutable retrieval snapshots, reproducible synthetic cases and metrics, browser UI. Lead integrates via a single FastAPI owner with background indexing, LangGraph queries and provider controls.
3. Integration lead · run regression and browser tests, exercise three private test inputs locally, measure isolated synthetic benchmark, verify offline RAGAS integration. Keep uploaded documents and derived text local.
4. Integration lead · report measured results, trace requirements to tests, verify clean install, save Cloud setup and push reviewed milestones to main.

Use the browser UI served by FastAPI to avoid a second process. Offline generation is extractive. No remote calls without configured opt-in. No fabricated baseline or judge scores.

## Initial delivery outcome

All four milestones delivered for local use. See [status](STATUS.md) for checks and [benchmark report](docs/benchmark_report.md) for the initial run and regression measurements. The initial delivery used simulated provider responses. Live cloud text and five judge metrics still require credentials, endpoint access and authorization. The project uses an English embedding model, deterministic reranking and an embedded browser UI. Docker, direct visual embeddings, an independent human baseline and production access control are outside this delivery.

## Next milestones

Keep each milestone independently testable and deliver it in a separate commit.

1. **Local vision (implemented)** — let an explicitly selected Ollama vision model inspect an image in E8. Check arrow direction with identical captions and opposite arrows. Keep E7 available as a text-only control.
2. **CI/CD (implemented)** — [GitHub Actions](.github/workflows/ci.yml) runs lint, tests and the synthetic E7/E8 regression suite on pull requests and main. Successful pushes to main produce a smoke-tested source archive and checksum. Choose a deployment target and rollback procedure before enabling deployment.
3. **A/B testing (implemented)** — [paired runs](README.md#paired-ab-testing) compare retrieval modes on one index and log model identifiers, citations, abstentions, latency, cost and image counts. Separate documents supply the 26 development cases and 10 holdout cases.
4. **Docker (implemented)** — [Compose](README.md#run-with-docker) runs the API and optional Ollama as separate non-root users. The library and model volumes persist across container recreation. CI verifies health, OCR, graceful shutdown and retrieval after restart.
5. **ETL (implemented)** — [document ingestion](docs/etl.md) stages records and visuals, validates them, and publishes traceable chunks. Tests cover duplicates, replacement, deletion, malformed input and rollback.
6. **ELT (implemented)** — [saved originals](docs/elt.md) support deferred processing, versioned rebuilds and restoration. Only published evidence is searchable. Deletion covers the source registry, index and unshared assets.
7. **Chatbot training feasibility** — inventory licensed data, multimodal examples, compute and evaluation costs. Compare a small from-scratch experiment with retrieval and fine-tuning on held-out documents. Keep private uploads out of training without explicit permission. The current benchmark is too small to train a general chatbot.
