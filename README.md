# AeroRAG Benchmark Lab

Search technical documents, inspect the original evidence and compare nine retrieval and generation configurations. The default workflow runs on a CPU, quotes the source and requires no API key. This single-user research demo cannot authorize aircraft maintenance.

![Assistant with the seeded fictional library](docs/initial.png)

## Run locally

Use Python 3.12, [uv](https://docs.astral.sh/uv/), Tesseract with English data and optionally system Chromium for the browser test. On Debian or Ubuntu the OCR packages are `tesseract-ocr tesseract-ocr-eng`. Run from the repository root.

```sh
uv sync --frozen --system-certs --python 3.12
.venv/bin/python -m aero.weights
.venv/bin/python -m aero.seed
.venv/bin/uvicorn aero.api:app --host 127.0.0.1 --port 8765
```

Open the local server on port 8765. The first setup downloads and checks the MiniLM model. The optional seed command fills an empty library with 12 synthetic files. Stop the server before running a second owner of the same library. Use `AERO_ROOT` to switch libraries and place stable files in its `inbox/` directory for automatic import. The default root is `.aero/demo`. The browser accepts PDF, DOCX, TXT, Markdown, CSV, PNG and JPEG up to 32 MiB each. Upload the same filename to replace a document.

## Verify and measure

```sh
.venv/bin/pytest -q
.venv/bin/python -m evaluation.run
.venv/bin/python -m evaluation.judge
.venv/bin/python -m evaluation.live
```

The benchmark creates a temporary library. These commands refresh [the measured artifacts](results/latest/report.md). Use `--output results/local/trial` on the runner for a separate run, then pass its queries.jsonl path to the judge. Local E0 is explicitly unavailable. The optional [provider adapters](docs/providers.md) and [RAGAS judges](docs/judge.md) require explicit authorization and configuration. No live paid call was tested.

The synthetic regression run scored **23/26** for both dense E1 and multimodal E8. Median warm search times were **0.64 ms** and **1.04 ms** respectively. The initial run scored 19/26 before failure review. Image results use OCR and captions. These measurements exclude network and human review time. See the [analysis and limitations](docs/benchmark_report.md), [architecture and demo](docs/architecture.md) and [requirements traceability](docs/business_requirements.md).

![Measured benchmark dashboard](docs/results.png)

## Résumé en français

AeroRAG permet de comparer la recherche sémantique, lexicale et par graphe sur des documents techniques. L’utilisateur peut vérifier chaque extrait dans sa source et examiner les échecs. Sur 26 cas synthétiques rejoués après correction, la recherche sémantique seule et la chaîne multimodale ont chacune réussi 23 cas. Le tableau de bord permet de comparer qualité, temps de réponse et coût avant de choisir une solution à tester sur un corpus plus large.
