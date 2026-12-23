# AeroRAG Benchmark Lab

Search technical documents, inspect the original evidence and compare nine retrieval and generation configurations. The default workflow runs on a CPU, quotes the source and requires no API key. This single-user research demo cannot authorize aircraft maintenance.

![Assistant with the seeded fictional library](docs/initial.png)

## Run with Docker

With Docker Engine and Compose v2, run from the repository root. The first build downloads the locked Python dependencies, English Tesseract and checksum-verified MiniLM weights. You can use the app without installing Python or uv on the host.

```sh
docker compose up --build -d --wait
curl -fsS http://127.0.0.1:8765/health
```

Open [AeroRAG](http://127.0.0.1:8765) and upload a document. In Codespaces, open port 8765 from **Ports** and keep its visibility private. If another app uses this port, set `AERO_PORT=8766` in your shell or project `.env`. This single-user app has no authentication. Compose publishes only the API on host loopback and keeps paid providers disabled.

The API runs as UID 10001 with a read-only filesystem, temporary scratch space and a writable `library` volume mounted at `/data`. The library starts empty and is separate from a native install. Use one API process per volume. The Docker build excludes local uploads, `.env`, caches and local experiment outputs. It includes the three dashboard files from `results/latest`, so keep those synthetic.

### Optional Ollama in Docker

```sh
docker compose --profile ollama up --build -d --wait
docker compose --profile ollama exec ollama ollama pull qwen3:4b
curl -fsS http://127.0.0.1:8765/health
```

Refresh the app and select **qwen3:4b**. The optional service shares the API's loopback interface. Leave port 11434 unpublished. Models installed on the host are separate from the container's `models` volume. Set `AERO_OLLAMA_MODEL` or `AERO_OLLAMA_VISION_MODEL` in `.env` to select other installed models, then rerun the profile command. The health check verifies the service. The app lists a model only after installation.

### Optional llama.cpp in Docker

Use an instruction-tuned GGUF readable by container UID 1000. Add its absolute path as AERO_GGUF in the project .env or export it in your shell. The [optional Compose file](compose.llama.yaml) mounts that file read-only and runs a pinned CPU server as an unprivileged user. It shares the API's loopback interface. No model port is published.

~~~sh
export AERO_GGUF=/absolute/path/to/chat.gguf
docker compose -f compose.yaml -f compose.llama.yaml up --build -d --wait
curl -fsS http://127.0.0.1:8765/health
~~~

Select **llama.cpp · aerorag**. The overlay configures the model name and port. Set AERO_LLAMA_THREADS, AERO_LLAMA_UBATCH and AERO_LLAMA_FLASH to override the four threads, microbatch of 128 and Flash Attention used here. The pinned image uses llama.cpp b13642. The [native CPU measurements](results/step23/README.md) use b13665. Recheck performance on your own host. To stop both services and preserve the library, run `docker compose -f compose.yaml -f compose.llama.yaml down` with the same model path set.

### Stop and restart

```sh
docker compose --profile ollama down
docker compose up -d --wait
```

Use `--profile ollama` on startup too if you want the model service. Normal shutdown preserves both named volumes. Adding `--volumes` to `down` deletes their contents. For diagnostics, run `docker compose --profile ollama logs --tail 50`.

CI runs `.venv/bin/python -m scripts.check_docker` in a disposable project. It checks OCR, shutdown and cited retrieval after recreating the API container, and validates the private Ollama configuration without downloading an LLM.

## Run locally

Use Python 3.12, [uv](https://docs.astral.sh/uv/), Tesseract with English data and optionally system Chromium for the browser test. On Debian or Ubuntu the OCR packages are `tesseract-ocr tesseract-ocr-eng`. Run from the repository root.

```sh
uv sync --frozen --system-certs --python 3.12
.venv/bin/python -m aero.weights
.venv/bin/python -m aero.seed
.venv/bin/uvicorn aero.api:app --host 127.0.0.1 --port 8765
```

Open the local server on port 8765. The first setup downloads and checks the MiniLM model. The optional seed command fills an empty library with 12 synthetic files. Stop the server before running a second owner of the same library. Use `AERO_ROOT` to switch libraries and place stable files in its `inbox/` directory for automatic import. The default root is `.aero/demo`. The browser accepts PDF, DOCX, TXT, Markdown, CSV, PNG and JPEG up to 32 MiB each. Upload the same filename to replace a document.

While an answer is running, click **Stop** or press **Escape** to cancel the request. AeroRAG closes the model connection and marks any partial text as unverified. You can reuse the question or keep typing a new one. A paid provider may still charge for work already performed.

### C++ retrieval

Docker builds the C++17 extension and runs it automatically. For a local install with a C++17 compiler and Python development headers, run the following from the repository root. Keep `--extra native` on subsequent syncs to retain the extension.

~~~bash
uv sync --locked --extra native --python 3.12
.venv/bin/python -c 'from aero.native import load_backend; print(load_backend("cpp").__file__)'
~~~

Rebuild or restart the application after changing the installation. The `retrieval_backend` field of `GET /health` reports `cpp` or `python`. Set `AERO_RETRIEVAL_BACKEND=python` to force Python for a comparison. Setting it to `cpp` requires the extension at startup. The default `auto` uses Python if the extension is absent. Both paths read the same existing library and use the same ranking policy.

### Local text generation with llama.cpp

AeroRAG can connect directly to a local [llama-server](https://github.com/ggml-org/llama.cpp/releases). Install a CPU build appropriate for your host and use an instruction-tuned GGUF. The following example uses the tested Qwen3 4B Instruct profile. Run the server in its own terminal with the model path adjusted for your machine.

~~~bash
llama-server -m /path/to/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --host 127.0.0.1 --port 18086 --alias aerorag --no-webui \
  -c 4096 -np 1 -ngl 0 -t 4 -b 512 -ub 128 -fa on --reasoning off
~~~

Set `AERO_LLAMA_CPP_MODEL=aerorag` in the project `.env` and restart the local AeroRAG API. Select **llama.cpp · aerorag** in the model menu or send `"provider":"llama_cpp"` to the query API. A blank model disables discovery. For another loopback port, set `AERO_LLAMA_CPP_PORT`. If the server requires authentication, set `AERO_LLAMA_CPP_API_KEY` to its dedicated key. Keep the server private and use a key on a shared host.

The app verifies the configured alias in `GET /v1/models` before sending a question to `POST /v1/chat/completions`. It streams text and checks the final citations. E8 passes extracted text, captions and OCR to this provider. Use the local vision provider for image input. Extracts stays the default, and neither local text server requires a paid provider. The llama.cpp connection is restricted to the same loopback interface as the API.

## Follow a document through ETL

By default, uploads and stable inbox files go through extraction, transformation and loading automatically. In **Documents**, expand **Stage timings** for a recent job. A failed replacement leaves the last working version searchable. Open a citation and expand **Source details** to check the file hash, record number, extraction method and parser version. Use **Rebuild** on older documents to add these details.

The [ETL walkthrough](docs/etl.md) uses a two-line CSV to demonstrate duplicate detection, a failed replacement, a valid update and deletion. It also explains the API fields, visual checks and file retention.

## Save originals and rebuild with ELT

In **Documents**, choose **ELT · Save original first** before uploading. Files stay under **Saved originals** until you click **Transform**. To try a different split, enter a chunk size and overlap, then click **Rebuild**. The same controls work for documents previously indexed with ETL.

**Source history** shows the checksum and successful transformations. **Restore** creates a new searchable version from earlier source bytes. Deleting an indexed document also deletes all registered originals for its filename. To discard just one inactive source, use its own trash button. See the [ELT walkthrough and API](docs/elt.md).

## Check a table

Upload a PDF and select E7 or E8. For a PDF already in the library before the table upgrade, upload the same file under its original name once to refresh the index. Open an answer citation to inspect the extracted cells and follow **Open original** to verify the PDF page.

For a numbered table with a **Count** column, try `In Table 12, which has more votes, "oak" or "maple"? Calculate the difference.` Use quotes around multiword labels. For supported comparisons the engine shows `local/table-counts` and computes the difference directly from two unique rows, even when a model is selected. It declines ambiguous matches. Other questions continue through the selected provider. See [table layout and limitations](docs/architecture.md#structured-tables).

## Check graphs and charts

Re-upload previously indexed documents with their original filenames once to refresh chart extraction. In E7 or E8, name one numbered figure and ask about a category or the meaning of the marks. Try `In Figure 3, what do the node colors and line thickness indicate?` or `In Figure 6, what are the values for East in both series?` Open a citation to compare extracted labels against the original chart. A **Related chart** link identifies the visual when the answer cites only the discussion.

Local processing supports a [limited set of labeled grouped bar charts](docs/architecture.md#graphs-and-charts). The app reads printed values with Tesseract. Network and line plot explanations come from the author's text. Check the original for unlabelled points or ambiguous graphics.

## Check screenshots and diagrams

Rebuild older files under **Saved originals**. Choose E7 or E8, name one figure and use the printed column name. For example, ask `In Figure 9, what are the shortlist scores in descending order?` For supported screenshots the citation opens the original image and a grid of OCR label and value pairs. Check ties, decimal points and missing rows against the image.

For a process diagram, try `In Figure 3, which methods are shown in the processing blocks?` A **Related figure** link opens the image when only the discussion is cited. The text model reads extracted labels and the author's explanation. Verify arrows and connections visually. See [supported layouts](docs/architecture.md#screenshots-and-diagrams).

## Use local vision in E8

Run Ollama on the same host as AeroRAG. With a running Ollama server and the project dependencies installed, stop the previous API process and run the following in the repository root.

```sh
ollama pull gemma3:4b
ollama show gemma3:4b
AERO_OLLAMA_VISION_MODEL=gemma3:4b .venv/bin/uvicorn aero.api:app --host 127.0.0.1 --port 8765
```

Confirm that `ollama show` lists **vision**. Select **Vision · gemma3:4b** and **E8** in the app. Ask `In Figure 3, which boxes do the arrows from the central block lead to?` Open **Inspect retrieval** to see which image the local model received. Check small labels, arrowheads and inferred connections against the citation.

The API accepts `"provider":"ollama_vision"`. E8 attaches the first image in the final evidence. If no image is retrieved, the same model answers from text alone. Use E7 with that provider to compare text-only evidence. The ordinary **ollama** option stays independent. To keep vision enabled after a restart, set `AERO_OLLAMA_VISION_MODEL` in your local `.env`. Existing indexed images work immediately. To refresh OCR line boundaries or add measured block colors to older diagrams, select **Rebuild** under **Saved originals**.

Open **Figures** (`/#figures`) for the [interactive figure explorer](docs/figure_explorer.md). Filter by document, search captions, select a suggested type, inspect images that need review and export the filtered rows as CSV. Confirm or correct a label in the selected image panel. Choose **Reviewed → Export CSV** for reviewed examples. The library retains labels on restart. The dashboard requires no model. The [offline classifier](docs/figure_explorer.md#train-a-figure-classifier-offline) trains on saved reviews and compares predictions with the current rules on held-out papers. [Compare frozen encoders](docs/figure_explorer.md#compare-frozen-image-encoders-on-new-papers) on a separate set of documents.

Open a figure citation to [inspect spatial evidence](docs/figure_geometry.md). The preview can show OCR boxes, line and fill candidates, PDF path bounds and a full-resolution image. Rebuild older uploads under **Documents → Saved originals** to generate the extra files. The model still receives the original indexed image within its provider budget.

For the [visual evidence benchmark and root cause analysis](docs/visual_rca.md), run `.venv/bin/python -m evaluation.visual_rca --output results/local/visual-baseline`. Four paired tests change the artwork while keeping the question and caption fixed. CI records figure selection and answer scores separately. Add `--provider ollama_vision` with a fresh output directory to test an installed local vision model.

With the vision tag configured in the shell or in `.env`, run `.venv/bin/python -m evaluation.vision` to check two opposite arrows in a temporary library. The check requires identical text prompts, two correct directions and image citations. It calls your local model and can take several minutes on CPU. See [image limits and routing](docs/architecture.md#local-vision).

## Use Qwen3 4B in GitHub Codespaces

Run AeroRAG in the same Codespace as Ollama. Keep Ollama's port 11434 private. If `ollama list` already shows `qwen3:4b`, the server can reload the model automatically after its idle timeout. Otherwise install it with `ollama pull qwen3:4b` on a running local Ollama server. Run the setup commands above, then open **Ports → 8765 → Open in Browser**. Select **qwen3:4b** in the provider menu. **Extracts** remains the default.

Try **Part lookup** and open the citation for SN-731. For a direct generation check use E0. The following check runs in a second terminal in the same Codespace.

```sh
curl -fsS http://127.0.0.1:8765/health
curl -fsS http://127.0.0.1:8765/query -H 'Content-Type: application/json' \
  -d '{"mode":"E0","provider":"ollama","question":"What is 6 times 7? Reply with the number alone."}'
```

The health response should include `"ollama_model":"qwen3:4b"`. Check the returned model, answer and token usage. The native Ollama adapter disables thinking, requests a 4,096-token context and reserves 384 output tokens. For long prompts, E7 and E8 [select relevant passages across several sources](docs/architecture.md#evidence-for-small-local-models) before enforcing a conservative UTF-8 byte limit. The **ollama** provider receives text, including OCR, extracted chart values and captions. Numbered citations in the stream resolve to chunk IDs in the validated response. No API key or paid-provider flag is needed. A different installed text model can be selected with `AERO_OLLAMA_MODEL` before launching the server.

For a separate CPU benchmark run `.venv/bin/python -m evaluation.run --provider ollama --modes E0 E1 E7 --output results/local/qwen`. This generates 78 answers or abstentions and can take time. The checked-in scores use extractive answers. Automated Ollama tests simulate HTTP responses. A separate single-paper CPU check used Qwen3 4B Instruct 2507 via local Ollama. The offline LLM judge still requires a separate supported provider.

## Verify and measure

```sh
.venv/bin/pytest -q
.venv/bin/python -m evaluation.run
.venv/bin/python -m evaluation.judge
.venv/bin/python -m evaluation.live
```

The benchmark creates a temporary library. These commands refresh [the measured artifacts](results/latest/report.md). Use `--output results/local/trial` on the runner for a separate run, then pass its queries.jsonl path to the judge. E0 is unavailable with the default extractive provider. The optional [provider adapters](docs/providers.md) and [RAGAS judges](docs/judge.md) require explicit authorization and configuration. No live paid call was tested.

On the synthetic development set, the local extractive provider solved **26/26** with E7 and E8 and **23/26** with dense E1. E7 and E8 previously scored 23/26. The [root cause analysis](docs/evidence_rca.md) explains the three recovered cases and the separate Qwen3 evaluation. The same questions guided the corrections. Image results use OCR and captions. These measurements exclude network and human review time. See the [analysis and limitations](docs/benchmark_report.md), [architecture and demo](docs/architecture.md) and [requirements traceability](docs/business_requirements.md).

![Historical benchmark dashboard before the evidence corrections](docs/results.png)

The screenshot shows the earlier baseline. The running dashboard reads the [current synthetic measurements](results/latest/report.md).

## Paired A/B testing

Compare two retrieval modes (E1–E8) with one provider. The default compares E7 and E8 locally. Use the 26 reviewed development cases for tuning. The CLI split named `holdout` uses 10 questions on six different synthetic documents in its own temporary library. It exposed two follow-up issues during the [evidence review](docs/evidence_rca.md). Treat it as a second regression set and reserve new documents for independent evaluation.

```sh
.venv/bin/python -m evaluation.ab --a E7 --b E8
.venv/bin/python -m evaluation.ab --a E7 --b E8 --split holdout
```

Both modes get the same question, reference, evidence budget and index version. The first mode alternates by question after warming question embeddings. E0 has a different citation rule and is excluded. Use `--provider ollama` for the configured local text model or `--provider ollama_vision` for the same vision-capable model in both modes. Only E8 can send images. The default `local` provider uses OCR and quoted excerpts. Paid providers require [explicit configuration](docs/providers.md) and can incur charges for both arms.

Each run creates a timestamped directory in `results/local/ab/`. Use `--output` to choose a new or empty directory.

- `report.md` shows the cases won by each mode and the cases both passed or failed. Positive B − A means a higher value for B. Lower latency and cost are preferable.
- `pairs.csv` puts the two outcomes, citations and timings side by side. `queries.jsonl` keeps the full answers, retrieved evidence and execution order.
- `comparison.json` records paired metrics, model identifiers, configuration, source hashes and machine details. Each metric uses only questions with values on both sides. The latency change is the median of per-question differences. Cost covers provider charges only.

Provider errors or an index change stop the run without publishing a partial comparison. The sample is small and timings vary. Inspect the individual cases before drawing conclusions. CI publishes the local holdout comparison in the GitHub Actions run summary and the checks artifact.

## Continuous integration and delivery

[GitHub Actions](.github/workflows/ci.yml) checks pull requests targeting `main`, pushes to `main` and manual runs. It uses local extractive answers, a temporary synthetic library and no paid providers. Each of E7 and E8 must pass all 26 cases, including four correct refusals. An incorrect answer on any case fails the check. Test and benchmark reports are available for 14 days.

To reproduce the checks, install Node.js, English Tesseract and Chromium or Google Chrome, then run these commands from the repository root.

```sh
uv sync --locked --python 3.12
.venv/bin/python -m aero.weights
.venv/bin/ruff format --check aero evaluation tests scripts
.venv/bin/ruff check aero evaluation tests scripts
node --check aero/static/app.js
.venv/bin/python -m pytest -q --junitxml=results/local/tests.xml
.venv/bin/python -m evaluation.run --provider local --modes E7 E8 --output results/local/ci
.venv/bin/python -m evaluation.regression results/local/ci/queries.jsonl
```

After a successful push to `main`, the workflow packages the verified commit and smoke-tests the unpacked homepage, health endpoint and benchmark dashboard. Download the `aerorag-<commit>-<attempt>` artifact from the run within 30 days. Unzip it and run `sha256sum --check *.tar.gz.sha256` before extracting the source archive. It includes the lockfile and synthetic dashboard data. Install dependencies and model weights as described above. To build the same package locally from committed files, run `bash scripts/package.sh results/local/release` in a Git checkout. Automatic deployment remains disabled pending a target and rollback plan.

## Step 23 · Local inference

The [runtime benchmarks and commands](results/step23/README.md) cover direct llama.cpp generation, comparison with Ollama and ONNX Runtime settings for MiniLM. On 22 synthetic E7 requests that reached all three servers, median response time was 7.44 s for tuned llama.cpp, 8.40 s for Ollama and 9.26 s for automatic llama.cpp. All three passed the same 24 of 26 quality checks. On the four-core CPU allocation, the selected GGUF configuration processed 46.3 prompt tokens per second and generated 12.4 tokens per second in llama-bench. Four MiniLM threads reduced median embedding time from 3.98 to 2.67 ms with identical vectors. Use the tuners on your hardware before applying these settings.

## Step 22 · C++ retrieval

The [paired benchmark on 50 papers](results/step22/README.md) found identical results across 112 queries. With [C++ enabled](#c-retrieval), median E7 retrieval fell from 5.42 to 2.06 ms for cached query embeddings and from 10.65 to 8.33 ms for new ones. A complete local answer on a cache miss took 15.55 ms, down from 17.37 ms.

## Step 21 · Keyword search and reranking

The [inverted index benchmark](results/step21/README.md) checks identical scores and ordering on 1,593 passages. Median BM25 retrieval with fusion and lexical reranking went from 13.53 ms to 0.85 ms. Index construction took about 99 ms longer. The timings cover the keyword path only.

## Step 20 · Visual cascade

The [offline visual cascade](docs/routing.md#20--calibrated-visual-cascade) combines image, caption and text similarity signals. In the [15-paper regression check](results/step20/README.md), automatic accuracy rose from 68.6% to 91.4% with three referrals in each run. The remaining errors involved flowcharts and architecture diagrams.

## Step 19 · Visual routing

[Reproduce the offline reward search](docs/routing.md#19--optimize-visual-routing-rewards) using 50 CC BY scientific papers. The [held-out evaluation](results/step19/README.md) compares the frozen visual router with six controls on 15 papers. The optimized router made 24 correct calls, 11 errors and 3 referrals across 38 AI-labeled figures. Live routing remains unchanged.

## Résumé en français

AeroRAG permet de comparer la recherche sémantique, lexicale et par graphe sur des documents techniques. L’utilisateur peut vérifier chaque extrait dans sa source et examiner les échecs. Sur 26 cas synthétiques rejoués après correction, la recherche sémantique seule et la chaîne multimodale ont chacune réussi 23 cas. Le tableau de bord permet de comparer qualité, temps de réponse et coût avant de choisir une solution à tester sur un corpus plus large.

See [adaptive routing experiments](docs/routing.md) for visual error analysis, calibration, review feedback, LinUCB simulation and paired retrieval policy evaluation.
