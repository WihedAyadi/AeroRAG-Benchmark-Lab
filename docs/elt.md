# ELT guide

Use **ELT** to preserve the original now and decide how to process it later. Use the default [ETL workflow](etl.md) when you want an upload to become searchable as soon as it passes validation. Both paths use the same parser, evidence checks and search indexes.

## Try a rebuild

1. Open **Documents**. Select **ELT · Save original first** and upload a file. Under **Saved originals**, it appears as **Saved only**. The indexed document count stays the same.
2. Select **Transform**. The worker verifies the stored bytes, extracts content and publishes the first searchable version. Open **Source history** to see its file hash and settings.
3. Enter **256** for chunk size and **32** for overlap. Select **Rebuild**. A successful run creates the next document version. The original ID and SHA-256 remain unchanged.
4. Ask the same question again and inspect the citation. Compare the page, quoted passage and correctness. More chunks alone do not imply better retrieval.
5. Save a changed file under the same name using ELT. You can keep searching the previous version until you transform the new original. Select **Restore** on an earlier source to build a new version from its bytes using the selected settings and currently installed parser.

The settings apply to the selected transformation only. Blank inputs use the server defaults, initially 520 tokens with 72 tokens of overlap. Set both values for small chunks. The target accepts 1–4096 and overlap must be nonnegative and strictly smaller. Text segmentation estimates tokens using whitespace. Table rows stay together even if a row exceeds the target.

## What survives a restart

```mermaid
flowchart LR
  E[Extract bytes and compute SHA-256] --> L[Load original and commit source registry]
  L --> S[Saved only]
  S --> T[Transform on request]
  A[Previously indexed original] --> T
  T --> V[Verify checksum and validate records]
  V --> I[Rebuild indexes]
  I --> P[Publish new version and history together]
  P --> A
  V -->|Error| F[Keep original and previous index]
  I -->|Error| F
```

- **Source revision.** The loader checks the supported extension, filename, nonempty input and 32 MiB limit. It stores the exact bytes under their SHA-256. The same name and bytes reuse the same ID. A different name with identical content is rejected. File format and OCR validation happen later, so malformed files can be stored.
- **Transformation.** Each request rechecks the registered ID and checksum before parsing. It uses the current parser, chunk settings and embedding engine. A successful publication records its document version, timestamp, parser revision, chunking, configured OCR language, engine and chunk count. Failed jobs leave the original available and do not advance history. Job progress and errors are kept in memory.
- **Search snapshot.** Each filename has one active version. The catalog ties chunk origins to one source ID, hash and document version. A new snapshot replaces the current one only when indexing succeeds. In-flight queries finish on their pinned snapshot. Rebuilds regenerate derived indexes and may reuse cached embeddings for unchanged text.
- **Older libraries.** Active ETL originals are registered on upgrade. Unknown historical settings remain empty. Rebuilding adds current provenance. Files left unreferenced by earlier app versions are never automatically registered.

History stores build metadata and original bytes. Restore runs the current software again. It does not restore a frozen parser binary or historical search index.

## API example

Run against the local service with an existing file named `parts.csv`. The first request finishes saving the bytes before the transformation is requested.

```sh
base=http://127.0.0.1:8765
original=$(curl -fsS -F file=@parts.csv "$base/originals" | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
job=$(curl -fsS -X POST "$base/originals/$original/transform" \
  -H 'Content-Type: application/json' -d '{"chunk_tokens":256,"overlap":32}' \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["job_id"])')
curl -fsS "$base/ingestion/$job"
curl -fsS "$base/originals"
```

Poll the job until its stage is `ready` or `error`. A 202 response confirms the request was queued. For corpus replay, list `GET /originals`, select only revisions with `active: true`, then submit and await one transformation at a time. This avoids accidentally publishing older or unreviewed revisions. Each publication is independent.

| Route | Effect |
|---|---|
| `POST /originals` | Store a multipart file and return its stable ID. |
| `GET /originals` | List registered revisions, active flags and successful history. |
| `POST /originals/{id}/transform` | Queue a transformation. Omit the body for defaults. |
| `GET /ingestion/{job_id}` | Inspect the pipeline, stage, outcome, timings and published version. |
| `DELETE /originals/{id}` | Discard one inactive original and its history. An active original returns HTTP 409. |
| `DELETE /documents/{doc_id}` | Remove the indexed document and **all registered revisions for that filename**, including pending uploads. |

## Access and deletion

This is a single-user service. Anyone with API access can manage the library. Keep its port private. The registry lists metadata. Only the current document version can be downloaded through the source route, and only currently referenced images can be requested. Unpublished originals cannot supply search evidence.

Deletion removes the catalog references, rebuilds affected search indexes and unlinks registered originals. The app retains images shared with remaining revisions and waits for pinned queries before removing retired images. It does not securely erase backups, browser downloads, old unregistered files, transient caches or job logs. Crashes or filesystem errors may leave unreferenced files. Remove the input from the watched inbox if it should stay deleted. The watcher continues to use ETL and can reimport a file after restart.

To run the focused tests, use `.venv/bin/python -m pytest -q tests/test_elt.py tests/test_browser.py`.
