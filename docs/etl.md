# How AeroRAG imports a document

Default uploads and stable inbox files use the same extract, transform and load (ETL) pipeline. One job handles one document. A bad file in a group of uploads does not undo successful jobs for other documents.

```mermaid
flowchart TD
    A[Browser upload or watched inbox] --> B[Stage a bounded copy and hash its bytes]
    B --> C{Already indexed?}
    C -->|Same name and current parser| D[Unchanged]
    C -->|Other name| E[Reject duplicate]
    C -->|New, changed or parser upgrade| F[Extract records and temporary images]
    F --> G[Normalize text and validate records]
    G --> H[Build candidate indexes]
    H --> I[Install verified files and replace catalog]
    I --> J[New searches use the new version]
    F -->|Error| K[Discard job and keep previous version]
    G -->|Error| K
    H -->|Error| K
    I -->|Commit fails| K
```

## Follow one table through the pipeline

Save these two lines as `parts.csv` in an empty test library's inbox or upload the file in Documents.

```csv
component,mass,finish
housing HX-240,62 g,matte
```

1. **Extract.** AeroRAG copies the bytes into a temporary directory and computes SHA-256 while copying. It validates the filename and the 32 MiB limit. It checks for duplicates before doing expensive work. The CSV reader keeps the header and cells together. PDF and DOCX readers can also emit text, tables and visual records with source locations.
2. **Transform.** AeroRAG normalizes Unicode to NFC and converts line endings to LF. It preserves numbers, units, quoted commas and empty cells. It checks CSV row widths, page references, bounding boxes, chart series widths and PNG checksums. Each valid record becomes a search chunk with a stable ID within its document version. The original file remains byte-for-byte unchanged.
3. **Load.** AeroRAG builds a candidate index for the active collection, including dense vectors, BM25 and the entity graph. It installs the original and referenced images by hash and replaces the catalog atomically. A query already in progress keeps its previous snapshot. Subsequent queries see the new document.

Ask **What mass is listed for housing HX-240?** Open the citation, inspect the table and expand **Source details**. Compare the displayed SHA-256 with `sha256sum parts.csv` on your original file.

| Next action | Result |
|---|---|
| Upload the same bytes under the same name | **Unchanged**. The document and index versions stay fixed when the parser is current. |
| Upload those bytes under a second name | The job fails during extraction and identifies the existing file. |
| Change the row to `housing HX-240,71 g` | Validation fails because the finish column is missing. The previous 62 g answer remains searchable. |
| Change it to `housing HX-240,71 g,` | The trailing comma explicitly marks an empty finish. **Replaced** publishes version 2. A new question can retrieve 71 g. |
| Delete the document | The next snapshot omits its chunks. The original link for the retired document version stops working. Reimporting the name starts a new version. |

## Read the job and evidence

- `POST /documents` accepts a multipart file and returns a job ID. Rejected uploads such as empty files can fail immediately with HTTP 400. Accepted jobs return HTTP 202 and continue in the background.
- Poll `GET /ingestion/{job_id}` until `stage` is `ready` or `error`. `phase` shows the current or last ETL stage. `outcome` is `indexed`, `replaced`, `unchanged` or `failed` when finished. The document version and counts describe the published document, even after a failed replacement.
- `extract_ms`, `transform_ms` and `load_ms` include their component timings. Skipped phases have no timing. `processing_ms` includes queue time. Recent job events are held in memory.
- `GET /documents` returns the source hash, version, parser revision, warnings and chunk counts by modality. A table can span several chunks. Counts describe chunks, not distinct objects.
- In a query result, `evidence[].chunk.origin` records the original SHA-256, parser revision, one-based record number and method. The record number identifies the extracted chunk in document order. Use the page, section, bounding box and caption when available to locate evidence. `asset_id` identifies the rendered PNG separately from the source file.

## Limits and recovery

Visuals may use native text, OCR, a caption or the filename. Matching a checksum confirms the bytes. It cannot establish that an OCR digit, figure label or graph interpretation is correct. Check the original, especially when a warning appears.

Existing catalogs remain readable. Use [ELT rebuild](elt.md) to add the new provenance fields to older documents. A parser upgrade publishes one replacement version. Deduplication compares file bytes, so two different encodings can produce distinct documents even if their rendered images are shared.

The catalog is the recovery point. Normal job failures discard temporary files and roll back newly installed files. A process crash can leave unreferenced files. Restart rebuilds the search index from the committed catalog. Replaced versions leave active retrieval and their registered originals remain available for replay. Deleting an indexed document removes all its registered revisions and unshared images. Older unregistered files may remain on disk. This operation does not securely erase data. Remove an inbox copy too if you want to prevent future automatic reimport.

Run `.venv/bin/python -m pytest -q tests/test_etl.py tests/test_lab.py tests/test_api.py` to exercise the import and recovery checks.
