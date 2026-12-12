# Architecture and demo

```mermaid
flowchart TD
  A[Browser upload or stable inbox file] --> B[Single background worker]
  B --> C[Hash, native text, tables and OCR]
  C --> D[Versioned chunks and PNG assets]
  D --> E[Build candidate index]
  E --> F[Atomic catalog replacement]
  F --> G[Pin snapshot per request]
  Q[Question] --> G
  G --> H[MiniLM and Qdrant]
  G --> I[BM25]
  G --> J[NetworkX links]
  H --> K[Rank fusion and optional rerank]
  I --> K
  J --> K
  K --> L{Sufficient evidence?}
  L -->|Retry available| M[Rewrite within snapshot]
  M --> G
  L -->|No| N[Abstain]
  L -->|Yes| P[Quote or opted-in text or vision model]
  P --> R[Stream then validate citations]
  R --> S[Browser and inspector]
  N --> S
  T[Isolated benchmark and RAGAS] --> U[Files and dashboard]
```

A single FastAPI process serves the plain browser client, API and server-sent events. No second database owner is needed. Use the interactive API schema at `/docs`. Jobs expose their latest stage and timings. The watcher requires two matching size and modification-time observations a second apart. The UI polls while the worker parses. Repeated content under the same name is idempotent. A duplicate under another name is rejected. The JSON catalog is the authoritative recovery record. Original files and PNGs are addressed by SHA-256. Rebuilding indexes on changes trades write speed for atomic publication and simple deletion. Readers retain their original snapshot until completion.

Parsing favors native text and preserves original PDF block order. Scans use the text layer if available or Tesseract. Table and caption detection is heuristic. Chunks target 520 whitespace tokens and 72 overlap within sections. The CPU model is the English [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) model under Apache 2.0. The [pinned distribution](https://www.npmjs.com/package/@xcidos/genesis-memory-model) supplies the ONNX file and tokenizer only. Setup verifies the archive and both files. The encoder pools token states across 256-token windows and normalizes the vectors. Cache keys include the model and input. Restarts reconstruct Qdrant Local in memory from checksum-verified passage vectors.

BM25Plus uses zero delta and retains identifiers. Graph edges mean observed co-occurrence with source IDs. Traversal expands one hop through named terms. Fusion sums 1/(60 + rank) per engine. Reranking uses lexical coverage, identifier weighting and adjacent terms. E8 favors linked images on visual questions. LangGraph checks term overlap, identifier presence and dense similarity with a few conservative field checks. It can expand the query with linked codes and retry once by default. Scores are uncalibrated. There is no web search, learned cross-encoder, visual embedding model or community summarization. Local extracts are streamed in word-sized pieces. Inspect the final event for validation and verify the cited original.

## Three-minute walkthrough

1. Run the README setup. Choose **Part lookup**, inspect SN-731 and its source. Reuse the question in E1 and E8. Compare ranks and latency under **Inspector**.
2. Choose **New question** and **Diagram search**. Open the image citation and compare Bay Delta with the printed label. The local mode retrieves recognized words.
3. Ask “Where is showcase KL-000?” in E7. Inspect the bounded retry and abstention.
4. Upload a text file named `demo.txt` containing “Synthetic showcase KL-000 is in Hall Lime.” Watch the job become ready and repeat the question. Replace Lime with Plum in the same file and upload again. Confirm the newer citation, then delete the document.
5. Open **Benchmarks**. Compare E1 with E8, review failed cases, and export the CSV. This view shows the isolated synthetic run, independent of the interactive library.
