# Architecture and demo

```mermaid
flowchart TD
  R[ELT upload] --> O[Save immutable source revision]
  O -->|Transform or rebuild on request| B
  A[Default upload or stable inbox file] --> B[Single background worker]
  B --> C[Extract staged text, tables and visuals]
  C --> D[Transform and validate versioned chunks]
  D --> E[Load candidate index and verified assets]
  E --> F[Atomic catalog replacement]
  F --> G[Pin snapshot per request]
  Q[Question] --> G
  G --> W{Explicit count comparison?}
  W -->|Supported E7 or E8 request| X[Match two rows in one numbered table]
  X -->|Unique integer counts| Y[Subtract and cite rows]
  X -->|Ambiguous or missing| N
  Y --> R
  W -->|General retrieval| H[MiniLM and Qdrant]
  W --> I[BM25]
  W --> J[NetworkX links]
  H --> K[Rank fusion and optional rerank]
  I --> K
  J --> K
  K --> C1[Link numbered figures to source discussion]
  C1 --> V[Select passages within provider budget]
  V --> L{Sufficient evidence?}
  L -->|Retry available| M[Rewrite within snapshot]
  M --> G
  L -->|No| N[Abstain]
  L -->|Yes| P[Quote or opted-in text or vision model]
  P --> R[Stream then validate citations]
  R --> S[Browser and inspector]
  N --> S
  T[Isolated benchmark and RAGAS] --> U[Files and dashboard]
```

See the [ETL walkthrough](etl.md) for validation and the [ELT guide](elt.md) for replay, history and deletion. A single FastAPI process serves the plain browser client, API and server-sent events. No second database owner is needed. Use the interactive API schema at `/docs`. Jobs expose their latest stage and timings. The watcher requires two matching size and modification-time observations a second apart. The UI polls while the worker parses. Repeated uploads under the same name are idempotent for the current parser. Explicit transformations always create a new version on success. A duplicate under another name is rejected. The JSON catalog is the authoritative recovery record. Original files and PNGs are addressed by SHA-256. Rebuilding indexes on changes trades write speed for atomic publication and simple deletion. Readers retain their original snapshot until completion.

Parsing favors native text and preserves original PDF block order. Scans use the text layer if available or Tesseract. Table and caption detection is heuristic. Chunks target 520 whitespace tokens and 72 overlap within sections. The CPU model is the English [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) model under Apache 2.0. The [pinned distribution](https://www.npmjs.com/package/@xcidos/genesis-memory-model) supplies the ONNX file and tokenizer only. Setup verifies the archive and both files. The encoder pools token states across 256-token windows and normalizes the vectors. Cache keys include the model and input. Restarts reconstruct Qdrant Local in memory from checksum-verified passage vectors.

BM25Plus uses zero delta and retains identifiers. An [inverted index](../results/step21/README.md) stores each term’s contribution and reuses token order during reranking. Ties at the candidate cutoff follow passage order. Graph edges mean observed co-occurrence with source IDs. Traversal expands one hop through named terms. Fusion sums 1/(60 + rank) per engine. Reranking uses lexical coverage, identifier weighting and adjacent terms. E8 favors linked images on visual questions. LangGraph checks term overlap, identifier presence and dense similarity with a few conservative field checks. It can expand the query with linked codes and retry once by default. Scores are uncalibrated. There is no web search, learned cross-encoder, visual embedding model or community summarization. Local extracts are streamed in word-sized pieces. Inspect the final event for validation and verify the cited original.

E7 and E8 recheck weak English action paraphrases against individual sentences. The selected quotation and the prompt retain the original chunk ID. For unnumbered visual lookups with low literal coverage, one recognized visual must contain the remaining subject and field terms. Numbered figure checks take precedence. See the [root cause analysis](evidence_rca.md) for the thresholds, negative tests and limits.

## Graphs and charts

For an explicit figure number in E7 or E8, the retriever looks for a matching caption and links figures to a passage mentioning that figure in the same document version. A discussion may appear on another page. The passage and image retain separate IDs and page references. A tie between matching figures prompts abstention. Text-only answers use printed labels and descriptions. Exact numeric coordinates absent from the selected evidence trigger abstention. The evidence check tests number presence, so it cannot prove that a number describes a specific point. Configured E8 vision providers can still inspect the original image.

For raster images up to four megapixels, the local extractor looks for solid, saturated, upright grouped bars sharing a baseline. It requires two to six distinct colors with matching swatches in a horizontal legend below the bars, repeated color order, consistent widths and regularly spaced categories. It uses Tesseract word positions to associate dark printed numbers, categories and series. Every value must be positive, and height per printed unit must stay within eight percent of the median across bars. Geometry serves as a cross-check only. Missing, ambiguous or low-confidence labels disable structured extraction for that image. Other graphics retain the normal OCR and caption fallback. Scans with a native text layer use that layer.

The citation preview shows the original image and its OCR grid for comparison. The local Ollama validator flags decimal values outside the named rows on direct score or series lookups. It cannot verify every series assignment or a computed comparison. In particular, stacked bars, log scales, overlapping labels and multiple panels require checking the original. Re-uploading older PDFs, DOCX files or images with the same name upgrades their extraction once.

## Screenshots and diagrams

E7 and E8 scope a single numbered figure to its captioned image and passages that mention it in the same document version. Repeated references to panels of the same figure can appear together. A second passage can supply missing terms when a diagram explanation spans chunks. Each source keeps its page and citation. A diagram without a detected image or matching caption may only have ordinary text evidence.

For screenshots, Tesseract word boxes allow pairing a left-aligned **Name** or **Label** column (including names ending in `_Label`) with the adjacent **Weight**, **Score** or **Rank** column. The extractor requires 2–30 distinct labels, one numeric value per line and OCR confidence of at least 70 for the cells. It checks a printed “Top N” header when detected and preserves ties in source order. The raw OCR stays searchable. Questions naming the metric get the paired rows in place of the raw OCR, excluding neighboring IDs. A clipped grid or a missing requested metric value can trigger abstention. An ambiguous layout falls back to ordinary OCR. Check the original for wrapped labels, missing cells and OCR errors.

When a PDF contains drawing paths or text inside an embedded image, the parser renders the composite region to retain overlaid labels and connectors. If ordinary OCR finds little text, it also tries sparse OCR. Pure vector figures without an underlying image still depend on surrounding text.

For raster diagrams up to four megapixels, the parser looks for separate saturated blocks with dark text. It groups confident OCR words inside each block and requires at least three multiword labels. The labels are unordered evidence. Arrows, dependencies and the sequence of steps need independent evidence from the text or visual inspection. White backgrounds, thin outlines, small annotations and overlapping shapes can prevent label recovery.

## Local vision

The opt-in `ollama_vision` provider uses the local Ollama chat API on loopback. Both the provider menu and generation check the configured model tag in the local inventory and require the vision capability from `/api/show`. Cloud tags and remote entries are rejected. A failed check or an unreadable selected image produces an error without switching providers. The original `ollama` provider always sends text.

E8 prioritizes an unambiguous numbered figure and can route that image to the local model even when its caption alone cannot answer the question. Structured screenshot and bar chart checks still apply. The provider sends the first available image in the final prompt alongside the selected text. It identifies the image by its source number. Other modes and E8 prompts without a visual use text alone. The inspector shows the image count and marks the selected source. The benchmark CLI accepts `--provider ollama_vision --modes E7 E8`. Compare the retrieved evidence too, since E8 can rank images differently.

For color questions about a numbered diagram, the local E8 prompt can also include measured fills alongside the recognized block labels. The parser measures median RGB in each block and reports its hex value and approximate hue family only when at least 60% of pixels are within 24 levels per channel of the median and the difference between the largest and smallest median channels is at least 70. White, gray and mixed regions often have no measurement. The original image remains available for checking these estimates.

Only local PNG assets up to 8 MB and 16 megapixels are eligible. The adapter bounds the longer side to 1,024 pixels, preserves aspect ratio and sends the PNG as base64 in the user message. It reserves an additional 2,048 context tokens for one image, bringing the requested context to 6,144 tokens. Actual image token use depends on the model. Small symbols and fine lines may disappear during resizing. Citation membership does not verify a visual interpretation.

## Structured tables

For native PDF text, the parser looks for a numbered caption above three horizontal rules that bound the header and body. It uses horizontal gaps in the left-aligned header to assign words to columns. A line with no first-column key continues the preceding row. Every batch keeps its caption, table number, column names, rows, page, bounding box and chunk ID. The original paragraphs remain searchable. Other layouts use the existing PyMuPDF detector. Scanned pages, spanning labels, merged cells and multi-page tables can still require manual review.

In E7 and E8, explicit table and row identifiers bring matched rows forward with the header intact. An explicit count difference between two named labels uses a local calculation when a matching numbered table is available. The calculation searches the pinned snapshot across chunk boundaries. It requires two unique cells in one key or label column and a single Count column with whole numbers. It never sums incidental mentions in descriptor columns. Ambiguous matches, missing values and rows exceeding the evidence budget lead to abstention. Percentages, ratios and open-ended interpretation use the regular retrieval path.

The citation preview displays a scrollable grid for intact tables. It shows the actual text excerpt when the provider budget clipped a row. Catalogs from older versions remain readable. Re-uploading a PDF parsed with the previous version refreshes it once through normal atomic ingestion.

## Evidence for small local models

E7 and E8 give extra weight to the exact table or figure requested. Matching keeps the kind and number together so that "Fig.2" can match "Figure 2" without rewarding "Figure 12" simply because the same paragraph contains a 2.

For an unnumbered question with a strong first result, E7 and E8 omit weak distractors without lexical overlap or graph paths. Image content gets an exemption from this filter only when the model can inspect pixels. Plain Tesseract output uses the full block, paragraph and line key to preserve line boundaries between adjacent labels. Earlier libraries can use **Saved originals → Rebuild** to apply the new OCR layout. If two excerpts match distinct question terms and share a code absent from the question, the text prompt asks for a separate citation for each fact. A single OCR source gets a label-preservation instruction. Numbered charts and local vision retain their specific prompts. Only the model can supply generated citations. No missing sources are appended to a response.

When the full result set exceeds the local Ollama budget, E7 and E8 distribute the available space across up to four ranked sources. Each successive source gets a smaller share. A short caption leaves more space for the remaining passages. Overlapping windows compete on query terms, adjacent term pairs and numbered references. Each selected passage is a contiguous substring of its original chunk and keeps the chunk ID, page and asset link. The final UTF-8 byte check includes the serialized prompt. The evidence gate, model and citation validator see the same selected text.

This trades depth in the first chunk for coverage of multiple sources. A window can still omit a distant qualification or table header. Inspect the original page when interpreting numeric or conflicting claims. The validator flags a model response that mixes an answer with the abstention marker as invalid. The evidence threshold tests topical overlap and a valid citation establishes source membership. Neither check establishes that the cited text supports the entire answer.

## Three-minute walkthrough

1. Run the README setup. Choose **Part lookup**, inspect SN-731 and its source. Reuse the question in E1 and E8. Compare ranks and latency under **Inspector**.
2. Choose **New question** and **Diagram search**. Open the image citation and compare Bay Delta with the printed label. The local mode retrieves recognized words.
3. Ask “Where is showcase KL-000?” in E7. Inspect the bounded retry and abstention.
4. Upload a text file named `demo.txt` containing “Synthetic showcase KL-000 is in Hall Lime.” Watch the job become ready and repeat the question. Replace Lime with Plum in the same file and upload again. Confirm the newer citation, then delete the document.
5. Open **Benchmarks**. Compare E1 with E8, review failed cases, and export the CSV. This view shows the isolated synthetic run, independent of the interactive library.


## Native retrieval

The optional [C++17 extension](../native/retrieval.cpp) builds and searches the lexical and graph indexes. Python still normalizes identifiers and Unicode text, identifies the entities in each clause, runs Qdrant and MiniLM, fuses rankings, applies citation and visual rules, and produces the response. ONNX Runtime already executes inference in native code.

* **BM25Plus** stores term contributions and the document offsets in posting lists. Each query uses a private accumulator, visits query terms in their original order and partially sorts touched documents by descending score and ascending offset. The build disables floating-point contraction and fast math to preserve the reference arithmetic.
* **Lexical reranking** stores sorted unique token IDs and adjacent token pairs per passage. The extension counts distinct query matches by binary search. The same Python code resolves numbered references, computes final scores and handles ties for either backend. A reference alias adds coverage without inventing a word pair.
* **Graph construction** records ordered mentions and undirected edges directly in C++. Both builders keep all direct mentions, pair only the first 24 entities per clause and require a named occurrence in the clause for an edge. Both enforce the same limit of one million references. The extension emits the full NetworkX node-link format for provenance, including all sources in insertion order, before reducing the in-memory index.
* **Graph traversal** keeps direct mentions and the first 12 named neighbors in stable IDF order. For each seed, direct mentions are credited first. Each neighbor contributes up to 32 destinations with the existing discount, at most once per destination and seed. A second walk formats up to six evidence paths for returned passages. Serialized graph provenance stays unchanged.

The extension owns its index data and takes no raw pointers to Python buffers. Query methods release the Python interpreter lock after copying arguments. Each call has separate scratch storage. The index is immutable once built and follows the same snapshot lifetime as the library. Replacing a document rebuilds the index. No compiled binary or separate native data file needs to travel with a library.

For installation and backend selection, see [C++ retrieval](../README.md#c-retrieval).
