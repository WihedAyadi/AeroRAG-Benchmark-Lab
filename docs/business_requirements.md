# Business requirements and validation

## Decision to support

A maintenance engineer needs to find the source of a statement quickly. A quality engineer needs to reproduce it, including its revision and units. A knowledge manager needs to replace an outdated document without interrupting search. The business decision is which retrieval strategy warrants a pilot and what still needs human review. The lab uses fictional exhibition records. It cannot approve maintenance actions or establish aviation compliance.

## Workflow

The assumed current workflow is to locate a candidate manual, search several files, visually check diagrams, compare revisions and record the supporting passage. We did not time that workflow. The proposed workflow starts with an approved set of documents. The user asks a question, opens the cited evidence and checks the original page. They escalate missing evidence or conflicting revisions to the document owner. A qualified human determines applicability and records any decision in the authorized system. In parallel, the knowledge manager replaces stale files, checks ingestion warnings and reruns evaluation before adopting a retrieval change.

## Traceability matrix

Acceptance thresholds below are lab checks. A failure indicates work needed before a pilot.

| ID | User story or constraint | Acceptance check and KPI | Evidence |
|---|---|---|---|
| FR1 | As a knowledge manager I can import a document from the browser or inbox. | All seven format families parse. Each job terminates with searchable status or visible error. | test_parser.py, test_api.py, ingestion.jsonl |
| FR2 | As an engineer I can verify an identifier, value or unit. | The three table cases return the exact reference with valid citations. | categories.csv, queries.jsonl Q13–15 |
| FR3 | As a reviewer I can check visual evidence. | A visual citation opens the indexed image. Record image and scan success separately. | test_browser.py, test_files_sse_and_sources, Q16–20 |
| FR4 | As a reviewer I can trace competing versions. | Both values and source IDs appear for the conflict case. Review the originals before choosing a revision. | test_missing_field_and_short_revisions, Q21 |
| FR5 | As a knowledge manager I can replace or retire a file. | No mixed version in simultaneous probes. A failed import leaves the old version intact. Old source URLs become unavailable. | test_atomic_while_ingesting, test_files_sse_and_sources, live.json |
| FR6 | As a quality engineer I can compare modes and inspect failures. | Every mode has a row, including explicit unavailable status. The exported CSV matches the evaluated artifact. | test_browser_walkthrough, summary.csv, report.md |
| FR7 | As an engineer I need missing facts called out. | Measure all four negative cases separately and report false abstentions. Reject invented citation IDs. | test_lab.py, test_evaluation.py, Q23–26 |
| NFR1 | Bound interactive wait and correction effort. | Warm median search below 500 ms in this fixture. At most one retry by default, two maximum. Measure time through validation. | test_correction_bounds, manifest.json |
| NFR2 | Preserve cost control and privacy. | Default queries never request cloud generation. Stop on insufficient budget or repeated rate limits. | test_providers.py, test_judge.py, providers.md |
| NFR3 | Preserve provenance across restarts. | Hash inputs, version changes and restore the same evidence IDs. Reject stale or corrupted cached vectors. | test_recover, test_persisted_vectors_validate_order_and_checksum |

## Assumptions and risks

- This is a single-user prototype. Anyone with service access can read and change the library. Use an isolated instance with synthetic or approved public material. There is no per-document authorization. A pilot requires identity, access filtering before retrieval, audit controls and a retention policy including caches, snapshots and backups.
- Removing a document retires it from active search and downloads. Files in the original and asset stores may remain on disk. Remove an inbox source before retiring it or it can be imported at startup. Local history can still show past responses. Close the service before disposing of a library.
- OCR and table inference can lose symbols or units. Version sequence records ingestion order for a filename. It cannot decide which revision is approved. The graph records co-occurrence. Neither scores nor valid IDs certify correctness.
- Providers can receive question text, excerpts, metadata and images when explicitly selected. Only enable them for approved content. Review pricing and ledger holds. The network policy must permit the chosen endpoint.
- Proposed next validation is a blinded set of unseen documents and queries, paired manual and assisted trials, randomized order and an independent reviewer. Track successful tasks, wrong confident answers, time through verification, cost per verified task and reviewer disagreement. No manual baseline or productivity benefit has been measured.
