# Figure explorer

Open **Figures** in the left menu or visit `/#figures`. The dashboard reads your current index. It runs locally without a language model or a Power BI account.

## Explore a paper

1. Choose a document. The list includes documents with indexed visuals. Search by filename, caption, section or type. This search uses the displayed metadata and skips OCR body text.
2. Select a total to browse all visuals, suggested types, images needing review or full-page scans. Each indexed image or scan counts once. A paper can have several separate image crops with the same caption.
3. Select a horizontal bar to see only that type. The totals and bars keep the document and search context so you can switch groups. The gallery, selected image and export follow every filter. Select the bar again to see all suggestions, or use **Reset filters** to start over.
4. Select a thumbnail. Check the full caption and the explanation under the image. The filename opens the original document at the source page for PDFs. Choose **Inspect** for the [spatial overlays and full resolution image](figure_geometry.md).
5. **Export CSV** saves the entire filtered selection across gallery pages. Each row includes the source, version, page, caption, type suggestion, explanation and chunk ID. Keep the file private if your source data is sensitive.

## What a suggestion means

The classifier uses local rules. It recognizes full-page scans, existing structured extractions and explicit caption phrases. For example, a caption that names a framework can suggest an architecture diagram. A caption can describe multiple panels, so check the actual crop.

Where spatial evidence exists, the classifier also looks for these patterns.

| Suggestion | Examples of evidence |
| --- | --- |
| Bar chart | Similar-width PDF rectangles or filled regions of different lengths on a common baseline |
| Line chart | A thin connected trace above a separate printed grid |
| Venn diagram | Overlapping fills matching a legend, or seven curved spaces inside outlines |
| Flowchart | Repeated shapes with numbered steps, or short box edges with small dark marks and labels |

Other supported labels include network diagram, screenshot, matrix and box plot. A mixed figure gets at most one suggestion. **Needs review** includes unmatched images, fragments and decorative graphics. **Page scans** are tracked separately. Coverage counts do not measure accuracy. Suggestions can be wrong and do not identify series values, set membership or arrow direction.

## Data and verification

`GET /figures` returns the current index version and a compact list of visual records from one pinned snapshot. Coordinates and image bytes stay in their existing asset files. The dashboard fetches geometry for inspection on demand. Documents indexed before spatial extraction still support caption rules. Use **Documents → Saved originals → Rebuild** to add spatial evidence where available.

This read-only dashboard leaves ingestion, embeddings, retrieval and answers unchanged. Run `.venv/bin/python -m pytest -q tests/test_figure_types.py tests/test_browser.py` for local checks. The [paired fixtures](visual_rca.md) check type recognition across changes to values, intersections, arrow directions and legend colors. These fixtures are development checks and cannot establish accuracy on new papers.
