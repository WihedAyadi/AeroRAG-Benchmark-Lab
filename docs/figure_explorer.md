# Figure explorer

Open **Figures** in the left menu or visit `/#figures`. The dashboard reads your current index. It runs locally without a language model or a Power BI account.

## Explore a paper

1. Choose a document. The list includes documents with indexed visuals. Search by filename, caption, section or type. This search uses the displayed metadata and skips OCR body text.
2. Select a total to browse all visuals, pending suggestions, images without suggestions, full-page scans or reviewed entries. Each indexed image or scan counts once. A paper can have several separate image crops with the same caption.
3. Select a horizontal bar to see only that type. Totals keep the document and search context. **Reviewed** and **Type suggested** show bars within that group. The remaining views show all known types. The gallery, selected image and export follow every filter. Select the bar again to clear the type filter, or use **Reset filters** to start over.
4. Select a thumbnail. Check the full caption and the explanation under the image. The filename opens the original document at the source page for PDFs. Choose **Inspect** for the [spatial overlays and full resolution image](figure_geometry.md).
5. **Export CSV** saves the entire filtered selection across gallery pages. Each row includes the source, version, page, caption, type suggestion, explanation and chunk ID. Keep the file private if your source data is sensitive.

## Review a label

Open **Figures → Type suggested** and select a thumbnail. Use **Inspect** to compare the source and overlay. Close the preview to record a decision.

- **Confirm label** accepts the displayed suggestion.
- Choose a different **Human label** and select **Save label** to correct a suggestion. For **Needs review**, choose a label from scratch. **Decorative** covers logos and similar graphics. Leave ambiguous images unreviewed.
- In a filtered queue, a saved item moves to **Reviewed** and the next available item takes its place. Under **All visuals** the reviewed item stays selected. In **Reviewed**, select another label and choose **Update label**, or use **Clear review** to restore the automatic result.

Progress covers the current document and search. A confirmation agrees with the suggestion at review time. A correction changes an existing suggestion. A newly labeled image had no suggestion. These counts describe the latest decision per visual. A review changes the displayed type, chart counts, filters and exports. It leaves the automatic suggestion and explanation available.

Choose **Reset filters → Reviewed → Export CSV** for all reviewed examples. The CSV includes the human label, effective type, decision, UTC timestamp, suggestion at review, current suggestion, asset ID and source reference. Image bytes stay in the library. While the document is active, its PNG is available at `/assets/{asset_id}`.

### Storage and collaboration

The library shares one current decision per visual across browsers. There are no reviewer accounts or audit history. Each save updates the library catalog atomically. Restarting AeroRAG retains the labels. Editing an old revision from another tab prompts a refresh. A rebuild of the same source bytes carries a label forward only if the page, modality, image hash, crop and caption match uniquely. Replacing a document with different bytes or deleting it clears its active reviews. Export them first if you need a record.

`GET /figures` supplies the allowed labels and each row's original `kind` and nullable `review`. Submit `PUT /figures/{chunk_id}/review` with `{"label":"Line chart","expected_revision":0}` for a first review. For later edits use the row's current `review.revision` and set `label` to `null` to clear it. Missing or retired visuals return 404, conflicts return 409 and invalid requests return 422. The separate `review_version` counter lets the dashboard refresh independently of the retrieval index.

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

Reviewing a label can change the selected spatial reader. It leaves the retrieval index and model weights unchanged. Run `.venv/bin/python -m pytest -q tests/test_figure_types.py tests/test_figure_reviews.py tests/test_browser.py` for local checks. The [paired fixtures](visual_rca.md) check type recognition across changes to values, intersections, arrow directions and legend colors. These fixtures are development checks and cannot establish accuracy on new papers.


## Before training a classifier

Review both suggested and unclassified figures across papers. Keep examples from the same paper together and check asset IDs across papers for duplicates before making a holdout set. Track precision and recall per type, including missed suggestions, on papers kept out of development. If a type occurs in only one paper, gather more sources before claiming generalization. Evaluate chart values and diagram relations separately using the paired visual benchmark.

## Reading a figure

**Inspect** requests a spatial reading for the active image. The automatic type selects the reader unless you supplied a human label. A label alone cannot establish a value. The local **Extracts** provider can answer supported numbered figure questions in E7 and E8 with a citation to the selected image. Other providers retain their existing generation paths. This works with previously stored geometry and requires no new embedding.

For a single grouped vertical bar plot, the reader checks the baseline, repeated series colors, legend keys and category positions. It reports printed values when the bar heights agree. A consistent linear axis with a zero tick allows estimates marked ≈. Without calibration it reports pixel heights for relative comparisons only. Try “Which series has the tallest bar for 2024 in Figure 1 of the education survey?” Mixed panels, stacked bars and error bars need manual verification.

For a line chart with a printed numeric grid, the reader locates cell boundaries, then checks positional text or runs bounded cell OCR. Ask for a named series at one or more coordinates, or for its net change between two coordinates. Explicit estimates use linear interpolation between adjacent printed points only. Missing endpoints, extrapolation and plots without a supported grid are excluded. An estimate between years is a mathematical interpolation and may have no physical meaning for annual totals.

For three intersecting circular outlines, **Show fitted circles** displays the measured boundaries A, B and C in order of horizontal center. The table reports isolated printed counts by exact membership. A count inside A and B alone excludes the center. Ask “How many papers lie in the intersection of all three domains in Figure 2?” Blank or unreadable regions do not imply zero. The reader cannot infer the meaning of each circle from a detached legend.

Flowcharts use straight connectors between separated filled or outlined blocks. The reader checks the stroke along each connector and looks for a flared tip at just one end. **From** and **To** show observed edges. Try “In Figure 2 of the sheet metal tooling paper, which step follows Design review and precedes Manufacturing of components?” Multiple possible neighbors, curved or elbow connectors and densely overlapping nodes may prevent a reliable reading. OCR can misspell a label. Verify it against the image.

Architecture diagrams use connected horizontal and vertical strokes between component boxes. The reader measures arrowheads at the ends of each connector. It accepts simple branches and merges, and skips connections with ambiguous tips or multiple sources and multiple destinations. Try “Which components are downstream of Textual representation by VSM in Figure 3 of Xu?” Use “What feeds …?” for the reverse direction. The table lists only detected direct relationships. Compare the result with the image, especially where wires cross or labels repeat.

## Train a figure classifier offline

Use a library with saved **Human label** decisions. Use a new output directory for each run. Replace `.aero/demo` with your active library root if different. Run from the repository root while the library is stable.

```bash
.venv/bin/python -m evaluation.train_visual train --root .aero/demo --output results/local/figures-v1
.venv/bin/python -m evaluation.train_visual predict results/local/figures-v1/model.json example.png
```

The trainer requires two or more types, each reviewed in at least two independent paper groups. It keeps one example per identical PNG, rejects conflicting labels, and groups papers linked by shared reviewed images. It checks each eligible asset against its stored hash. Classes seen in just one group appear under `excluded_types`. Near-duplicates with different bytes still need manual checking.

For a low-cost CPU baseline, the trainer measures aspect ratio, ink, color variation and horizontal and vertical edges on a 96 × 96 image. It pools features over a 4 × 4 grid to limit the number of parameters. Standardization puts the features on a common scale. Logistic regression uses balanced class weights to reduce the influence of common types and L2 regularization (inverse strength 0.1) to limit overfitting. These are starting settings. Filenames, captions, rule suggestions and prior predictions never enter the feature vector.

Each evaluation fold fits its own scaler and classifier with one paper group held out. **report.json** lists held-out predictions by figure ID, per-type precision and recall, a confusion matrix (rows are reference types, columns are predictions) and the current rules' accuracy on those same images. The rules may already have been developed on those papers. Inspect misses and compare on fresh papers before deploying a model.

**model.json** contains numeric parameters from a final fit on all eligible images. The prediction command accepts a PNG or JPEG and returns scores across the trained types. It will assign scores even to an unfamiliar image. This is a type prediction only. It cannot verify an extracted number or relationship. The offline commands leave the dashboard, reviews and reader selection unchanged.

For a separate experiment, `train --pilot-labels path/to/labels.json` with the same root and output flags accepts a JSON object mapping active figure IDs to type names. This selects only that file and marks both artifacts as `external-pilot`. Never count pilot labels as human reviews. Keep artifacts private, especially reports containing figure IDs.

## Compare frozen image encoders on new papers

Keep a separate set of papers for the final test. Create two private JSON objects mapping active figure IDs to reference type names, one for training and one for testing. Use **Figures → Export CSV** to locate the IDs. Assign the test labels before inspecting predictions. Record who labeled each set and why images were omitted. Keep AI annotations separate from the dashboard's human decisions.

The comparison keeps the encoders fixed and trains one class-balanced logistic regression per feature set. Each scaler and classifier sees only the training rows. The original 77-feature pixel model uses the same estimator. The dashboard rules can also read captions and PDF geometry. They operate without training and may return a type outside the benchmark classes.

| Output name | Frozen image encoder | Input and features | ONNX distribution |
| --- | --- | --- | --- |
| dino | DINOv2 Small | 224 px, 384 values from the first token | [yichuSpace](https://github.com/yichuSpace/yichu-expert-components/releases/tag/expert-onnx-v1) |
| clip | CN-CLIP ViT-B/16 | 224 px, 512 values | [filmroll-models](https://github.com/seanyao/filmroll-models/releases/tag/models-v1) |
| siglip | SigLIP 2 Base | 256 px, 768 values | [siglip2-base-onnx](https://github.com/arbaaz360/siglip2-base-onnx/releases/tag/models-siglip2-base-v3) |

These are third-party ONNX exports. Check upstream licenses before redistribution. The optional fetch downloads about 592 MiB from GitHub releases into `.aero/models/visual`. SHA-256 checks pin the exact files. Only fetch needs network access. Figure images stay local. The benchmark uses one CPU encoder at a time, resizes the entire image to a square to retain edge labels, and normalizes each embedding to unit length. This resize can distort very wide diagrams.

```bash
.venv/bin/python -m evaluation.visual_holdout fetch
.venv/bin/python -m evaluation.visual_holdout compare \
  --root .aero/papers --train train.json --test test.json \
  --output results/local/holdout-1
.venv/bin/python -m evaluation.visual_holdout predict results/local/holdout-1/dino.json crop.png
```

Use a fresh output folder. Set `--weights PATH` before the subcommand to change the model directory. The trainer rejects repeated PNG hashes, shared PDF hashes between splits, invalid IDs and test classes missing from training. Check revised copies of a paper, crops, panel fragments and near-duplicates manually. Include only one copy of repeated artwork. Multiple panels from one paper can still make image-level scores optimistic.

The report contains per-image predictions, raw correct counts, accuracy and per-class metrics. The four JSON classifier files store parameters for prediction. The three embedding classifiers also need the corresponding ONNX files. None of these commands modifies the live classifier, review records or index. Treat the results as exploratory until they are reproduced on independently reviewed papers.
