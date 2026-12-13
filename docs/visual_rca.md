# Visual evidence benchmark

The first question is whether the system found the right drawing. The second is whether it preserved the relationship needed to answer. This benchmark measures both stages without changing ingestion, retrieval or generation.

## Reproduce the public baseline

Run from the repository root with MiniLM, Tesseract and its English data installed. Use a new output directory on every run.

```sh
export OMP_THREAD_LIMIT=1
.venv/bin/python -m evaluation.visual_rca --output results/local/visual-baseline
```

The default uses local quotations in E7 and E8. Neither configuration sends pixels. For an optional E8 run with an installed local vision model, set its tag and run the following command.

```sh
export AERO_OLLAMA_VISION_MODEL=gemma3:4b
.venv/bin/python -m evaluation.visual_rca --provider ollama_vision --output results/local/visual-vision
```

Each variant has its own temporary library. The two generated PDFs in each library reuse figure numbers. Filenames, questions, captions and page positions stay fixed between variants. Only the visual evidence changes. OCR can change as a consequence. Inspect the PDFs under `variant-0/` and `variant-1/` alongside `queries.jsonl` and `summary.json`. The command never opens the demo library.

| Probe | Visual change | Expected answer A | Expected answer B |
| --- | --- | --- | --- |
| Line chart with a printed grid | Swap the last two counts and update the plotted line | 42, 27 | 27, 42 |
| Venn diagram | Exchange labels in the two-way and three-way regions | 6 | 9 |
| Process diagram | Reverse all arrows without moving any labels | Inspect | Wrap |
| Grouped bars | Exchange the two legend colors without changing bar heights | West | East |

## What counts as a pass

- **Indexed** requires the expected file, page, caption and decoded raster pixels. The gold lookup runs independently of retrieval.
- **Top five** checks the initial search. **Selected** checks the final evidence, including candidates withheld by an abstention.
- **Terms visible** checks whether each target token occurs in the selected figure text. Order and position are ignored here. A legend can contain every series name.
- **Cited** requires inline citations exclusively to target figure chunks. **Exact** checks the requested short answer, preserving numeric order. Formatting such as citation IDs, case, quotation marks, trailing periods and comma spacing is normalized. Extra explanations fail this strict format.
- **Passed** requires an answered status, exact answer and correct citations. In vision mode the first attached image must also be the target. A **pair** passes only when both variants pass. This makes an unchanged guess insufficient. A pass alone cannot prove how a model reasoned.

CI fails on missing indexed or selected figures, ingestion failures and provider errors. It records answer scores without requiring unsolved tasks to pass. A local vision run also fails if the target image was not sent. Inspect raw responses when comparing providers that use different formats.

## Measured baseline

With the application at `f34fc7d`, the same local scores were observed for E7 and E8. These are synthetic development probes with a strict output contract. The extractive provider normally quotes whole passages.

| Stage | E7 | E8 |
| --- | ---: | ---: |
| Correct raster indexed | 8/8 | 8/8 |
| Correct figure in initial top five | 8/8 | 8/8 |
| Correct figure in final evidence | 8/8 | 8/8 |
| All reference terms visible | 5/8 | 5/8 |
| Correct figure cited | 4/8 | 4/8 |
| Abstentions | 4/8 | 4/8 |
| Exact supported short answers | 0/8 | 0/8 |
| Both variants passed | 0/4 | 0/4 |

For example, the local quote for the line chart included both complete rows. It contained enough information for a reader to recover the values, but never selected the requested pair. The two process images produced the same OCR labels despite opposite arrows.

## Findings from the private eleven-paper collection

We inspected four original figures and reran their questions against the frozen parser-v10 library. Each local mode returned all four correct figures in the top five and retained them after selection. One question stopped before generation. Three responses contained figure citations. None explicitly resolved the requested relationship. Keep these observations separate from the synthetic scores.

| Case | Evidence lost or missing | Acceptance test for a future fix |
| --- | --- | --- |
| Q17 | The line chart has a printed grid. Whole-image OCR dropped headers and values. A local vision answer shifted both values left by one column. Manually isolating the two headers and two cells recovered all four with OCR at both stored and transmitted resolutions. | Associate the correct row with both year headers in order. Reject a one-column shift. Preserve the printed cells as evidence. |
| Q18 | The indexed Venn diagram retained a caption. Two different regions show the same numeral. | Locate the label inside all three sets, exclude the two-set region and pass both changed-label probes. |
| Q19 | Five strips were joined correctly. OCR split node names and interleaved rows. A section of the process runs right to left. | Recover both directed edges around the requested node and change the answer when the arrows reverse. |
| Q28 | The vector chart has a legend on the right and no printed bar values. The current grouped-bar reader expects printed values and a bottom legend. | Match category, relative height and legend color. Change the winning series on a legend swap without inventing an exact count. |

The most direct next experiment is to detect the grid beneath a line chart and read its individual cells. The manual crops establish that the digits are readable. Automatic cell detection still needs implementation and testing. Higher rendering resolution alone would not reconstruct a missing arrow or legend association.

Before claiming improvement, rerun both variants for the affected family and the original question, keep every other target figure selectable, and repeat the existing regression tests. Validate generalization on unseen documents separately.
