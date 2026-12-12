# Why AeroRAG declined answerable questions

## Scope and baseline

The baseline runs reproduced the failures on the [ELT revision](https://github.com/WihedAyadi/AeroRAG-Benchmark-Lab/tree/8a93b498c3d300d06957aa13c1e1619c8dc519fe). The 26 development cases cover 22 questions with evidence and four without. E7 and E8 each scored 23/26 with the local quotation provider. A separate E7 run with Qwen3 4B Instruct 2507 (Q4_K_M, CPU, local Ollama, temperature zero) scored 19/26. Both providers retrieved all required chunks within the first five hits on the 22 positive cases.

The question set, gold evidence, reference values and scoring function stayed fixed. The same cases informed the changes below. Treat the results as regression checks.

## Measured results

| Provider and mode | Before | After | Correct refusals after |
|---|---:|---:|---:|
| Local quotations, E7 | 23/26 | 26/26 | 4/4 |
| Local quotations, E8 | 23/26 | 26/26 | 4/4 |
| Local Qwen3 4B Instruct 2507, E7 | 19/26 | 26/26 | 4/4 |

Both local quotation modes also passed 10/10 on six separate synthetic documents. Those documents were held out for the first correction. The follow-up below used two of their failures, so this collection now serves as regression data. The Qwen run used the Ollama tag `xu-qwen3:4b-instruct-2507`, digest prefix `c7752608a30d`, 4,096 context tokens, a 384-token response limit and text including OCR. No fine-tuning, cloud model or paid judge was involved. The [dashboard data](../results/latest/report.md) covers local quotes only.

The full Qwen rerun reached 26/26 under the existing scorer. Manual review still caught an extra adjacent label on Q18 and repeated prompt wording on some linked answers. One rejected prompt variant even cited both required IDs while attributing the destination to the wrong record. Treat exact value and citation coverage as a minimum check. They cannot establish factual support for every generated claim. The final prompt asks for a single field and uses an Ollama stop sequence for the echoed citation instruction.

After the last prompt changes, four fresh Qwen calls on Q10–Q12 and Q18 passed with both links cited where needed and only the requested zone on Q18. Replaying the captured answers through the final workflow confirmed the same selected texts and IDs for the 22 generated responses and four correct refusals. This follow-up reused the other live answers. Model outputs may vary.

## Follow the first failed step

| Case | What happened at baseline | Correction |
|---|---|---|
| Q05, noise reduction | The relevant chunk ranked first. Two of four terms matched. Its cosine was 0.53. A retry added unrelated part IDs and moved it to fourth. | The sentence about cork lining scores 0.64 against the original question. Select that sentence with its original citation. |
| Q06, viewing a closed display | The same chunk mixed the cover and fan topics. Two of six terms matched. Its cosine fell from 0.34 to 0.18 on retry. | The sentence about the transparent cover scores 0.67. Send the single supporting sentence. |
| Q18, image label | OCR contained the subject and field. Generic presentation words reduced coverage to two of four, with cosine 0.45. The retry pushed the image from first to fourth. | Require the subject and field in the same recognized visual. Ask the text model to retain the complete printed label. |
| Q08, rotor material | The first passage stated the material. Qwen declined after receiving five passages. Removing unrelated text recovered the answer. | Limit weak unrelated passages in small local prompts while keeping graph links and visual evidence. |
| Q10–Q12, linked records | Qwen gave the requested values but cited only the final record. Citation IDs were valid. The missing link made the answers incomplete. | Detect complementary facts sharing an identifier. Request an individual citation for each link and check all required IDs in evaluation. |

The first three failures happened before model invocation. The original check required 55% literal coverage or at least 25% coverage plus cosine of 0.55. A whole chunk may cover several topics. Rewriting the search can move the correct evidence down the list. Reducing the global threshold would also admit weak matches. For example, the serial number sentence scored 0.64 against a question asking about a warranty fee.

## Safeguards and limits

- The E7/E8 refinement uses the text remaining after the provider budget. For weak English action questions it considers at most 16 short candidate sentences. Each must share at least two terms and a quarter of the query terms. One sentence must reach cosine 0.60 and exceed the score of its shared terms alone by 0.05. Multiple qualifying sentences leave the match unresolved. These are development heuristics.
- Action checks cover explicit negation and a few common distinctions such as increasing versus decreasing and seeing versus touching. Retries recheck the original intent. These rules do not prove entailment or cover every verb, language or paraphrase.
- Generic visual wording can be removed from a weak match only when at least two remaining content terms occur together on a single visual with recognized text. A filename alone is insufficient. Numbered figures keep their existing checks.
- The Ollama prompt filter runs only for unnumbered queries when the leading dense similarity reaches 0.55. It drops passages below 0.35 only when they lack shared words and graph paths. E8 preserves visual candidates when the model receives pixels. This can still miss an unusual paraphrase.
- A shared code suggests a possible connection. It cannot prove the relationship. The model supplies the citations. The application checks source membership and the benchmark checks required IDs. Human review is still needed for the supporting claims.
- CI now requires all 26 local cases in both E7 and E8, including four correct refusals per mode. Additional tests cover split evidence, high-similarity distractors, contradictory actions, missing fields, ambiguous visuals and retry behavior. CI does not run Qwen.

## Follow-up on the second synthetic library

The first E7 Qwen correction improved the second library from 7/10 to 8/10. Inspecting the individual changes identified two distinct problems.

- The previous parser flattened several printed rows into one string. Both the baseline and the first correction could combine a label with its neighbor. Plain OCR now preserves the Tesseract block, paragraph and line boundaries through segmentation. For older PDFs, images and Word documents use **Saved originals → Rebuild** to refresh the extracted text. Earlier indexed versions stay searchable until publication succeeds.
- One previously correct text answer included a refusal after the first correction. The filter had retained an unrelated image solely because it had an asset ID. The resulting two-source prompt paired the correct statement with unrelated OCR. Text-only prompts now evaluate weak image text like other weak text. Models receiving pixels retain their visual candidates. A fresh call returned the supported statement with its citation and no refusal.

The full live E7 Qwen rerun after both corrections passed 10/10 on this second collection, including two correct refusals. Local E7 and E8 each retained 10/10. The parser revision changed, so text excerpts and chunk IDs can differ from the baseline. Compare cited evidence against the gold IDs for each run separately. Use new documents for independent evaluation.

## Reproduce

Use a separate directory per revision. The last command needs a locally installed Qwen3 model. Set `AERO_OLLAMA_MODEL` to its tag and record the version and quantization.

```sh
export OMP_THREAD_LIMIT=1
out="results/local/rca-$(git rev-parse --short HEAD)"
.venv/bin/python -m evaluation.run --modes E7 E8 --output "$out/extracts"
.venv/bin/python -m evaluation.regression "$out/extracts/queries.jsonl"
.venv/bin/python -m evaluation.ab --split holdout --output "$out/holdout"
.venv/bin/python -m evaluation.run --provider ollama --modes E7 --output "$out/qwen"
```

Compare the same question IDs across runs. Inspect attempts, selected contexts, relevant IDs, citations and answers. A refusal before generation appears in the final retrieval decision. A model refusal follows an accepted decision. For an answered case, inspect the exact value and the evidence for each required link.

## Eleven-paper diagnostic run

We compared `7345509` with `a87e1b4` using 11 PDFs (187 pages), 32 answerable questions and four unsupported requests. The same questions informed the fixes. Use these numbers to track regressions on this collection. Estimating accuracy on new papers needs an independent set with human-reviewed references.

Each revision had its own library. We reprocessed the originals, kept the question set and retrieval settings fixed and matched evidence by paper and PDF page. Chunk IDs change across parser versions. Both local modes, E7 and E8, produced the following aggregate results.

| Check | Before | After |
| --- | ---: | ---: |
| Every required page appears in the selected evidence | 27/32 | 32/32 |
| Local quotation cites every required page | 18/32 | 31/32 |
| Cited pages match the reference set exactly | 12/32 | 28/32 |
| All required numbered grids contain the target labels and values | 1/12 | 12/12 |
| Both required pages cited in two-paper answers | 0/3 | 3/3 |
| Correct refusal on unsupported requests | 2/4 | 4/4 |

The grid check requires a structured table on the right page with the correct number and the expected terms for each source. A baseline prose passage could still contain the value. Presence alone cannot prove row alignment, a correct calculation or a supported generated answer.

We also inspected the final evidence after E7 applied the local Ollama prompt budget. All 32 answerable cases retained their reference pages. One of them still stopped before generation because OCR did not preserve the requested year-to-value mapping. Use separate counts for accepted prompts, correct answers and justified refusals.

### Findings by stage

1. Repeated titles and high-overlap passages displaced specific facts. Keep the sentence with the requested subject, count and screening stage. Protect complementary details from the same paper under a tight budget.
2. PDF extraction grouped stacked numbers into one row. Split only where the original words and printed line positions agree across the cells. A correct grid can still omit the meaning of a variant. Retain a short same-page comparison when the caption names a contrast and the discussion repeats its values.
3. Some figures consist of vector drawings or adjacent image strips. Index the captioned region, prefer corroborating paper-title terms and reject ambiguous matches. A date in surrounding prose can be outside the plotted interval. Check the caption range as well. Unordered OCR still cannot establish diagram edges, intersection counts or the tallest unlabelled bar.
4. Whole-query ranking sometimes dropped a source. For supported two-part questions, search each part and reserve evidence for both papers. Require both citations. Ordered table comparisons must also keep qualifiers local to each paper. Inspect the claims even when both source IDs are valid.

For existing PDFs, use **Documents → Saved originals → Rebuild** or upload the original again to apply PDF parser v10. Rebuilding a vector index from old chunks alone leaves extraction errors in place. The test documents and raw traces stay outside the repository.
