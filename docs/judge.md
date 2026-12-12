# Offline evaluation with RAGAS

Run this step from the repository root after the benchmark. The default command reads `results/latest/queries.jsonl` and writes `ragas.json` in the same directory. It never calls a remote judge, even if credentials are present.

```sh
.venv/bin/python -m aero.weights
.venv/bin/python -m evaluation.judge
```

You can pass another benchmark's JSONL path as a positional argument. Each run replaces its output file. Use a separate run directory when comparing subsets or embeddings. The report records the source file's SHA-256, selected rows, RAGAS version, embedding model, per-mode statistics and individual scores.

## What the numbers mean

The runner uses the pinned RAGAS 0.3.9 single-turn interface. Local scores and judge estimates have separate fields.

| Field | RAGAS implementation | Interpretation |
| --- | --- | --- |
| `id_precision` | IDBasedContextPrecision | Fraction of **returned unique IDs** in the gold set. Unlike precision@K the denominator can be smaller than K. Undefined when nothing was retrieved. |
| `id_recall` | IDBasedContextRecall | Fraction of gold IDs retrieved, including zero for an empty result on a labelled retrieval case. |
| `semantic_similarity` | SemanticSimilarity | Cosine similarity between the complete response and the short reference answer using local MiniLM. Citations and additional detail can reduce this score. Check the exact identifiers and supporting sources independently. |
| `context_precision` | LLMContextPrecisionWithReference | Judge estimates the usefulness of each context for the reference, with rank weighting. |
| `context_recall` | LLMContextRecall | Judge estimates how many reference statements the contexts support. |
| `faithfulness` | Faithfulness | Judge tests statements from the answer against retrieved text. |
| `response_relevancy` | ResponseRelevancy | RAGAS generates three reverse questions using the judge and compares them with the original question using local embeddings. Temperature zero can cause duplicates. |
| `factual_correctness` | FactualCorrectness | Claim-level F1 judged against the reference. Fragmentary identifiers and units can make claim decomposition unreliable. |

The last five metrics need a judge. With `--embedding char_wb` the similarity and relevancy metrics use lexical cosine over hashed character n-grams instead of MiniLM. Keep the embedding choice fixed across comparisons. Image and scan cases use IDs and extracted text only. The text judge cannot verify pixels or diagram interpretation. Inspect the cited asset and compare its printed labels with the benchmark reference separately.

Means include finite scores only. Check `n` before comparing modes. `na` marks inapplicable metrics, `pending` marks eligible but unrun judge calls, and `error` records the exception class for a failed metric. Unanswerable cases are measured separately by the benchmark's abstention metrics. Unavailable or failed queries are excluded here. Answer metrics require an answered case. E0 has no context or faithfulness score. A query that abstains can still have scored retrieval.

## Optional paid judge

Use only an authorized public or synthetic run. Selected questions, **all recorded contexts**, references and answers can be sent to the configured provider. Follow [provider configuration](providers.md) for the API key, current prices, `AERO_ENABLE_PAID` and the shared spending ledger. Set `OPENAI_JUDGE_MODEL` and its two judge price fields to choose another OpenAI-compatible model, or the corresponding `MISTRAL_JUDGE_*` fields for Mistral. With no override the judge uses that provider's configured text model and prices.

```sh
.venv/bin/python -m evaluation.judge --provider openai --mode E7 --limit 1
```

Replace `openai` with `mistral` to select Mistral. Filtering by mode happens before the row limit. One row can trigger many calls, including schema repairs. The adapter serializes calls and stops further provider requests on the first provider or budget failure. The CLI writes `ragas-judge.json` separately and exits nonzero on metric errors. Inspect `stopped`, row errors and the ledger before retrying. Usage counts include only successful calls with reported tokens. Missing or incomplete cost totals are null. Tests exercise the RAGAS prompts and scoring with a simulated provider, and use real local embeddings and ID metrics.
