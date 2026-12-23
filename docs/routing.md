# Adaptive routing experiments

## 11 · Inspect shared errors

Run `.venv/bin/python -m evaluation.routing_audit results/local/visual results/local/audit.json` with the previous visual comparison package. The audit checks the original reference assignments, counts each directed confusion, and lists errors where DINOv2 and SigLIP 2 agree. Keep all labels and traces private.

On the development set six of seven shared mistakes swapped flowcharts and architectures. On the later papers both shared mistakes were flowcharts labeled as architectures. The two missed processes depict numbered or staged workflows alongside blocks and illustrations. Both classes use boxes and arrows. The encoders receive the whole image with no explicit representation of execution order. These observations suggest a failure mode to investigate, without establishing its cause. Agreement alone cannot detect these mistakes.

Freeze the label maps and preserve their original author and approval scope. A batch endorsement of AI labels supplies reference outcomes for offline replay. It does not establish that individual reviewer interactions occurred. Keep papers and identical assets separate and leave the later labels out of fitting. The earlier comparison already exposed these test results, so retain a fresh collection for a future blind evaluation.

## 12 · Compare a fixed hybrid

After fetching [the frozen encoders](figure_explorer.md#compare-frozen-image-encoders-on-new-papers), run the following from the checkout. Use the exact catalog and private train and test maps from the corresponding visual benchmark. Use fresh paths for generated files.

```bash
mkdir -p results/local/route
.venv/bin/python -m evaluation.visual_ensemble .aero/papers results/local/visual results/local/route/scores.json
```

Every development prediction comes from a fold excluding its entire paper. Both heads are then refitted on all development images to score the separate test papers. The hybrid averages DINOv2 and SigLIP 2 probabilities. A supported rule gets 10% of the vote, leaving each encoder 45%. An unknown rule gets no vote. This fixed, modest contribution lets caption and layout evidence break close calls. It is an experimental setting. No test labels determine the weights.

## 13 · Calibrate confidence

```bash
.venv/bin/python -m evaluation.calibration results/local/route/scores.json results/local/route/calibration.json
```

Each method gets one temperature fitted by minimizing multiclass log loss on the out-of-paper development predictions. Bounds of 0.25 to 8 limit extreme scaling on small samples. Scaling preserves the top prediction. Lower log loss and lower multiclass Brier score indicate better probability estimates. Development metrics reuse the temperature fitting data. Check for deterioration on the separate test set and treat high scores as uncertain until validated on more data.

## 14 · Observe feedback

`GET /feedback/figures` exports one current event per saved review. It uses the suggestion recorded with the review. A confirmation earns +1, a correction −1, and a new assignment without a recognized suggestion receives no reward. Corrections replace previous decisions. Clearing a decision removes the signal. Deduplicate repeated downloads by revision within the same library. Preserve independent snapshots if you need a longitudinal study.

These events describe the dashboard rules. There is no exploration probability or measured reviewer cost in these records. Do not use them as if they were randomized actions by a learned policy. Offline decisions and rewards are recorded in separate files.

## 15 · Learn a visual router

```bash
.venv/bin/python -m evaluation.visual_bandit results/local/route/scores.json results/local/route/calibration.json results/local/route/bandit.json
```

The simulation makes one shuffled pass over development predictions with seed 42. LinUCB uses a shared linear model, identity regularization and a 0.6 exploration coefficient. Context includes method, calibrated confidence, margin, vote agreement, rule agreement and diagram type. Choices are DINOv2, SigLIP 2, hybrid and review. Rules already contribute to the hybrid. Only the chosen prediction updates the reward model. Review has known utility and needs no update. Evaluation turns off exploration and updates.

A correct type earns +1. A wrong type costs 1, or 2 at confidence 0.90 and above. Review costs 0.20, without assuming a correct result. All routed actions already require both encoders, so subtract 0.02 from every outcome when reporting utility. This constant does not affect selection. The costs are illustrative units. The replay uses supervised references and fitted development temperatures. Its training trace is a simulation, not a sample of live user behavior.

## 16 · Compare policies on the same references

```bash
.venv/bin/python -m evaluation.policy_replay results/local/route/scores.json results/local/route/calibration.json results/local/route/replay.json
```

Compare the seed-42 bandit with rules, each encoder, hybrid and a conservative hybrid that routes confidence below 0.75 to review. Unsupported rule outputs count as referrals. Accuracy among automated decisions excludes referrals. Always report coverage and the number wrong alongside that accuracy. Fixed single encoders cost 0.01 and rules cost zero in this simulation. Rewards express an assumed tradeoff, not measured savings.

Each reference can score any automatic prediction directly. No counterfactual human accuracy is imputed. Replay the same split with 20 additional training orders to inspect sensitivity, without choosing the best seed. A difference of one image on a small test set is weak evidence for deployment.

## 17 · Learn when to retry retrieval

```bash
.venv/bin/python -m evaluation.rag_policy results/local/route/rag
```

This separate experiment executes local E2 (BM25), E4 (dense and BM25) and E7 (verified hybrid) on each of 26 synthetic development queries. It learns a two-stage Q table. The initial state distinguishes questions mentioning visuals, identifiers and general topics. After a cheaper query it observes answer status, citations and whether retrieved text covers half the question terms. The second decision can accept a cited result, decline or escalate once to E7. Unseen states fall back to E7.

The terminal reward is +1 for a correct answer with the required citations or a correct refusal, −0.5 for an unnecessary refusal and −1 for a wrong answer. A charge of 0.02 per configured retrieval channel models work. Timing is measured separately. The second-stage values average rewards within each observed state. The initial values use the best state-level continuation minus initial retrieval cost. This is finite-horizon offline reinforcement learning with observed alternatives, no discount and no training on user traffic. Policy execution receives no reference answers. The policy does not update the live RAG defaults.

## 18 · Run a paired A/B test

```bash
.venv/bin/python -m evaluation.routing_ab results/local/route/rag/policy.json results/local/route/rag/comparison.json
```

Arm A always uses E7. Arm B uses the frozen Q table. Both receive the same ten local synthetic questions on a second six-document library. The runner rejects shared training questions or identical source hashes. It warms question embeddings, alternates execution order, and records four times per arm per question. The reported time difference is the median of paired per-question differences. Repeats are timing samples only. The exact paired test counts questions on which only one arm succeeds. A tie on this small suite cannot establish equivalence.

This is offline A/B testing with the existing regression questions. Measure performance on new real queries before authorizing changes to live traffic. Figure routing and sequential retrieval are separately scored experiments. Neither changes the default provider, retrieval mode or dashboard labels.

### Structured evidence regression

The learned policy passed the ten synthetic queries but accepted BM25 quotations on five numbered-figure questions about real papers. None passed the exact answer plus citation requirement. BM25 can retrieve a caption without calculating its value or following an arrow. The evidence coverage feature cannot establish that a reader ran.

The router now reserves explicit numbered figure and table queries for E7, the sole action in this experiment that runs the structured readers. This deterministic guard precedes the learned decisions. Unnumbered questions still use the learned policy. Record guarded results separately from the original learned route. Rechecking cases used to design a guard is a regression test, not a blind evaluation.

## 19 · Optimize visual routing rewards

The offline search in `evaluation.reward_search` compares 18 training configurations. Each keeps a correct decision at +1 and varies the penalty for an error (1, 1.5 or 2), a confident error (2 or 3 at confidence ≥0.90) and a referral (0.05, 0.20 or 0.45). A referral is a fixed alternative during both learning and selection.

Every candidate is judged with the **same** Step 15 utility including encoder costs. First average these outcomes within each validation paper, then average the paper means. This gives a paper with one figure the same weight as a paper with several. The original policy wins ties involving the baseline. All candidates see the same shuffled order. The search rejects repeated figures, shared papers, inconsistent references and incomplete validation folds. The final holdout enters only the comparison of frozen policies.

Training incentives express a simulation. Automated selection cannot determine real reviewer time or the business cost of a wrong answer. This experiment leaves dashboard and retrieval behavior unchanged.

### Reproduce the paper collection

Use Python 3.12 and the frozen lockfile. These commands read the [paper manifest](../evaluation/data/step19/papers.json) and [figure references](../evaluation/data/step19/figures.json). Only the first invocation needs network access.

```bash
uv sync --frozen
.venv/bin/python -m evaluation.paper_corpus --fetch
.venv/bin/python -m evaluation.paper_corpus
```

The collection contains 50 public scientific papers, 995 pages and 122 figure crops. A topic-stratified split of sorted paper IDs with seed 42 assigns 35 papers (84 figures) to development and 15 papers (38 figures) to the final test. Every paper contributes at least one crop.

| Primary topic | Development | Held out |
| --- | ---: | ---: |
| Industrial maintenance and condition monitoring | 6 | 2 |
| Fault diagnosis, including industrial defect detection and system failure analysis | 10 | 5 |
| Knowledge graphs | 19 | 8 |

**Attribution and rights.** Authors retain their copyrights. Each manifest entry provides a citation, direct article link, pinned publisher metadata, PDF source, checksums and evidence type. All use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). PDFs remain unchanged under `.aero/step19`. Figure references specify cropped regions in PDF points, rendered at twice the original resolution without the caption. No source PDFs or extracted image files are stored in Git.

Eight Journal of Open Source Software papers have an explicit grant in both JATS metadata and the PDF. One PMLR article prints the license URL. The other 41 use publisher-level evidence. The [PMLR instructions](https://github.com/mlresearch/mlresearch.github.io/blob/f77706d604cdbc2f87035177122de4fa7a62bcaf/faq.html#L129) require author permission forms and [the agreement](https://github.com/mlresearch/mlresearch.github.io/blob/f77706d604cdbc2f87035177122de4fa7a62bcaf/pmlr-license-agreement.md#L18-L24) grants CC BY 4.0. Individual signed forms are unavailable. The verifier checks each publication record, paper identity, license notice and the pinned agreement. This covers the articles only. Separately licensed datasets, software and third-party assets require their own assessment. SunPeek, for example, distinguishes its CC BY article from its CC BY-SA dataset.

**Selection and labels.** This is a convenience sample from the official JOSS and PMLR archives. Title and abstract or body screening targeted predictive maintenance, condition monitoring, fault detection, failure diagnosis and knowledge graphs. Of 80 candidate PDFs, 71 yielded potential captioned crops. Visual inspection selected papers with topical relevance and usable illustrations. The assistant assigned six pilot types before model scoring. Architectures depict component structure, flowcharts emphasize ordered actions, and network diagrams represent relationships. Chart labels use bars, connected traces or individual points. Mixed, damaged or ambiguous crops were omitted. The labels have no independent human validation and do not modify dashboard reviews.

The verifier rejects duplicate identifiers, URLs, normalized titles, PDF hashes, normalized text hashes, figure IDs and rendered PNG hashes. It flags pairs differing by fewer than nine bits in a 64-bit low-frequency perceptual signature. No duplicates remained in the selected set. Modified, redrawn or partially reused panels can evade these checks. Use the locked renderer for bit-identical verification. A mismatch stops the run.

### Train and evaluate separately

After the paper verification, use a fresh results directory. The optional first-run flag downloads DINOv2 Small and SigLIP 2 Base only. Each ONNX file must match its existing [pinned checksum](../evaluation/visual_encoders.py). Later runs can omit the flag.

```bash
.venv/bin/python -m evaluation.step19 train results/local/step19 --fetch-weights
.venv/bin/python -m evaluation.step19 evaluate results/local/step19
```

The input checks cover both partitions for duplicates and provenance. Training encodes only the development images. Fixed image features are reusable across folds. Each of five outer folds withholds seven development papers. On the other 28 papers, each logistic head and scaler generates leave-one-paper-out scores for temperature fitting and LinUCB training. Both heads then refit on those 28 papers to predict the seven validation papers. The fixed hybrid uses the two encoders plus a 10% vote from a supported caption rule. This benchmark supplies the first 350 characters of the caption block to the existing rules, without dashboard geometry. The labels come from visual inspection, independent of rule outputs.

After reward selection, repeat leave-one-paper-out scoring across all 35 development papers and refit the two heads. The training command writes `search.json` with every candidate and fold assignment, plus a data-only `model.json` with the two heads, calibration temperatures, encoder checksums, original and selected LinUCB parameters, development IDs and corpus fingerprint.

The evaluation command loads these parameters, checks the exact development membership and scores only the 15 held-out papers. It records decisions, per-type confusions, coverage, automatic accuracy and utility in `test.json`. Review earns the fixed referral cost and contributes no assumed correct answer. Existing output files are protected against accidental replacement.

See the [Step 19 results](../results/step19/README.md) for the frozen comparison by policy, figure type and topic.

## 20 · Calibrated visual cascade

Step 20 reuses the [Step 19 papers and split](#reproduce-the-paper-collection). The 15 previously evaluated papers are a regression set. Treat the 35-paper development scores as selection estimates. No new articles, labels, external inference services or dashboard changes are involved.

### Policy

1. A balanced logistic classifier reads DINOv2 features. A second signal comes from the first 160 characters of the normalized caption. A cue such as “workflow” supports a class without forcing the decision. An absent caption contributes zero.
2. When confidence reaches the selected early-exit threshold, the router returns that prediction immediately. Otherwise a second head reads the concatenated DINOv2 and SigLIP 2 embeddings. Its other inputs are cosine similarities to six [text directions](../evaluation/data/step20/README.md) and the caption cues.
3. The router refers predictions below the selected review threshold. The score on a referral is the confidence of the withheld top candidate. Review receives no credit for a hypothetical answer. The six-class model has no explicit unknown class, so it should only be evaluated on figures within this scope.

Each fitted head produces logits. Calibration minimizes the equally paper-weighted mean negative log likelihood plus 0.005 times the sum of squared fusion weights. We constrain each weight to [0, 10]. The cosine and binary cue multipliers of 100 and 2 put their inputs on a similar scale to logits before regularization. The fixed text directions and standardization are folded into linear maps for inference. No text model runs at prediction time.

Five outer validation folds hold out complete development papers. Within each training partition, leave-one-paper-out predictions fit the calibration coefficients. The image heads then refit on the entire partition. The router evaluates 40 cutoff pairs on the outer predictions using the unchanged Step 15 paper utility, charging 0.01 per encoder invoked. Early-exit candidates are 0.90, 0.95, 0.975, 0.99 and disabled. Review cutoffs are 0, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80 and 0.90. Ties favor fewer encoder calls, then fewer referrals. Finally, calibration and fitting repeat on all development papers with the chosen cutoffs.

### Reproduce the experiment

Use the locked environment, PDFs and image encoders from Step 19. Omit `--fetch-weights` when the checksummed weights are installed. Use a new output directory.

~~~bash
.venv/bin/python -m evaluation.step20 train results/local/cascade --cache .aero/step20/development.npz --fetch-weights
.venv/bin/python -m evaluation.step20 evaluate results/local/cascade
.venv/bin/python -m evaluation.step20 predict results/local/cascade --image /path/to/crop.png --caption "Workflow of the process"
~~~

The optional local NumPy cache holds development vectors only. Its checks cover ordered crop IDs and hashes, encoder specifications, array checksums, shapes and norms. Use a trusted cache or omit the flag to recompute from the verified images. Both training paths rerun the PDF checks. Predictions on a supplied PNG or JPEG require only the training artifacts, repository metadata and image weights.

Use `--mode selected` for the frozen decision rule. The `automatic` variant disables review, `strict` uses a fixed 0.90 review cutoff, and `uncaptioned` ignores the caption. The controls always answer. The `fast` control uses DINOv2 with captions. The remaining controls run both image encoders, with image features alone (`visual`), plus captions (`caption`), plus text directions (`prompt`), or with all sources (`joint`). Each control fits its own fusion weights inside the same development folds.
