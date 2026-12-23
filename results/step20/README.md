# Step 20 · Calibrated figure routing

**Eight fewer automatic errors at the same coverage.** On the 15 papers previously evaluated in Step 19, the selected cascade classified 32 of 35 automatic decisions correctly. Both routers referred three figures. All three remaining errors were confusions between architecture diagrams and flowcharts.

[Method and commands](../../docs/routing.md#20--calibrated-visual-cascade) · [Frozen model](model.json) · [Selection and out-of-fold decisions](search.json) · [Regression decisions](regression.json) · [Paired measurements](comparison.json)

## Development and freeze

The fixed database contains 50 [CC BY scientific papers](../../evaluation/data/step19/papers.json) with 122 [AI-labeled crops](../../evaluation/data/step19/figures.json). No labels or splits changed. Five paper-grouped folds on 35 development papers supplied 84 predictions for selection. The cascade uses DINOv2 alone at confidence ≥0.95, then joint features on harder cases, with review below 0.60. The second encoder ran on 59 of 84 development figures. Of the 78 answered, 76 were right and 2 wrong. Paper utility rose from 0.707 in Step 19 to 0.829. These estimates were used for selection.

The model and search were frozen in `b29e828` before replay. A fresh fit and a fit from the local development cache produced identical files. The cache reduced training wall time from 77.5 s to 25.7 s in this pair of runs, including corpus verification.

## Regression on 38 figures from 15 papers

Accuracy excludes referrals. Utility gives each paper equal weight under the original error, review and encoder costs. The prior results are available [here](../step19/README.md).

| Policy | Correct | Errors | Review | Automatic accuracy | Coverage | Utility |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Step 19 optimized | 24 | 11 | 3 | 68.6% | 92.1% | 0.300 |
| Step 19 hybrid with review | 24 | 1 | 13 | 96.0% | 65.8% | 0.500 |
| **Step 20 selected** | **32** | **3** | **3** | **91.4%** | **92.1%** | **0.679** |
| Step 20 always answer | 33 | 5 | 0 | 86.8% | 100% | 0.648 |
| Step 20 strict review | 24 | 1 | 13 | 96.0% | 65.8% | 0.488 |
| Step 20 without a caption | 30 | 2 | 6 | 93.8% | 84.2% | 0.679 |

Against the Step 19 optimized router, 13 papers gained utility and 2 tied. The estimated difference was +0.379. A descriptive 95% paired bootstrap interval was +0.188 to +0.596 using 10,000 resamples of whole papers with seed 42. This set was previously examined. The interval cannot account for prior exposure, label error or convenience sampling.

| Figure type | Correct | Errors | Review |
| --- | ---: | ---: | ---: |
| Architecture | 6 | 1 | 1 |
| Bar chart | 3 | 0 | 0 |
| Flowchart | 1 | 2 | 2 |
| Line chart | 11 | 0 | 0 |
| Network diagram | 6 | 0 | 0 |
| Scatter plot | 5 | 0 | 0 |

The five scatter plots improved from one to five correct. The cascade answered only one flowchart correctly and mislabeled [JOSS 07928, Figure 3](https://doi.org/10.21105/joss.07928) at 0.994 confidence on its first stage. A strict threshold also missed it. Within industrial maintenance, only two papers contributed six figures, with four correct and two wrong. This is an offline routing pilot. The references have no independent human validation, and the results do not establish maintenance answer quality. Live figure labeling remains unchanged.

### Which signals helped?

With review disabled, the small DINOv2 head with captions got 30 right. Running both encoders with a single learned head gave 28 right using images alone, 31 with text directions, 32 with captions and 33 with both. The caption control had slightly higher paper utility (0.691) than the selected policy despite six errors. The previous split remains a regression check and was not used to reselect a policy.

### CPU measurement

Run the following after evaluation, pointing to your own results folder.

~~~bash
.venv/bin/python -m evaluation.cascade_benchmark results/local/cascade
~~~

The runner warms each model, alternates arm order per figure and repeat, and verifies predictions against the saved decisions. Each of four passes runs both policies independently on all 38 images. The timings cover image preprocessing, encoder calls and the routing decision. They exclude PDF rendering, model loading and end-to-end retrieval. ONNX Runtime ran on CPU with two intra-op threads per session.

| Model | Calls per 38 | Mean | Median | 95th percentile |
| --- | ---: | ---: | ---: | ---: |
| Step 19 optimized | 76 | 610.8 ms | 636.8 ms | 722.5 ms |
| Step 20 selected | 71 | 554.1 ms | 614.5 ms | 715.4 ms |

Mean latency fell by 9.3% on this host. Five figures skipped SigLIP. All automatic top choices agreed with the full joint model when review was disabled. Timing samples repeat the same crops and add no independent evidence for accuracy.
