# Step 19 · Visual router evaluation

**Keep the current defaults.** Reward selection improved the development score, but the optimized router answered one more held-out figure incorrectly and got no additional figures right. Under the fixed scoring rule, 14 papers tied and one favored the original router.

[Training procedure](../../docs/routing.md#19--optimize-visual-routing-rewards) · [Paper credits and license evidence](../../evaluation/data/step19/papers.json) · [AI annotations](../../evaluation/data/step19/figures.json) · [All 18 trials](search.json) · [Fitted parameters](model.json) · [Held-out decisions](test.json)

## Selection on 35 development papers

Five folds each held out seven papers. Each split refit the heads, scaler, temperatures and policy. The selected training incentive changed the review penalty from 0.20 to 0.45 and kept the two error penalties at 1 and 2. The comparison always charged 0.20 per referral plus the applicable encoder costs.

The optimized policy increased average paper utility from 0.656 to 0.707 across 84 development figures. It changed the counts from 68 correct, 10 wrong and 6 referred to 71 correct, 12 wrong and 1 referred. These estimates were used for selection.

## Frozen comparison on 15 other papers

Training commit `309f82f` predates the holdout run. All methods saw the same 38 figures. Accuracy excludes referrals. Coverage is the share of figures answered automatically. Utility gives equal weight to each paper, with higher scores preferred.

| Method | Correct | Wrong | Review | Coverage | Automatic accuracy | Paper utility |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Optimized LinUCB | 24 | 11 | 3 | 92.1% | 68.6% | 0.300 |
| Original LinUCB | 24 | 10 | 4 | 89.5% | 70.6% | 0.318 |
| DINOv2 | 27 | 11 | 0 | 100% | 71.1% | 0.479 |
| SigLIP 2 | 26 | 12 | 0 | 100% | 68.4% | 0.346 |
| Fixed hybrid | 27 | 11 | 0 | 100% | 71.1% | 0.447 |
| Hybrid with 0.75 threshold | 24 | 1 | 13 | 65.8% | 96.0% | 0.500 |
| Caption rules | 2 | 3 | 33 | 13.2% | 40.0% | −0.209 |

The only changed outcome between the two learned policies was [Ikram et al., Figure 2](https://proceedings.mlr.press/v286/ikram25a.html). The optimized router labeled the workflow as an architecture. The original referred it. The threshold policy achieved the highest utility on these papers and required review of more than a third of the figures. Confirm that tradeoff on new data before using it operationally.

### Where the optimized router struggled

| Reference type | Figures | Correct | Wrong | Review |
| --- | ---: | ---: | ---: | ---: |
| Architecture | 8 | 4 | 3 | 1 |
| Bar chart | 3 | 3 | 0 | 0 |
| Flowchart | 5 | 0 | 4 | 1 |
| Line chart | 11 | 11 | 0 | 0 |
| Network diagram | 6 | 5 | 0 | 1 |
| Scatter plot | 5 | 1 | 4 | 0 |

Four scatter plots were classified as line charts. All five flowcharts were missed or deferred. The 35 training papers supplied only four scatter plots. An independent review of workflow versus component structure and connected traces versus point clouds would be particularly useful.

| Paper topic | Papers | Correct | Wrong | Review |
| --- | ---: | ---: | ---: | ---: |
| Industrial maintenance | 2 | 2 | 3 | 1 |
| Fault diagnosis | 5 | 10 | 2 | 2 |
| Knowledge graphs | 8 | 12 | 6 | 0 |

**Limits.** This pilot measures agreement with AI annotations on selected crops. Several figures can come from one paper. Two maintenance papers cannot establish domain accuracy. Image type classification alone gives no evidence about maintenance decisions, numerical extraction or answer accuracy. The costs are illustrative. These 15 papers are now exposed and should remain a regression set.
