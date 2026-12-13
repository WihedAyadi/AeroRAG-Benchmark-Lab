# Adaptive routing experiments

## 11 · Inspect shared errors

Run `.venv/bin/python -m evaluation.routing_audit results/local/visual results/local/audit.json` with the previous visual comparison package. The audit checks the original reference assignments, counts each directed confusion, and lists errors where DINOv2 and SigLIP 2 agree. Keep all labels and traces private.

On the development set six of seven shared mistakes swapped flowcharts and architectures. On the later papers both shared mistakes were flowcharts labeled as architectures. The two missed processes depict numbered or staged workflows alongside blocks and illustrations. Both classes use boxes and arrows. The encoders receive the whole image with no explicit representation of execution order. These observations suggest a failure mode to investigate, without establishing its cause. Agreement alone cannot detect these mistakes.

Freeze the label maps and preserve their original author and approval scope. A batch endorsement of AI labels supplies reference outcomes for offline replay. It does not establish that individual reviewer interactions occurred. Keep papers and identical assets separate and leave the later labels out of fitting. The earlier comparison already exposed these test results, so retain a fresh collection for a future blind evaluation.
