"""Temperature scaling for fixed out-of-paper predictions."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from evaluation.routing_audit import read, save

METHODS = ("dino", "siglip", "hybrid")


def adjust(scores, temperature):
    p = np.array(list(scores.values()), dtype=float)
    if (
        not np.isfinite(temperature)
        or temperature <= 0
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or not np.isclose(p.sum(), 1)
    ):
        raise ValueError("Invalid scores or temperature")
    values = softmax(np.log(p.clip(1e-15)) / temperature)
    return dict(zip(scores, values.tolist(), strict=True))


def metrics(rows, method, temp):
    brier, loss, accuracy = [], [], []
    for r in rows:
        p = adjust(r["scores"][method], temp)
        target = r["label"]
        loss.append(-np.log(p[target]))
        brier.append(sum((v - (k == target)) ** 2 for k, v in p.items()))
        accuracy.append(max(p, key=p.get) == target)
    return {
        "log_loss": float(np.mean(loss)),
        "brier": float(np.mean(brier)),
        "correct": sum(accuracy),
    }


def fit(development, method):
    # Optimize one scalar only, in a bounded interval to avoid extreme logits.
    result = minimize_scalar(
        lambda t: metrics(development, method, t)["log_loss"], method="bounded", bounds=(0.25, 8.0)
    )
    if not result.success:
        raise ValueError("Temperature fit failed")
    return float(result.x)


def calibrate(data):
    train = data["development"]
    temps = {m: fit(train, m) for m in METHODS}
    report = {"reference_sha256": data["reference_sha256"], "temperatures": temps}
    for split in ("development", "test"):
        report[split] = {
            m: {"raw": metrics(data[split], m, 1), "scaled": metrics(data[split], m, temps[m])}
            for m in METHODS
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save(args.output, calibrate(read(args.scores)))
