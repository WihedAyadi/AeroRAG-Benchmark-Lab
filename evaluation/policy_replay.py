"""Full-reference evaluation. No importance weights or human outcomes are inferred."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean

from evaluation.routing_audit import read, save
from evaluation.visual_bandit import (
    ENCODER_COST,
    METHODS,
    REVIEW,
    choices,
    reward,
    run,
    simulate,
    train,
)


def summarize(events):
    answered = [e for e in events if e["prediction"] is not None]
    correct = sum(e["prediction"] == e["label"] for e in answered)
    return {
        "images": len(events),
        "correct": correct,
        "wrong": len(answered) - correct,
        "review": len(events) - len(answered),
        "coverage": len(answered) / len(events),
        "automatic_accuracy": correct / len(answered) if answered else None,
        "mean_reward": fmean(e["reward"] for e in events),
        "actions": dict(Counter(e["action"] for e in events)),
    }


def static(row, temps, method):
    arms, _ = choices(row["scores"], row["rule"], temps)
    action = method
    if method == "rules":
        prediction = row["rule"] if row["rule"] in row["scores"]["hybrid"] else None
        confidence = None
        cost = 0
    else:
        prediction, confidence, _ = arms["hybrid" if method == "threshold" else method]
        cost = ENCODER_COST * (1 if method in ("dino", "siglip") else 2)
        if method == "threshold" and confidence < 0.75:
            prediction = confidence = None
    return {
        "action": action if prediction else REVIEW,
        "prediction": prediction,
        "confidence": confidence,
        "id": row["id"],
        "paper": row["paper"],
        "label": row["label"],
        "reward": reward(prediction, confidence, row["label"]) - cost,
    }


def evaluate(scores, calibration, seed=42):
    primary = simulate(scores, calibration, seed)
    temps = primary["temperatures"]
    traces = {"bandit": primary["test"]}
    for method in ("rules", *METHODS, "threshold"):
        traces[method] = [static(row, temps, method) for row in scores["test"]]
    stability = []
    for trial in range(20):
        policy, _ = train(scores["development"], temps, trial)
        stability.append(
            {"seed": trial, **summarize([run(policy, r, temps) for r in scores["test"]])}
        )
    return {
        "reference_sha256": primary["reference_sha256"],
        "seed": seed,
        "summary": {k: summarize(v) for k, v in traces.items()},
        "sensitivity": stability,
        "decisions": traces,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("scores", "calibration", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    save(args.output, evaluate(read(args.scores), read(args.calibration)))
