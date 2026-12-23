"""One-pass LinUCB simulation with a known, fixed review cost."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from evaluation.calibration import METHODS, adjust
from evaluation.routing_audit import digest, read, save

REVIEW = "review"
REVIEW_REWARD = -0.20
ENCODER_COST = 0.01
CONFIDENT = 0.90


def choices(scores, rule, temperatures):
    # Predictions and confidence only. The reference and source ID are never features.
    arms = {}
    for name in METHODS:
        p = adjust(scores[name], temperatures[name])
        top = sorted(p, key=p.get, reverse=True)
        best = top[0]
        arms[name] = (best, p[best], p[best] - p[top[1]])
    vectors = {}
    for name, (best, confidence, gap) in arms.items():
        diagram = best in {"Flowchart", "Architecture"}
        support = sum(other[0] == best for other in arms.values()) / len(arms)
        vectors[name] = np.asarray(
            [
                1,
                confidence,
                gap,
                support,
                best == rule,
                diagram,
                diagram * confidence,
                *(name == m for m in METHODS),
            ],
            dtype=float,
        )
    return arms, vectors


@dataclass(frozen=True)
class Reward:
    """Training incentives. Keep evaluation on the original Step 15 scale."""

    error: float = 1.0
    confident_error: float = 2.0
    review_cost: float = -REVIEW_REWARD

    def __post_init__(self):
        costs = [self.error, self.confident_error, self.review_cost]
        if (
            not np.isfinite(costs).all()
            or not 0 <= self.review_cost < self.error <= self.confident_error
        ):
            raise ValueError("Invalid reward costs")


DEFAULT = Reward()


def reward(predicted, confidence, label, incentives=DEFAULT):
    if predicted is None:
        return -incentives.review_cost
    if predicted == label:
        return 1.0
    return (
        -incentives.confident_error
        if confidence is not None and confidence >= CONFIDENT
        else -incentives.error
    )


class LinUCB:
    def __init__(self, incentives=DEFAULT):
        self.incentives = incentives
        width = 7 + len(METHODS)
        self.a = np.eye(width)
        self.b = np.zeros(width)

    def select(self, vectors, explore=False):
        theta = np.linalg.solve(self.a, self.b)
        values = {}
        for name, x in vectors.items():
            bonus = 0.6 * np.sqrt(x @ np.linalg.solve(self.a, x)) if explore else 0.0
            values[name] = float(x @ theta + bonus)
        values[REVIEW] = -self.incentives.review_cost
        return max(values, key=values.get), values

    def update(self, x, value):
        self.a += np.outer(x, x)
        self.b += value * x


def run(policy, row, temps, training=False):
    arms, vectors = choices(row["scores"], row["rule"], temps)
    action, values = policy.select(vectors, explore=training)
    predicted, confidence, _ = arms.get(action, (None, None, None))
    value = reward(predicted, confidence, row["label"])
    if training and action != REVIEW:
        policy.update(
            vectors[action], reward(predicted, confidence, row["label"], policy.incentives)
        )
    return {
        "id": row["id"],
        "paper": row["paper"],
        "origin": "reference-replay",
        "action": action,
        "prediction": predicted,
        "confidence": confidence,
        "label": row["label"],
        "values": values,
        "reward": value - 2 * ENCODER_COST,
    }


def train(development, temps, seed=42, incentives=DEFAULT):
    policy = LinUCB(incentives)
    log = [
        run(policy, development[i], temps, training=True)
        for i in np.random.default_rng(seed).permutation(len(development))
    ]
    return policy, log


def simulate(scores, calibration, seed=42):
    refs = [{r["id"]: r["label"] for r in scores[key]} for key in ("development", "test")]
    if not digest(refs) == scores["reference_sha256"] == calibration["reference_sha256"]:
        raise ValueError("Reference split changed")
    temps = calibration["temperatures"]
    policy, log = train(scores["development"], temps, seed)
    return {
        "reference_sha256": digest(refs),
        "seed": seed,
        "temperatures": temps,
        "A": policy.a.tolist(),
        "b": policy.b.tolist(),
        "training": log,
        "test": [run(policy, r, temps) for r in scores["test"]],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("scores", "calibration", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    save(args.output, simulate(read(args.scores), read(args.calibration)))
