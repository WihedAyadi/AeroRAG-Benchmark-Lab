import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from evaluation.step19 import EXPERTS, fit, replay, scores


def example(n):
    return [
        {
            "paper": f"p{i // 2}",
            "id": str(i),
            "label": "AB"[i % 2],
            "rule": "Unclassified",
            "split": "development",
        }
        for i in range(n)
    ]


def test_nested_heads_exclude_validation_papers():
    rows = example(10)
    tr, va = np.arange(8), np.arange(8, 10)
    vectors = {name: np.arange(10).reshape(-1, 1) for name in EXPERTS}
    train, _, heads = scores(rows, vectors, tr, va)
    for vector in vectors.values():
        vector[va] = -100
    rows[-1]["label"] = "A"
    new_train, _, new_heads = scores(rows, vectors, tr, va)
    assert new_train == train and heads == new_heads


def test_train_serialized_router_and_replay_without_holdout_updates():
    rows = example(22)
    vectors = {name: np.array([[i % 2] for i in range(22)]) for name in EXPERTS}
    train, held = rows[:-2], [dict(r, split="test") for r in rows[-2:]]
    with threadpool_limits(limits=1):
        fitted, search = fit(train, {k: v[:-2] for k, v in vectors.items()})
    assert len(search["folds"]) == 5
    frozen = json.loads(json.dumps(fitted))
    test_vectors = {k: v[-2:] for k, v in vectors.items()}
    report = replay(frozen, held, test_vectors)
    assert frozen == fitted
    assert report["papers"] == 1 and report["summary"]["optimized"]["correct"] == 2
    with pytest.raises(ValueError, match="development"):
        fit(train + held, vectors)
    with pytest.raises(ValueError, match="held-out"):
        replay(frozen, train, test_vectors)
    with pytest.raises(ValueError, match="overlap"):
        replay(frozen, [dict(r, paper="p0") for r in held], test_vectors)
    frozen["heads"]["dino"]["sha256"] = "changed"
    with pytest.raises(ValueError, match="Encoder mismatch"):
        replay(frozen, held, test_vectors)
