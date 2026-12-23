"""Build development predictions out of fold and evaluate a fixed hybrid vote."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import LeaveOneGroupOut
from threadpoolctl import threadpool_limits

from aero.figure_types import describe
from aero.lab import Catalog
from evaluation import train_visual, visual_encoders
from evaluation.routing_audit import digest, read, save
from evaluation.visual_holdout import image_bytes, split

EXPERTS = ("dino", "siglip")


def blend(scores, rule):
    """A matching catalog rule supplies a small tie-breaking vote."""
    average = {
        label: sum(scores[name][label] for name in EXPERTS) / len(EXPERTS)
        for label in scores[EXPERTS[0]]
    }
    if rule in average:
        return {k: 0.9 * v + 0.1 * (k == rule) for k, v in average.items()}
    return average


def fit_head(x, labels, papers):
    """Fit each scaler using training rows only. Evaluate the final head on the suffix."""
    n = len(labels)
    classes = sorted(set(labels))
    scores = np.zeros((len(x), len(classes)))

    def predict(train, valid):
        model = train_visual.estimator().fit(x[train], labels[train])
        if list(model.classes_) != classes:
            raise ValueError("Each type must occur in multiple development papers")
        if len(x[valid]):
            scores[valid] = model.predict_proba(x[valid])
        return model

    for train, valid in LeaveOneGroupOut().split(x[:n], labels, papers):
        predict(train, valid)
    model = predict(slice(0, n), slice(n, None))
    return model, [dict(zip(classes, p.tolist(), strict=True)) for p in scores]


def infer(x, labels, papers):
    return fit_head(x, labels, papers)[1]


def build(root, weights, train_labels, test_labels):
    catalog = Catalog.model_validate_json((root / "catalog.json").read_bytes())
    train, test = split(catalog, train_labels, test_labels)
    assets = root / "assets"
    samples = train + test
    labels = np.array([label for _, label in train])
    papers = [catalog.docs[c.document_id].content_hash for c, _ in train]
    if any(len(set(np.array(papers)[labels == label])) < 2 for label in set(labels)):
        raise ValueError("Each type must occur in multiple development papers")
    rows = [
        {
            "id": c.id,
            "paper": c.document_id,
            "label": label,
            "rule": describe(c, assets)["kind"],
            "scores": {},
        }
        for c, label in samples
    ]
    with threadpool_limits(limits=1):
        for name in EXPERTS:
            encoder = visual_encoders.load(weights, name)
            x = np.stack([encoder(image_bytes(assets, c)) for c, _ in samples])
            del encoder
            for row, scores in zip(rows, infer(x, labels, papers), strict=True):
                row["scores"][name] = scores
    for row in rows:
        row["scores"]["hybrid"] = blend(row["scores"], row["rule"])
    return {
        "reference_sha256": digest([train_labels, test_labels]),
        "development": rows[: len(train)],
        "test": rows[len(train) :],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=Path(".aero/models/visual"))
    args = parser.parse_args()
    save(
        args.output,
        build(
            args.root,
            args.weights,
            read(args.references / "train.json"),
            read(args.references / "test.json"),
        ),
    )
