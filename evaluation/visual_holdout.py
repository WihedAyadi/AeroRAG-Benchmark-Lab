"""Evaluate frozen visual encoders on separately labeled, unseen papers."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report
from threadpoolctl import threadpool_limits

from aero.figure_reviews import LABELS
from aero.figure_types import describe
from aero.lab import Catalog
from evaluation import train_visual as pixels
from evaluation import visual_encoders as encoders


def split(catalog, training, testing):
    """Reject overlap and repeated images before computing any predictions."""
    selected = {c.id: c for c in catalog.chunks if c.asset_id}

    def rows(mapping):
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("Provide a nonempty figure ID to label mapping")
        result = []
        for key, label in mapping.items():
            c = selected.get(key)
            if not c or label not in LABELS or not re.fullmatch(r"[a-f0-9]{64}\.png", c.asset_id):
                raise ValueError(f"Invalid figure or label for {key}")
            result.append((c, label))
        return result

    train, test = rows(training), rows(testing)
    if len(set(training.values())) < 2 or set(testing.values()) - set(training.values()):
        raise ValueError("Need at least two training types and no unseen test types")

    def papers(rows):
        return {catalog.docs[c.document_id].content_hash for c, _ in rows}

    if papers(train) & papers(test):
        raise ValueError("A source paper appears on both sides")
    if len({c.asset_id for c, _ in train + test}) != len(train) + len(test):
        raise ValueError("Duplicate image within or across splits")
    return train, test


def image_bytes(assets, c):
    path = assets / c.asset_id
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or unsafe asset {c.asset_id}")
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() + ".png" != c.asset_id:
        raise ValueError(f"Asset checksum mismatch for {c.asset_id}")
    return blob


def compare(root, training, testing, weights, output):
    catalog = Catalog.model_validate_json((root / "catalog.json").read_bytes())
    train, test = split(catalog, training, testing)
    assets = root / "assets"
    rows = [
        {
            "id": c.id,
            "paper": c.document_id,
            "page": c.page,
            "label": y,
            "rules": describe(c, assets)["kind"],
        }
        for c, y in test
    ]
    y_train = [label for _, label in train]
    y_test = [label for _, label in test]
    heads = {}
    with threadpool_limits(limits=1):
        for name in ["pixels", *encoders.ENCODERS]:
            encode = pixels.features if name == "pixels" else encoders.load(weights, name)
            x = np.stack([encode(image_bytes(assets, c)) for c, _ in train + test])
            del encode
            fit = pixels.estimator().fit(x[: len(train)], y_train)
            model = pixels.export(fit, "external-pilot")
            if name != "pixels":
                model.update(
                    format="aerorag-frozen-v1", encoder=name, sha256=encoders.ENCODERS[name].sha256
                )
            heads[name] = model
            predictions = fit.predict(x[len(train) :])
            for row, prediction in zip(rows, predictions, strict=True):
                row[name] = str(prediction)
    scores = {}
    for name in ["rules", *heads]:
        guesses = [r[name] for r in rows]
        scores[name] = {
            "correct": sum(y == g for y, g in zip(y_test, guesses, strict=True)),
            "accuracy": float(np.mean(np.equal(y_test, guesses))),
            "per_type": classification_report(
                y_test, guesses, labels=sorted(set(y_test)), output_dict=True, zero_division=0
            ),
        }
    report = {
        "catalog_version": catalog.version,
        "train_images": len(train),
        "test_images": len(test),
        "training": training,
        "predictions": rows,
        "scores": scores,
    }
    output.mkdir(parents=True, exist_ok=False)
    for key, data in [("report", report), *heads.items()]:
        (output / f"{key}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return report


def predict(weights, model, blob):
    if model["format"] == pixels.FORMAT:
        return pixels.predict(model, blob)
    if model["format"] != "aerorag-frozen-v1":
        raise ValueError("Unknown classifier format")
    name = model["encoder"]
    if name not in encoders.ENCODERS or encoders.ENCODERS[name].sha256 != model["sha256"]:
        raise ValueError("Encoder mismatch")
    return pixels.score(model, encoders.load(weights, name)(blob))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path(".aero/models/visual"))
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("fetch")
    run = subs.add_parser("compare")
    for flag in ("root", "train", "test", "output"):
        run.add_argument("--" + flag, type=Path, required=True)
    predict_cmd = subs.add_parser("predict")
    predict_cmd.add_argument("model", type=Path)
    predict_cmd.add_argument("image", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "fetch":
            encoders.fetch(args.weights)
            return
        if args.command == "predict":
            result = predict(
                args.weights, json.loads(args.model.read_text()), args.image.read_bytes()
            )
        else:
            report = compare(
                args.root,
                json.loads(args.train.read_text()),
                json.loads(args.test.read_text()),
                args.weights,
                args.output,
            )
            result = {k: s["accuracy"] for k, s in report["scores"].items()}
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
