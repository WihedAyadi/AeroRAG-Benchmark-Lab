"""Audit paired predictions against a versioned reference split."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def diagnose(rows, labels):
    if not rows or len(rows) != len(labels) or {r["id"]: r["label"] for r in rows} != labels:
        raise ValueError("Incomplete or inconsistent reference set")
    errors = {}
    for model in ("dino", "siglip", "clip", "rules", "pixels"):
        misses = Counter((r["label"], r[model]) for r in rows if r["label"] != r[model])
        errors[model] = [
            {"reference": a, "predicted": b, "count": n} for (a, b), n in misses.most_common()
        ]
    shared = [r for r in rows if r["label"] != r["dino"] == r["siglip"]]
    return {
        "counts": dict(Counter(labels.values())),
        "confusions": errors,
        "shared_errors": shared,
        "disagreements": sum(r["dino"] != r["siglip"] for r in rows),
    }


def audit(folder):
    train, test = read(folder / "train.json"), read(folder / "test.json")
    dev = read(folder / "development.json")
    report = read(folder / "models/report.json")
    held = report["predictions"]
    if (
        report["training"] != train
        or train.keys() & test.keys()
        or {r["paper"] for r in dev} & {r["paper"] for r in held}
    ):
        raise ValueError("Training mismatch or overlap across partitions")
    return {
        "reference_sha256": digest([train, test]),
        "development": diagnose(dev, train),
        "test": diagnose(held, test),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save(args.output, audit(args.folder))
