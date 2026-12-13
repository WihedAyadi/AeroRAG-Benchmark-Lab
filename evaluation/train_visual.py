"""Train an offline, pixel-only figure classifier and evaluate on held-out papers."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import networkx as nx
import numpy as np
from PIL import Image
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from aero.figure_reviews import LABELS
from aero.figure_types import describe
from aero.lab import Catalog

FORMAT = "aerorag-pixels-v1"


def features(blob):
    """Pool color, ink and edge strength over a coarse grid of the image."""
    with Image.open(BytesIO(blob), formats=["PNG", "JPEG"]) as image:
        if image.width * image.height > 10_000_000:
            raise ValueError("Image exceeds 10 million pixels")
        ratio = np.log(image.width / image.height)
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", image.size, "white")
        background.alpha_composite(rgba)
        pixels = (
            np.asarray(background.convert("RGB").resize((96, 96), Image.Resampling.LANCZOS)) / 255
        )
    ink = 1 - pixels.mean(axis=2)
    values = [ratio]
    for layer in [ink, np.ptp(pixels, axis=2), *map(np.abs, np.gradient(ink))]:
        values.extend(layer.reshape(4, 24, 4, 24).mean(axis=(1, 3)).ravel())
        values.extend([layer.std(), layer.mean(axis=0).std(), layer.mean(axis=1).std()])
    return np.array(values)


def samples(catalog, labels):
    # Join papers transitively on shared images, before discarding rare classes.
    graph = nx.Graph()
    images = {}
    owners = {}
    for c in catalog.chunks:
        if c.id not in labels:
            continue
        label = labels[c.id]
        if label not in LABELS or not re.fullmatch(r"[0-9a-f]{64}\.png", c.asset_id or ""):
            raise ValueError(f"Invalid label or asset for {c.id}")
        source = catalog.docs[c.document_id].content_hash
        graph.add_edge(source, owners.setdefault(c.asset_id, source))
        if c.asset_id in images and images[c.asset_id][1] != label:
            raise ValueError(f"Conflicting labels for {c.asset_id}")
        images.setdefault(c.asset_id, (c, label, source))
    groups = {src: i for i, group in enumerate(nx.connected_components(graph)) for src in group}
    support = defaultdict(set)
    for _, label, source in images.values():
        support[label].add(groups[source])
    allowed = {k for k, v in support.items() if len(v) >= 2}
    if len(allowed) < 2:
        raise ValueError("Need at least two figure types, each reviewed in two independent papers")
    rows = [(c, label, groups[source]) for c, label, source in images.values() if label in allowed]
    return rows, sorted(set(support) - allowed)


def estimator():
    # The lockfile covers both sides of the scikit-learn 1.10 API change.
    penalty = {"alpha": 10.0} if "alpha" in LogisticRegression().get_params() else {"C": 0.1}
    return make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1500, **penalty)
    )


def export(fit, provenance):
    scaler, lr = fit
    return {
        "format": FORMAT,
        "provenance": provenance,
        "classes": lr.classes_.tolist(),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coefficients": lr.coef_.tolist(),
        "intercept": lr.intercept_.tolist(),
    }


def predict(model, blob):
    if model["format"] != FORMAT:
        raise ValueError("Unsupported visual classifier format")
    return score(model, features(blob))


def score(model, vector):
    x = (vector - model["mean"]) / model["scale"]
    scores = np.asarray(model["coefficients"]) @ x + model["intercept"]
    if len(scores) == 1:
        scores = [0.0, scores[0]]
    return dict(zip(model["classes"], softmax(scores).tolist(), strict=True))


def train(root, output, pilot_labels=None):
    catalog = Catalog.model_validate_json((root / "catalog.json").read_bytes())
    assets = root / "assets"
    if pilot_labels is None:
        labels = {key: r.label for key, r in catalog.reviews.items()}
        provenance = "human-reviews"
    else:
        labels = json.loads(pilot_labels.read_text())
        provenance = "external-pilot"
    if not isinstance(labels, dict) or labels.keys() - {c.id for c in catalog.chunks if c.asset_id}:
        raise ValueError("Expected a mapping of active figure IDs to labels")
    rows, excluded = samples(catalog, labels)
    vectors, baseline = [], []
    for c, _, _ in rows:
        path = assets / c.asset_id
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or unsafe asset {c.asset_id}")
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() + ".png" != c.asset_id:
            raise ValueError(f"Asset checksum mismatch for {c.asset_id}")
        vectors.append(features(blob))
        baseline.append(describe(c, assets)["kind"])
    x = np.asarray(vectors)
    y = np.asarray([v for _, v, _ in rows])
    groups = [g for _, _, g in rows]
    held = np.empty(len(rows), dtype=object)
    with threadpool_limits(limits=1):
        for tr, te in LeaveOneGroupOut().split(x, y, groups):
            held[te] = estimator().fit(x[tr], y[tr]).predict(x[te])
        model = export(estimator().fit(x, y), provenance)
    report = {
        "provenance": provenance,
        "catalog_version": catalog.version,
        "review_version": catalog.review_version if pilot_labels is None else None,
        "supplied_labels": len(labels),
        "unique_eligible_images": len(rows),
        "excluded_types": excluded,
        "held_out_groups": len(set(groups)),
        "evaluation": "Leave one connected paper group out",
        "metrics": classification_report(y, held, output_dict=True, zero_division=0),
        "rules_accuracy": float(np.mean(y == baseline)),
        "classes": model["classes"],
        "confusion": confusion_matrix(y, held, labels=model["classes"]).tolist(),
        "predictions": [
            {"id": c.id, "group": g, "label": v, "predicted": p, "rule": b}
            for (c, v, g), p, b in zip(rows, held, baseline, strict=True)
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, data in [("report", report), ("model", model)]:
        (output / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--root", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument(
        "--pilot-labels",
        type=Path,
        help="Use a separate experimental JSON map instead of human reviews",
    )
    score = commands.add_parser("predict")
    score.add_argument("model", type=Path)
    score.add_argument("image", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "train":
            result = train(args.root, args.output, args.pilot_labels)
            result.pop("predictions")
        else:
            model = json.loads(args.model.read_text())
            result = predict(model, args.image.read_bytes())
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
