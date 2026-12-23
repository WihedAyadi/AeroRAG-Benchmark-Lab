"""Fit and replay the Step 19 visual router on the pinned scientific papers."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from evaluation import paper_corpus, reward_search, train_visual, visual_encoders
from evaluation.routing_audit import digest, read, save
from evaluation.visual_ensemble import EXPERTS, blend, fit_head

WEIGHTS = Path(".aero/models/visual")


def encode(rows, weights):
    vectors = {}
    for name in EXPERTS:
        encoder = visual_encoders.load(weights, name)
        vectors[name] = np.stack([encoder(r["pixels"]) for r in rows])
        del encoder
    return vectors


def scores(rows, vectors, training, validation):
    """Rows from validation papers never contribute to the scalers or heads."""
    order = np.concatenate([training, validation])
    labels = np.array([rows[i]["label"] for i in training])
    groups = [rows[i]["paper"] for i in training]
    output = [{k: rows[i][k] for k in ("id", "paper", "label", "rule")} for i in order]
    heads = {}
    for name in EXPERTS:
        fit, probabilities = fit_head(vectors[name][order], labels, groups)
        for row, values in zip(output, probabilities, strict=True):
            row.setdefault("scores", {})[name] = values
        heads[name] = train_visual.export(fit, "AI visual annotations") | {
            "format": "aerorag-frozen-v1",
            "encoder": name,
            "sha256": visual_encoders.ENCODERS[name].sha256,
        }
    for row in output:
        row["scores"]["hybrid"] = blend(row["scores"], row["rule"])
    return output[: len(training)], output[len(training) :], heads


def fit(rows, vectors):
    if not rows or any(r["split"] != "development" for r in rows):
        raise ValueError("Training requires development papers only")
    groups = [r["paper"] for r in rows]
    folds = GroupKFold(n_splits=5).split(rows, groups=groups)
    selected, search = reward_search.optimize(scores(rows, vectors, tr, va)[:2] for tr, va in folds)
    development, _, heads = scores(rows, vectors, np.arange(len(rows)), np.array([], dtype=int))
    model = reward_search.fit_router(development, selected)
    model["heads"] = heads
    model["format"] = "aerorag-visual-router-v1"
    return model, search


def replay(model, rows, vectors):
    if not rows or any(r["split"] != "test" for r in rows):
        raise ValueError("Replay requires held-out papers")
    if model["format"] != "aerorag-visual-router-v1":
        raise ValueError("Unexpected router format")
    held = []
    for i, row in enumerate(rows):
        predictions = {}
        for name in EXPERTS:
            head = model["heads"][name]
            if head["encoder"] != name or head["sha256"] != visual_encoders.ENCODERS[name].sha256:
                raise ValueError("Encoder mismatch")
            predictions[name] = train_visual.score(head, vectors[name][i])
        predictions["hybrid"] = blend(predictions, row["rule"])
        held.append({k: row[k] for k in ("id", "paper", "label", "rule")} | {"scores": predictions})
    summary, traces = reward_search.evaluate(model, held)
    classes = model["heads"]["dino"]["classes"]
    confusion = {}
    for name, log in traces.items():
        confusion[name] = {
            label: dict(Counter(e["prediction"] or "review" for e in log if e["label"] == label))
            for label in classes
        }
    return {
        "model_sha256": digest(model),
        "papers": len({r["paper"] for r in held}),
        "summary": summary,
        "confusion": confusion,
        "decisions": traces,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "evaluate"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--root", type=Path, default=paper_corpus.ROOT)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument(
        "--fetch-weights",
        action="store_true",
        help="Fetch the two pinned ONNX encoders from GitHub",
    )
    args = parser.parse_args()
    if args.fetch_weights:
        visual_encoders.fetch(args.weights, EXPERTS)
    is_train = args.command == "train"
    split = "development" if is_train else "test"
    rows = [r for r in paper_corpus.prepare(args.root) if r["split"] == split]
    print(f"Encoding {len(rows)} {split} figures", flush=True)
    papers, figures = paper_corpus.manifest()
    reference = digest((papers, figures))
    with threadpool_limits(limits=1):
        vectors = encode(rows, args.weights)
        if is_train:
            model, search = fit(rows, vectors)
            model["corpus_sha256"] = reference
            args.folder.mkdir(parents=True, exist_ok=False)
            save(args.folder / "search.json", search)
            save(args.folder / "model.json", model)
            print(json.dumps(search["trials"][search["selected_index"]], indent=2))
        else:
            model = read(args.folder / "model.json")
            if model["corpus_sha256"] != reference:
                raise ValueError("Corpus changed since training")
            train_ids = {p["id"] for p in papers if p["split"] == "development"}
            expected = [
                {"id": f["id"], "paper": f["paper"]} for f in figures if f["paper"] in train_ids
            ]
            if model["training"] != expected:
                raise ValueError("Saved training references differ from the development set")
            report = replay(model, rows, vectors)
            save(args.folder / "test.json", report)
            print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
