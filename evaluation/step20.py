"""Train the Step 20 cascade, replay frozen decisions or classify a local image."""

import argparse
import json
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from evaluation import paper_corpus, step19, visual_cascade, visual_encoders, visual_prompts
from evaluation.reward_search import independent
from evaluation.routing_audit import digest, read, save
from evaluation.visual_ensemble import EXPERTS


def encoder_pool(weights):
    """Load a session on its first invocation and keep it for subsequent figures."""

    @cache
    def get(name):
        return visual_encoders.load(weights, name)

    return get


def development_vectors(rows, weights, path=None):
    """Reuse a local, data-only cache only for these ordered development crops."""
    if not rows or any(r["split"] != "development" for r in rows):
        raise ValueError("Only development images may enter the training cache")
    if path is None:
        return step19.encode(rows, weights)
    key = digest(
        {
            "schema": "step20-v1",
            "rows": [(r["id"], r["sha256"]) for r in rows],
            "encoders": {k: vars(visual_encoders.ENCODERS[k]) for k in EXPERTS},
        }
    )
    if path.exists():
        with np.load(path, allow_pickle=False) as arrays:
            if arrays["key"].item() != key:
                raise ValueError("Cache does not match the training split or encoders")
            vectors = {k: arrays[k] for k in EXPERTS}
            if arrays["sha256"].item() != digest(
                [paper_corpus.sha(x.tobytes()) for x in vectors.values()]
            ):
                raise ValueError("Modified feature cache")
        for name, values in vectors.items():
            if values.shape != (len(rows), visual_encoders.ENCODERS[name].width) or not np.allclose(
                np.linalg.norm(values, axis=1), 1.0, atol=1e-5
            ):
                raise ValueError("Invalid cached vectors")
        return vectors
    vectors = step19.encode(rows, weights)
    path.parent.mkdir(exist_ok=True, parents=True)
    checksum = digest([paper_corpus.sha(vectors[k].tobytes()) for k in EXPERTS])
    with path.open("xb") as stream:
        np.savez(stream, key=key, sha256=checksum, **vectors)
    return vectors


def validate_run(model, search, papers, figures):
    if model["corpus_sha256"] != digest([papers, figures]):
        raise ValueError("Changed corpus")
    train_ids = {p["id"] for p in papers if p["split"] == "development"}
    expected = [{"id": f["id"], "paper": f["paper"]} for f in figures if f["paper"] in train_ids]
    if model["training"] != expected:
        raise ValueError("Wrong development references")
    index = visual_cascade.select(search["trials"])
    if (
        search["model_sha256"] != digest(model)
        or search["selected_index"] != index
        or any(
            search["trials"][index][k] != model["policy"][k] for k in ("early_exit", "review_below")
        )
    ):
        raise ValueError("Training artifacts disagree")


def replay(model, rows, encoders):
    if not rows or any(r["split"] != "test" for r in rows):
        raise ValueError("Regression requires test papers")
    independent(model["training"], rows)
    cascade = visual_cascade.Cascade(model, visual_prompts.load())
    logs = {mode: [] for mode in visual_cascade.MODES}
    for row in rows:
        # Compare all frozen controls on identical embeddings. Memoization is
        # scoped to one crop. Each log charges only its own execution path.
        encode = cache(lambda name, image=row["pixels"]: encoders(name)(image))
        for mode, log in logs.items():
            decision = cascade.predict(encode, row["caption"], mode)
            log.append(visual_cascade.outcome(row, decision))
    return {
        "model_sha256": digest(model),
        "papers": len({r["paper"] for r in rows}),
        "summary": {k: visual_cascade.metrics(v) for k, v in logs.items()},
        "confusion": {
            mode: {
                c: dict(Counter(e["prediction"] or "review" for e in log if e["label"] == c))
                for c in visual_prompts.CLASSES
            }
            for mode, log in logs.items()
        },
        "decisions": logs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "evaluate", "predict"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--root", type=Path, default=paper_corpus.ROOT)
    parser.add_argument("--weights", type=Path, default=step19.WEIGHTS)
    parser.add_argument("--fetch-weights", action="store_true")
    parser.add_argument("--cache", type=Path, help="Optional local training feature archive")
    parser.add_argument("--image", type=Path, help="Local PNG or JPEG for predict")
    parser.add_argument("--caption", default="")
    parser.add_argument("--mode", choices=visual_cascade.MODES, default="selected")
    args = parser.parse_args()
    if args.command == "predict" and not args.image:
        parser.error("predict requires --image")
    if args.command != "train" and args.cache:
        parser.error("--cache only applies to training")
    if args.command != "predict" and (args.image or args.caption or args.mode != "selected"):
        parser.error("--image, --caption and --mode only apply to predict")
    if args.command == "train" and args.folder.exists():
        parser.error("Choose a fresh training directory")
    if args.fetch_weights:
        visual_encoders.fetch(args.weights, EXPERTS)
    get = encoder_pool(args.weights)
    if args.command != "train":
        model = read(args.folder / "model.json")
        search = read(args.folder / "search.json")
        validate_run(model, search, *paper_corpus.manifest())
    if args.command == "predict":
        router = visual_cascade.Cascade(model, visual_prompts.load())
        image = args.image.read_bytes()
        print(
            json.dumps(
                router.predict(lambda name: get(name)(image), args.caption, args.mode), indent=2
            )
        )
        return
    split = "development" if args.command == "train" else "test"
    rows = [r for r in paper_corpus.prepare(args.root) if r["split"] == split]
    print(f"Verified {len(rows)} {split} figures", flush=True)
    if args.command == "train":
        vectors = development_vectors(rows, args.weights, args.cache)
        model, search = visual_cascade.fit(rows, vectors)
        model["corpus_sha256"] = digest(paper_corpus.manifest())
        search["model_sha256"] = digest(model)
        validate_run(model, search, *paper_corpus.manifest())
        args.folder.mkdir(exist_ok=False, parents=True)
        save(args.folder / "model.json", model)
        save(args.folder / "search.json", search)
        print(json.dumps(search["trials"][search["selected_index"]], indent=2))
    else:
        report = replay(model, rows, get)
        save(args.folder / "regression.json", report)
        print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
