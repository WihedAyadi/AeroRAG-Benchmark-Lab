"""Compare two retrieval modes on the same synthetic questions and index."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean, median
from tempfile import TemporaryDirectory
from typing import get_args

from aero.embedding import ENGINE, encode
from aero.lab import Lab
from aero.models import Provider, QueryConfig

from . import holdout
from .cases import resolve
from .run import MODES, ingest, machine, query, write_csv

RETRIEVAL_MODES = [mode for mode in MODES if mode != "E0"]


def load_cases(lab, directory, out, split):
    if split == "dev":
        return ingest(lab, directory, out)[1]
    holdout.build(directory)
    for path in sorted(directory.iterdir()):
        event = lab.ingest(path)
        if event.stage != "ready":
            raise RuntimeError(f"{path.name} ingestion failed: {event.error}")
    return resolve(lab.chunks(), holdout.CASES, prefix="H")


def run_pairs(lab, cases, modes, provider, log):
    """Keep A and B labels stable while alternating which query runs first."""
    version = lab.state.version
    encode([case.question for case in cases])
    pairs = []
    for i, case in enumerate(cases):
        pair = {}
        for arm in "AB" if i % 2 == 0 else "BA":
            config = QueryConfig(question=case.question, mode=modes[arm], provider=provider)
            row = query(lab, config, case)
            row["arm"] = arm
            row["abstained"] = row["status"] == "abstained"
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if row["index_version"] != version:
                raise RuntimeError(f"{case.id}/{arm} index changed during comparison")
            if row["status"] in ("unavailable", "error") or row["success"] is None:
                raise RuntimeError(f"{case.id}/{arm} {row['status']}: {row['reason']}")
            pair[arm] = row
        pairs.append((pair["A"], pair["B"]))
    return pairs


def metrics(pairs):
    """Use common denominators. Latency delta is the median of paired differences."""
    results = {}
    for key in (
        "success",
        "exact",
        "recall",
        "mrr",
        "citation_validity",
        "citation_relevance",
        "quotation_support",
        "abstained",
        "images_sent",
        "wall_ms",
        "estimated_usd",
        "actual_usd",
    ):
        matched = [(a[key], b[key]) for a, b in pairs if a[key] is not None and b[key] is not None]
        aggregate = median if key == "wall_ms" else fmean
        results[key] = {
            "n": len(matched),
            "A": aggregate(a for a, _ in matched) if matched else None,
            "B": aggregate(b for _, b in matched) if matched else None,
            "delta": aggregate(b - a for a, b in matched) if matched else None,
        }
    return results


def comparison(a, b):
    if a["success"] and b["success"]:
        return "both pass"
    if a["success"]:
        return "A only"
    return "B only" if b["success"] else "both fail"


def pair_row(a, b):
    row = {
        "id": a["id"],
        "category": a["category"],
        "question": a["question"],
        "reference": a["reference"],
        "outcome": comparison(a, b),
        "delta_ms": b["wall_ms"] - a["wall_ms"],
    }
    for result in (a, b):
        for key in (
            "mode",
            "model",
            "success",
            "status",
            "recall",
            "mrr",
            "citation_validity",
            "citation_relevance",
            "wall_ms",
            "images_sent",
            "estimated_usd",
            "actual_usd",
        ):
            row[f"{result['arm']}_{key}"] = result[key]
        row[f"{result['arm']}_citations"] = " ".join(result["citations"])
    return row


def report(pairs, summary, split, modes, provider):
    def fmt(value):
        return "—" if value is None else f"{value:.5g}"

    lines = [
        f"# Paired A/B · {split} · {provider}",
        "",
        f"{len(pairs)} synthetic questions on one index. Each question runs once per mode.",
        "",
        f"| Metric | Pairs | A ({modes['A']}) | B ({modes['B']}) | B − A |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, result in summary.items():
        values = " | ".join(fmt(result[k]) for k in ("A", "B", "delta"))
        lines.append(f"| {name} | {result['n']} | {values} |")
    lines.extend(
        [
            "",
            "Only pairs with both values enter each metric. Rates range from 0 to 1.",
            "Wall times and paired time differences are medians in ms. Other values are means per query.",
            "Success requires the reference and its citations, or correct abstention.",
            "Small synthetic samples support inspection only.",
            "",
            "| Outcome | Count | Cases |",
            "|---|---:|---|",
        ]
    )
    for label in ("A only", "B only", "both pass", "both fail"):
        ids = [a["id"] for a, b in pairs if comparison(a, b) == label]
        lines.append(f"| {label} | {len(ids)} | {', '.join(ids) or '—'} |")
    return "\n".join(lines) + "\n"


def run(out, split, modes, provider):
    if split not in ("dev", "holdout"):
        raise ValueError("Choose dev or holdout")
    if modes["A"] == modes["B"] or not set(modes.values()) <= set(RETRIEVAL_MODES):
        raise ValueError("Choose two different retrieval modes")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Choose an empty output folder: {out}")
    started = datetime.now(UTC).isoformat()
    with TemporaryDirectory() as tmp:
        lab = Lab(Path(tmp) / "index")
        try:
            cases = load_cases(lab, Path(tmp) / "samples", out, split)
            with (out / "queries.jsonl").open("x", encoding="utf-8") as log:
                pairs = run_pairs(lab, cases, modes, provider, log)
            manifest = {
                "started_utc": started,
                "split": split,
                "modes": modes,
                "engine": ENGINE,
                "config": QueryConfig(question="example", provider=provider).model_dump(
                    exclude={"question", "mode"}
                ),
                "models": {
                    arm: sorted(
                        {row["model"] for pair in pairs for row in pair if row["arm"] == arm}
                    )
                    for arm in modes
                },
                "order": "Alternating AB and BA, original question embeddings warm",
                "index_version": lab.state.version,
                "source_sha256": {doc.filename: doc.content_hash for doc in lab.documents()},
                "machine": machine(),
            }
        finally:
            lab.close()
    summary = metrics(pairs)
    write_csv(out / "pairs.csv", [pair_row(a, b) for a, b in pairs])
    (out / "comparison.json").write_text(
        json.dumps({"manifest": manifest, "metrics": summary}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    text = report(pairs, summary, split, modes, provider)
    (out / "report.md").write_text(text, encoding="utf-8")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", choices=RETRIEVAL_MODES, default="E7")
    parser.add_argument("--b", choices=RETRIEVAL_MODES, default="E8")
    parser.add_argument("--provider", choices=get_args(Provider), default="local")
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    parser.add_argument("--output", type=Path, help="New or empty directory")
    opts = parser.parse_args()
    out = opts.output or Path("results/local/ab") / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    print(f"Results in {out}")
    try:
        print(run(out, opts.split, {"A": opts.a, "B": opts.b}, opts.provider))
    except (FileExistsError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
