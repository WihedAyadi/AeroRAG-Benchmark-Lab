"""Measure visual retrieval, exact answers and image citations on matched PDF pairs."""

import argparse
import io
import json
import re
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import load_dotenv
from PIL import Image

from aero import ollama
from aero.lab import Lab
from aero.models import QueryConfig, QueryResult

from .visual_fixtures import PROBES, Probe, artwork, build


def target_ids(lab, probe, variant):
    """Identify gold chunks independently of search, including a decoded pixel check."""
    matches = []
    with Image.open(io.BytesIO(artwork(probe, variant))) as expected:
        for c in lab.chunks():
            if (
                c.filename != probe.paper
                or c.page != probe.page
                or not c.asset_id
                or c.metadata.get("caption") != probe.caption
            ):
                continue
            with Image.open(lab.assets / c.asset_id) as actual:
                if (
                    actual.size == expected.size
                    and actual.convert("RGB").tobytes() == expected.tobytes()
                ):
                    matches.append(c.id)
    return matches


def grade(result: QueryResult, expected: str, targets: list[str], *, vision=False):
    """A repeated OCR label or a citation to nearby prose cannot earn a pass."""
    ids = {hit.chunk.id for hit in result.evidence if hit.chunk.asset_id}
    selected = ids.intersection(targets)
    refs = set(result.citations)
    cited = bool(refs) and refs <= selected
    # Strip only genuine inline references. Keep all other words and numbers.
    answer = result.answer
    for hit in result.evidence:
        c = hit.chunk
        if c.id in refs:
            marker = f"[{c.id}]"
            answer = answer.replace(f"{marker} ({c.filename}, p. {c.page})", marker)
    for ref in refs:
        if f"[{ref}]" not in answer:
            cited = False
        answer = answer.replace(f"[{ref}]", " ")
    answer = re.sub(r"\s*,\s*", ", ", answer.strip().removesuffix(".").strip())
    if answer.startswith("“") and answer.endswith("”"):
        answer = answer[1:-1]
    exact = answer.casefold() == expected.casefold()
    text = "\n".join(e.chunk.text for e in result.evidence if e.chunk.id in selected)
    # A label or two numbers can be present without their spatial relationship.
    visible = all(
        re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text, re.IGNORECASE)
        for value in expected.split(", ")
    )
    first_image = next((e.chunk.id for e in result.evidence if e.chunk.asset_id), None)
    sent = result.images_sent == 1 and first_image in selected
    return {
        "selected": bool(selected),
        "terms_visible": visible,
        "cited": cited,
        "target_sent": sent,
        "exact": exact,
        "passed": result.status == "answered" and exact and cited and (not vision or sent),
    }


def measure(lab, probe: Probe, variant, mode, provider, targets):
    cfg = QueryConfig(question=probe.question, mode=mode, provider=provider)
    with lab.snapshot() as (index, _):
        initial, _ = index.search(cfg)
    result = lab.query(cfg)
    reference = probe.answers[variant]
    first_ids = [hit.chunk.id for hit in initial]
    return dict(
        kind=probe.kind,
        variant=variant,
        provider=provider,
        mode=mode,
        question=probe.question,
        paper=probe.paper,
        page=probe.page,
        caption=probe.caption,
        reference=reference,
        target_ids=targets,
        indexed=bool(targets),
        first_ids=first_ids,
        top5=bool(set(first_ids).intersection(targets)),
        **grade(result, reference, targets, vision=cfg.vision_enabled),
        result=result.model_dump(),
    )


def summarize(rows):
    summary = {}
    for mode in sorted({r["mode"] for r in rows}):
        trials = [r for r in rows if r["mode"] == mode]
        pairs = {
            probe.kind: {r["variant"] for r in trials if r["kind"] == probe.kind and r["passed"]}
            == {0, 1}
            for probe in PROBES
        }
        summary[mode] = dict(
            provider=trials[0]["provider"],
            cases=len(trials),
            **{
                key: sum(r[key] for r in trials)
                for key in (
                    "indexed",
                    "top5",
                    "selected",
                    "terms_visible",
                    "target_sent",
                    "cited",
                    "exact",
                    "passed",
                )
            },
            abstained=sum(r["result"]["status"] == "abstained" for r in trials),
            errors=sum(r["result"]["status"] in {"error", "unavailable"} for r in trials),
            pairs_passed=sum(pairs.values()),
            pairs=pairs,
        )
    return summary


def run(output: Path, provider="local"):
    modes = ("E8",) if provider == "ollama_vision" else ("E7", "E8")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with (output / "queries.jsonl").open("x", encoding="utf-8") as trace:
        for variant in (0, 1):
            folder = output / f"variant-{variant}"
            folder.mkdir()
            build(folder, variant)
            with TemporaryDirectory() as tmp, closing(Lab(Path(tmp))) as lab:
                for path in sorted(folder.glob("*.pdf")):
                    event = lab.ingest(path)
                    if event.stage != "ready":
                        raise RuntimeError(f"{path.name} ingestion failed: {event.error}")
                for probe in PROBES:
                    targets = target_ids(lab, probe, variant)
                    for mode in modes:
                        row = measure(lab, probe, variant, mode, provider, targets)
                        rows.append(row)
                        print(json.dumps(row), file=trace, flush=True)
    summary = summarize(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", required=True, type=Path, help="New directory for PDFs and traces"
    )
    parser.add_argument("--provider", choices=("local", "ollama_vision"), default="local")
    args = parser.parse_args()
    if args.provider == "ollama_vision":
        load_dotenv()
        if not ollama.installed(vision=True):
            parser.error("Set AERO_OLLAMA_VISION_MODEL to an installed local vision model.")
    summary = run(args.output, args.provider)
    print(json.dumps(summary, indent=2))
    if any(
        s["errors"]
        or s["indexed"] != s["cases"]
        or s["selected"] != s["cases"]
        or (args.provider == "ollama_vision" and s["target_sent"] != s["cases"])
        for s in summary.values()
    ):
        raise SystemExit("Review missing visual evidence or provider errors in queries.jsonl.")


if __name__ == "__main__":
    main()
