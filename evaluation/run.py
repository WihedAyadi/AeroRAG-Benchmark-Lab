"""Reproduce the synthetic Kite benchmark in an isolated index."""

import argparse
import csv
import hashlib
import json
import os
import platform
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import get_args

import psutil
from dotenv import load_dotenv

from aero.embedding import encode
from aero.lab import Lab
from aero.models import Mode, QueryConfig
from aero.retrieval import ENGINE

from .cases import resolve
from .corpus import OLD, build
from .metrics import score, stats, summarize

MODES = get_args(Mode)


def elapsed(start):
    return (perf_counter() - start) * 1000


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def ingest(lab, directory, out):
    build(directory)
    events = []
    update = directory / "status.txt"
    latest = update.read_bytes()
    update.write_text(OLD, encoding="utf-8")
    with (out / "ingestion.jsonl").open("w", encoding="utf-8") as log:
        sources = sorted(directory.iterdir())
        for path in [*sources, update]:
            if len(events) == len(sources):
                update.write_bytes(latest)
            event = lab.ingest(path)
            if event.stage != "ready":
                raise RuntimeError(f"{path.name} ingestion failed: {event.error}")
            doc = next(d for d in lab.documents() if d.filename == path.name)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if doc.content_hash != digest:
                raise RuntimeError(f"{path.name}: content hash mismatch")
            row = dict(
                **event.model_dump(),
                sha256=digest,
                version=doc.version,
                pages=doc.pages,
                chunks=doc.chunks,
                warnings=doc.warnings,
            )
            events.append(row)
            print(json.dumps(row), file=log, flush=True)
    chunks = lab.chunks()
    if any("Depot West" in c.text for c in chunks):
        raise RuntimeError("Stale status remained visible")
    return events, resolve(chunks)


def query(lab, config, case):
    start = perf_counter()
    result = lab.query(config)
    wall = elapsed(start)
    metrics = score(case, result, config.top_k, config.mode == "E0")
    timings = dict(result.timings)
    if metrics["success"]:
        timings["solve_ms"] = elapsed(start)
    return dict(
        **result.model_dump(exclude={"evidence", "timings"}),
        timings=timings,
        **case.model_dump(exclude={"relevant"}),
        mode=config.mode,
        provider=config.provider,
        contexts=[e.chunk.text for e in result.evidence],
        retrieved_ids=[e.chunk.id for e in result.evidence],
        relevant_ids=case.relevant,
        wall_ms=wall,
        rss_bytes=psutil.Process().memory_info().rss,
        **metrics,
    )


def runs(lab, cases, options):
    # Prewarm only query embeddings, never answers or retrieval results.
    start = perf_counter()
    encode([case.question for case in cases])
    cold_batch_ms = elapsed(start)
    rows = []
    stopped = False
    with (options.output / "queries.jsonl").open("w", encoding="utf-8") as log:
        for mode in options.modes:
            for case in cases:
                cfg = QueryConfig(question=case.question, mode=mode, provider=options.provider)
                row = query(lab, cfg, case)
                rows.append(row)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                if row["status"] == "error" or (
                    row["status"] == "unavailable" and options.provider != "local"
                ):
                    stopped = True
                    break
            if stopped:
                break
    return rows, cold_batch_ms, stopped


def stage_table(rows):
    keys = sorted({key for row in rows for key in row["timings"]})
    return {key: stats("stage", (r["timings"].get(key) for r in rows)) for key in keys}


def machine():
    # A container may have much lower limits than the host.
    def limit(key):
        file = Path("/sys/fs/cgroup") / key
        return file.read_text().strip() if file.exists() else None

    return {
        "os": platform.platform(),
        "arch": platform.machine(),
        "cpu": platform.processor() or None,
        "logical_cpu": psutil.cpu_count(),
        "system_ram_bytes": psutil.virtual_memory().total,
        "available_ram_bytes": psutil.virtual_memory().available,
        "cpu_max": limit("cpu.max"),
        "memory_max": limit("memory.max"),
        "gpu_vram_bytes": None,
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in (
                "qdrant-client",
                "pymupdf",
                "ragas",
                "langgraph",
                "onnxruntime",
                "rank-bm25",
            )
        },
    }


def report(out, summary, manifest):
    def cell(value):
        return (
            "n/a" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)
        )

    columns = [
        "mode",
        "n",
        "recall",
        "mrr",
        "ndcg",
        "success",
        "search_p50_ms",
        "answer_p50_ms",
        "solve_p50_ms",
        "usd_per_query",
    ]
    lines = [
        "# Kite synthetic benchmark",
        "",
        manifest["started_utc"],
        "",
        "Single client. Original question embeddings warm. Unavailable modes are excluded.",
        "Search and answer are medians in ms. Solve includes verification for successes only.",
        "Cost is estimated provider USD. See summary.csv for sample sizes, means and P95.",
        "",
        "| " + " | ".join(columns) + " |",
        "|" + "---|" * len(columns),
    ]
    for result in summary:
        lines.append("| " + " | ".join(cell(result[k]) for k in columns) + " |")
    lines.extend(
        [
            "",
            f"Document processing P50 was {manifest['processing']['processing_p50_ms']:.2f} ms across {manifest['processing']['processing_n']} ingestion jobs including one update.",
            "",
            "A successful answer contains all reference values and cites every required chunk with valid IDs. E0 bypasses citations. Out-of-scope questions require abstention. These checks do not assess reasoning, contradictions, unsupported extra claims or full citation entailment.",
            "",
            "Ranking uses unique chunk IDs, binary relevance and a fixed precision denominator of five. NDCG uses logarithmic discount. Only answerable retrieval cases enter ranking averages. Abstention is the positive class for out-of-scope detection. Blank cells mean unavailable or undefined, not zero.",
            "",
            "Citation validity measures membership of unique cited IDs in retrieved evidence. Relevance checks membership in the labeled set. Local quotation support checks that cited lines appear in the source chunk and include the manually specified answer or linking fragment for that chunk. It checks excerpt fidelity and relevance, not logical entailment. Uncited responses are excluded from these averages.",
            "",
            "Mean and median use observed samples. P95 uses nearest rank. TTFT includes streamed abstention messages. Stage durations overlap. Throughput excludes benchmark bookkeeping and scoring. RAM is sampled after each query.",
            "",
            "Local output is extracted text. Image and scan scores measure OCR evidence. They cannot establish vision or LLM quality. No productivity or population-level inference is warranted from this small synthetic sample.",
            "",
            "See categories.csv for visual and other slices, queries.jsonl for failures and manifest.json for stage distributions. Run evaluation.judge separately for RAGAS.",
        ]
    )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def save(lab, options, started, events, cases, rows, cold, stopped):
    out = options.output
    summary = []
    categories = []
    stages = {}
    for mode in dict.fromkeys(row["mode"] for row in rows):
        batch = [r for r in rows if r["mode"] == mode]
        summary.append(summarize(batch))
        stages[mode] = stage_table(batch)
        for category in sorted({r["category"] for r in batch}):
            categories.append(
                dict(
                    category=category, **summarize([r for r in batch if r["category"] == category])
                )
            )
    write_csv(out / "summary.csv", summary)
    write_csv(out / "categories.csv", categories)
    duration = sum(e["timings"]["processing_ms"] for e in events) / 1000
    manifest = {
        "started_utc": started,
        "finished_utc": datetime.now(UTC).isoformat(),
        "machine": machine(),
        "engine": ENGINE,
        "models": sorted({r["model"] for r in rows}),
        "concurrency": 1,
        "seed": "fixed order, deterministic corpus; remote generation may vary",
        "cache": "fresh index; warm original query embeddings; rewrites cached on demand",
        "cold_question_batch_ms": cold,
        "stopped_early": stopped,
        "modes": options.modes,
        "config": QueryConfig(question="example", provider=options.provider).model_dump(
            exclude={"question", "mode"}
        ),
        "source": "Original synthetic Kite exhibit records generated by evaluation.corpus; no external sources. SHA-256 for every version in ingestion.jsonl.",
        "documents": len(lab.documents()),
        "chunks": len(lab.chunks()),
        "cases": len(cases),
        "categories": Counter(c.category for c in cases),
        "processing": stats("processing", [e["timings"]["processing_ms"] for e in events]),
        "pages_per_s": sum(e["pages"] for e in events) / duration,
        "chunks_per_s": sum(e["chunks"] for e in events) / duration,
        "ingestion_stages": stage_table(events),
        "query_stages": stages,
        "peak_sampled_rss_bytes": max(r["rss_bytes"] for r in rows),
        "results": Counter(r["status"] for r in rows),
        "failures": [r["mode"] + "/" + r["id"] for r in rows if r["success"] is False],
        "budget_usd": float(os.getenv("AERO_BUDGET_USD", "5")),
        "prices_per_million": {
            k: v
            for k, v in os.environ.items()
            if k
            in {
                f"{options.provider.upper()}_{kind}USD_PER_MILLION"
                for kind in ("INPUT_", "OUTPUT_", "VISION_INPUT_", "VISION_OUTPUT_")
            }
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    report(out, summary, manifest)


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument(
        "--provider", choices=("local", "ollama", "openai", "mistral"), default="local"
    )
    parser.add_argument("--output", type=Path, default=Path("results/latest"))
    opts = parser.parse_args()
    opts.modes = list(dict.fromkeys(opts.modes))
    opts.output.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC).isoformat()
    with TemporaryDirectory() as tmp:
        lab = Lab(Path(tmp) / "index")
        try:
            events, cases = ingest(lab, Path(tmp) / "samples", opts.output)
            rows, cold, stopped = runs(lab, cases, opts)
            save(lab, opts, started, events, cases, rows, cold, stopped)
        finally:
            lab.close()
    if stopped:
        raise SystemExit("Stopped on query/provider error. See the last row of queries.jsonl.")
    print((opts.output / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
