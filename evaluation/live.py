"""Measure searchable freshness during a real OCR replacement, in an isolated library."""

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

from aero.jobs import Jobs
from aero.lab import Lab
from aero.models import QueryConfig

from .corpus import _card


def run(root):
    path = root / "badge.png"
    lab = Lab(root / "index")
    jobs = Jobs(lab)
    try:
        path.write_bytes(_card(["Synthetic exhibit", "Marlin gallery: Silver"]))
        first = lab.ingest(path)
        if first.stage != "ready":
            raise RuntimeError(first.error)
        question = QueryConfig(question="What is the Marlin gallery?", mode="E8")
        initial = lab.query(question)
        if "Silver" not in initial.answer:
            raise ValueError("Initial OCR not visible")
        path.write_bytes(_card(["Synthetic exhibit", "Marlin gallery: Amber"]))
        probes = []
        begin = perf_counter()
        with path.open("rb") as stream:
            job = jobs.submit(path.name, stream, accepted=begin)
        while perf_counter() - begin < 30:
            result = lab.query(question)
            elapsed = (perf_counter() - begin) * 1000
            event = jobs.recent()[0]
            if event.error:
                raise RuntimeError(event.error)
            text = " ".join(e.chunk.text for e in result.evidence)
            current = result.index_version == first.index_version + 1
            expected, retired = ("Amber", "Silver") if current else ("Silver", "Amber")
            if expected not in result.answer or retired in text or result.status != "answered":
                raise ValueError("Mixed or missing evidence during publication")
            probes.append(
                {
                    "elapsed_ms": elapsed,
                    "index_version": result.index_version,
                    "answer_ms": result.timings["answer_ms"],
                    "value": expected,
                }
            )
            if current and event.stage == "ready":
                break
            sleep(0.01)
        else:
            raise TimeoutError("New version wasn't searchable within 30 s")
        counts = Counter(p["value"] for p in probes)
        if not counts["Silver"] or not counts["Amber"] or job.job_id != event.job_id:
            raise ValueError("No overlap observed")
        return {
            "date": datetime.now(UTC).isoformat(),
            "question": question.model_dump(),
            "version_counts": counts,
            "first_visible_ms": next(p["elapsed_ms"] for p in probes if p["value"] == "Amber"),
            "processing_ms": event.timings["processing_ms"],
            "observations": probes,
        }
    finally:
        jobs.close()
        lab.close()


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        report = run(Path(folder))
    dest = Path("results/latest/live.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(dest, report["version_counts"], report["first_visible_ms"])
