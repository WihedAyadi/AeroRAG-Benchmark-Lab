"""Compare local text servers on the same E7 evidence and synthetic answers."""

import argparse
import json
import os
from collections import Counter, defaultdict
from contextlib import closing
from itertools import zip_longest
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import patch

from dotenv import load_dotenv

from aero import embedding, llama_cpp, ollama
from aero.lab import Lab
from aero.models import QueryConfig
from evaluation.metrics import stats
from evaluation.routing_audit import digest, save
from evaluation.run import ingest, query


def interleave(cases):
    """Spread question categories across both early and late measurements."""
    groups = defaultdict(list)
    for case in cases:
        groups[case.category].append(case)
    return [q for group in zip_longest(*groups.values()) for q in group if q is not None]


def summarize(rows):
    arms = list(rows[0]["arms"])
    shared = [r for r in rows if all(v["generated"] for v in r["arms"].values())]
    if not shared:
        raise ValueError("No paired model calls")
    summary = {}
    for arm in arms:
        all_cases = [r["arms"][arm] for r in rows]
        model = [r["arms"][arm] for r in shared]
        summary[arm] = {
            "success": sum(v["success"] for v in all_cases),
            "outcomes": dict(Counter(v["status"] for v in all_cases)),
            "failed_ids": [r["id"] for r in rows if not r["arms"][arm]["success"]],
            "all_median_ms": median(v["wall_ms"] for v in all_cases),
            **stats("model_request", [v["wall_ms"] for v in model]),
            **stats("first_token", [v["ttft_ms"] for v in model]),
            "output_tokens": sum(v["tokens"].get("output", 0) for v in model),
        }
    comparisons = {}
    for arm in arms:
        if arm == "llama_cpp":
            continue
        deltas = [r["arms"][arm]["wall_ms"] - r["arms"]["llama_cpp"]["wall_ms"] for r in shared]
        comparisons[arm] = {
            "llama_cpp_faster": sum(d > 0 for d in deltas),
            "paired_median_saved_ms": median(deltas),
            "same_success": sum(
                r["arms"][arm]["success"] == r["arms"]["llama_cpp"]["success"] for r in rows
            ),
        }
    return {
        "cases": len(rows),
        "paired_model_calls": len(shared),
        "results": summary,
        "relative_to": comparisons,
    }


def compare(lab, cases, ports, log):
    names = {}
    for arm, (provider, port) in ports.items():
        with patch.dict(os.environ, {"AERO_LLAMA_CPP_PORT": str(port)}):
            name = (
                llama_cpp.available_model()
                if provider == "llama_cpp"
                else (ollama.model_name() if ollama.installed() else None)
            )
            if not name:
                raise RuntimeError(f"{arm} model unavailable")
            names[arm] = name
            warm = lab.query(
                QueryConfig(question="Respond only with READY.", mode="E0", provider=provider)
            )
            if warm.status != "answered":
                raise RuntimeError(f"{arm} failed warmup: {warm.reason}")
    embedding.encode([case.question for case in cases])
    rows = []
    arms = list(ports)
    for i, case in enumerate(interleave(cases)):
        order = i % len(arms)
        sample = {"id": case.id, "category": case.category, "arms": {}}
        for arm in arms[order:] + arms[:order]:
            provider, port = ports[arm]
            config = QueryConfig(provider=provider, mode="E7", question=case.question)
            with patch.dict(os.environ, {"AERO_LLAMA_CPP_PORT": str(port)}):
                row = query(lab, config, case)
            if row["status"] in {"unavailable", "error"} or row["success"] is None:
                raise RuntimeError(f"{case.id}/{arm}: {row['reason']}")
            signature = digest([row["retrieved_ids"], row["contexts"]])
            if sample.setdefault("evidence_sha256", signature) != signature:
                raise ValueError("Different evidence across providers")
            sample["arms"][arm] = {
                "generated": row["model"] == names[arm],
                "status": row["status"],
                "success": row["success"],
                "wall_ms": row["wall_ms"],
                "tokens": row["tokens"],
                "ttft_ms": row["timings"].get("ttft_ms"),
                "citations": row["citations"],
                "answer": row["answer"],
            }
            print(case.id, arm, row["status"], row["success"], round(row["wall_ms"]), flush=True)
        print(json.dumps(sample, allow_nan=False), file=log, flush=True)
        rows.append(sample)
    return {
        "models": names,
        "engine": embedding.ENGINE,
        "onnx": embedding.settings(),
        "retrieval": lab.index.backend,
        **summarize(rows),
        "measurements": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--baseline-port", type=int, help="Optional second llama.cpp instance with the same alias"
    )
    args = parser.parse_args()
    load_dotenv()
    port = os.getenv("AERO_LLAMA_CPP_PORT", "18086")
    arms = {"ollama": ("ollama", port), "llama_cpp": ("llama_cpp", port)}
    if args.baseline_port is not None:
        if not 1 <= args.baseline_port <= 65535 or str(args.baseline_port) == port:
            parser.error("Use a distinct valid loopback port for the baseline server")
        arms["llama_baseline"] = ("llama_cpp", args.baseline_port)
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as folder, closing(Lab(Path(folder) / "library")) as lab:
        _, cases = ingest(lab, Path(folder) / "examples", args.output)
        with (args.output / "paired.jsonl").open("x") as log:
            result = compare(lab, cases, arms, log)
        save(args.output / "comparison.json", result)
        print(json.dumps(result["results"], indent=2))


if __name__ == "__main__":
    main()
