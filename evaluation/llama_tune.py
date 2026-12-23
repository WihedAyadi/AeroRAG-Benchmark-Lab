"""Tune a local GGUF using llama-bench. Print a loopback-only single-user server command."""

import argparse
import hashlib
import json
import math
import os
import shlex
import subprocess
from pathlib import Path
from statistics import median

from evaluation import llama_device
from evaluation.routing_audit import save


def candidates():
    cores = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    )
    cores = min(256, max(1, cores))
    return sorted({max(1, cores // 2), max(1, cores - 1), cores})


def measure(binary, model, threads, ubatches, flash, prompt, output, repeats, layers, device=None):
    device = device or (llama_device.select(binary) if layers else "none")
    command = [
        str(binary),
        "-m",
        str(model.resolve()),
        "-v",
        "-dev",
        device,
        "-ngl",
        str(layers),
        "-t",
        ",".join(map(str, threads)),
        "-b",
        "512",
        "-ub",
        ",".join(map(str, ubatches)),
        "-fa",
        flash,
        "-p",
        str(prompt),
        "-n",
        str(output),
        "-r",
        str(repeats),
        "-o",
        "json",
    ]
    print("Running", shlex.join(command), flush=True)
    proc = subprocess.run(command, capture_output=True, text=True, check=True)
    rows = json.loads(proc.stdout)
    placement = llama_device.verify(proc.stderr, rows, layers, device)
    trials, info = summarize(rows, threads, ubatches, flash, prompt, output, repeats)
    return trials, {**info, **placement}


def summarize(rows, threads, ubatches, flash, prompt, output, repeats):
    """Require both measurements for every requested configuration."""
    pairs = {}
    expected = {(t, u) for t in threads for u in ubatches}
    for row in rows:
        key = (row["n_threads"], row["n_ubatch"])
        samples = row["samples_ns"]
        sizes = row["n_prompt"], row["n_gen"]
        if (
            key not in expected
            or row["n_batch"] != 512
            or row["flash_attn"] != int(flash == "on")
            or sizes not in {(prompt, 0), (0, output)}
            or len(samples) != repeats
            or any(n <= 0 or not math.isfinite(n) for n in samples)
        ):
            raise ValueError("Unexpected llama-bench measurements")
        pair = pairs.setdefault(key, {})
        stage = "prompt" if sizes[0] else "decode"
        if stage in pair:
            raise ValueError("Duplicate llama-bench measurement")
        pair[stage] = [n / 1e6 for n in samples]
    if pairs.keys() != expected or any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("Missing llama-bench measurement")
    results = []
    for (t, u), pair in sorted(pairs.items()):
        pp, tg = median(pair["prompt"]), median(pair["decode"])
        results.append(
            {
                "threads": t,
                "ubatch": u,
                "flash": flash,
                "prompt_ms": pair["prompt"],
                "decode_ms": pair["decode"],
                "prompt_tps": 1000 * prompt / pp,
                "decode_tps": 1000 * output / tg,
                "estimated_ms": pp + tg,
            }
        )
    return results, {
        k: rows[0][k]
        for k in (
            "build_commit",
            "build_number",
            "cpu_info",
            "gpu_info",
            "model_type",
            "model_n_params",
        )
    }


def choose(rows):
    return min(rows, key=lambda r: r["estimated_ms"])


def server_flags(row, layers, device=None):
    return [
        "--host",
        "127.0.0.1",
        "--port",
        "18086",
        "--alias",
        "aerorag",
        "-c",
        "4096",
        "-np",
        "1",
        "-ngl",
        str(layers),
        "-t",
        str(row["threads"]),
        "-b",
        "512",
        "-ub",
        str(row["ubatch"]),
        "-fa",
        row["flash"],
        "--reasoning",
        "off",
        "--no-webui",
        *(["-dev", device] if device else []),
    ]


def benchmark(args):
    device = llama_device.select(args.bench, args.device) if args.gpu_layers else "none"
    with args.model.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("Expected a local GGUF")
        f.seek(0)
        sha = hashlib.file_digest(f, "sha256").hexdigest()

    def run(threads, batches, flash):
        return measure(
            args.bench,
            args.model,
            threads,
            batches,
            flash,
            args.prompt,
            args.generate,
            args.repeats,
            args.gpu_layers,
            device,
        )

    first, info = run(sorted(set(args.threads)), [256], "on")
    winner = choose(first)["threads"]
    smaller, small_info = run([winner], [64, 128], "on")
    off, off_info = run([winner], [64, 128, 256], "off")
    if info != small_info or info != off_info:
        raise ValueError("Model or runtime changed during the sweep")
    rows = first + smaller + off
    best = choose(rows)
    return {
        "runtime": info,
        "model_sha256": sha,
        "prompt_tokens": args.prompt,
        "generated_tokens": args.generate,
        "repeats": args.repeats,
        "gpu_layers": args.gpu_layers,
        "thread_trials": len(first),
        "trials": rows,
        "selected": rows.index(best),
        "server_flags": server_flags(best, args.gpu_layers, device),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bench", default="llama-bench")
    parser.add_argument("--threads", nargs="+", type=int, default=candidates())
    parser.add_argument("--prompt", type=int, default=256)
    parser.add_argument("--generate", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--device", help="Local device from llama-bench --list-devices, e.g. CUDA0")
    args = parser.parse_args()
    if args.device is not None and not args.gpu_layers:
        parser.error("--device requires a positive --gpu-layers setting")
    if (
        args.output.exists()
        or not args.model.is_file()
        or args.gpu_layers < 0
        or not all(1 <= t <= 256 for t in args.threads)
        or args.repeats < 2
        or min(args.prompt, args.generate) < 1
        or args.prompt + args.generate > 4096
    ):
        parser.error(
            "Use a local model, a new output path, 1..256 threads and at least two repeats within 4096 tokens"
        )
    try:
        report = benchmark(args)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    save(args.output, report)
    print(shlex.join(["llama-server", "-m", str(args.model), *report["server_flags"]]))
