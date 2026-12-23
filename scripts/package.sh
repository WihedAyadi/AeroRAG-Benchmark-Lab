#!/usr/bin/env bash
# Run from the repository root after uv sync. Package only tracked files at HEAD.
set -euo pipefail
out=${1:?Supply an output directory}
python="$PWD/.venv/bin/python"
name="aerorag-$(git rev-parse HEAD)"
mkdir -p "$out"
git archive --format=tar.gz --prefix="$name/" -o "$out/$name.tar.gz" HEAD -- \
  aero native evaluation docs tests results/latest results/step19 results/step20 results/step21 results/step22 results/step23 pyproject.toml uv.lock README.md .env.example \
  Dockerfile compose.yaml compose.llama.yaml .dockerignore scripts/check_docker.py
cd "$out"
sha256sum "$name.tar.gz" > "$name.tar.gz.sha256"
sha256sum --check "$name.tar.gz.sha256"

# Import the unpacked application in isolation from the original checkout.
"$python" - "$name.tar.gz" "$name" <<'PY'
import os
import sys
import tarfile
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as tmp:
    with tarfile.open(sys.argv[1]) as archive:
        archive.extractall(tmp, filter="data")
    root = Path(tmp) / sys.argv[2]
    os.chdir(root)
    sys.path.insert(0, str(root))
    os.environ["AERO_ROOT"] = str(root / ".smoke")
    for path in (
        "uv.lock", "pyproject.toml", "native/pyproject.toml", "native/retrieval.cpp",
        "native/retrieval.hpp", "native/mentions.hpp", "native/builder.hpp", "native/setup.py", "aero/static/app.js", "aero/static/style.css",
        "aero/llama_cpp.py", "evaluation/llama_device.py", "evaluation/llama_tune.py", "evaluation/local_compare.py",
        "results/step23/comparison.json", "evaluation/onnx_retrieval.py",
        "results/step23/llama.json", "results/step23/Modelfile", "results/step23/onnx.json", "results/step22/native.json", "tests/native_retrieval.cpp",
        "Dockerfile", "compose.yaml", "compose.llama.yaml", ".dockerignore", "scripts/check_docker.py",
    ):
        if not Path(path).is_file():
            raise SystemExit(f"Missing file in archive: {path}")

    from fastapi.testclient import TestClient
    from aero.api import app
    from evaluation.corpus import build

    with TestClient(app) as client:
        for path in ("/", "/health", "/benchmark"):
            client.get(path).raise_for_status()
PY
