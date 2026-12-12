"""Build and exercise a disposable Compose project. Run from the repository root."""

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from uuid import uuid4

import httpx

from evaluation.corpus import build


def main():
    project = "aerorag-check-" + uuid4().hex[:12]

    def compose(*args, capture=False):
        result = subprocess.run(
            [
                "docker",
                "compose",
                "-f",
                "compose.yaml",
                "-p",
                project,
                "--env-file",
                "/dev/null",
                *args,
            ],
            env={**os.environ, "AERO_PORT": "0", "COMPOSE_PROFILES": ""},
            check=True,
            text=True,
            stdout=subprocess.PIPE if capture else None,
        )
        return result.stdout.strip() if capture else None

    def start():
        compose("up", "--no-build", "--wait", "--wait-timeout", "120", "api")
        address = compose("port", "api", "8765", capture=True)
        assert address.startswith("127.0.0.1:"), address
        assert compose("exec", "-T", "api", "id", "-u", capture=True) == "10001"
        return httpx.Client(base_url="http://" + address, timeout=30, trust_env=False)

    services = json.loads(
        compose("--profile", "ollama", "config", "--format", "json", capture=True)
    )["services"]
    assert services["api"]["read_only"]
    assert len(services["api"]["ports"]) == 1
    assert services["ollama"]["user"] == "1000:1000"
    assert not services["ollama"].get("ports")
    assert services["ollama"]["network_mode"] == "service:api"
    assert services["ollama"]["environment"]["OLLAMA_HOST"] == "127.0.0.1:11434"

    with TemporaryDirectory() as directory:
        build(Path(directory))
        image = (Path(directory) / "map.png").read_bytes()
    try:
        compose("build", "api")
        with start() as client:
            assert client.get("/health").json()["ocr"]
            assert client.get("/benchmark").json()["summary"]
            assert client.get("/documents").json() == []
            job = (
                client.post("/documents", files={"file": ("map.png", image)})
                .raise_for_status()
                .json()
            )
            deadline = monotonic() + 60
            while monotonic() < deadline:
                event = client.get("/ingestion/" + job["job_id"]).raise_for_status().json()
                if event["progress"] == 100:
                    break
                sleep(0.25)
            assert event["stage"] == "ready", event
            docs = client.get("/documents").json()
            assert len(docs) == 1
        compose("stop", "api")
        assert "Application shutdown complete" in compose("logs", "api", capture=True)
        # Remove the container so its writable layer cannot mask a missing volume.
        compose("down")
        with start() as client:
            assert client.get("/documents").json() == docs
            assert client.get("/sources/" + docs[0]["id"] + "?version=1").content == image
            result = (
                client.post(
                    "/query",
                    json={"mode": "E8", "question": "Which bay is printed on the Kestrel diagram?"},
                )
                .raise_for_status()
                .json()
            )
            assert result["status"] == "answered" and "Bay Delta" in result["answer"]
            assert result["citations"] and result["index_version"] == event["index_version"]
            asset = result["evidence"][0]["chunk"]["asset_id"]
            assert client.get("/assets/" + asset).content.startswith(b"\x89PNG")
        print("Verified non-root API, OCR, graceful shutdown and retrieval after recreation.")
    except Exception:
        compose("logs", "--tail", "50")
        raise
    finally:
        # Only this invocation's randomly named project owns these resources.
        compose("down", "--volumes", "--rmi", "local")


if __name__ == "__main__":
    main()
