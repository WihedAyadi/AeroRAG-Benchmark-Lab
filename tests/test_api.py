import json
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from aero.api import app
from evaluation.corpus import build


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("AERO_ROOT", str(tmp_path / "runtime"))
    with TestClient(app) as session:
        yield session


def wait_ready(client, job):
    deadline = monotonic() + 20
    while monotonic() < deadline:
        result = client.get("/ingestion/" + job).json()
        if result["progress"] == 100:
            assert result["stage"] == "ready", result
            return result
        sleep(0.03)
    pytest.fail("Ingestion timed out")


def test_files_sse_and_sources(client, tmp_path):
    corpus = tmp_path / "demo"
    build(corpus)
    for filename in ("dispatch.pdf", "parts.csv", "map.png", "fan.md"):
        response = client.post(
            "/documents", files={"file": (filename, (corpus / filename).read_bytes())}
        )
        assert response.status_code == 202
        job = wait_ready(client, response.json()["job_id"])
        assert job["timings"]["processing_ms"] > 0
        assert job["phase"] == "load" and job["outcome"] == "indexed"
        assert job["document_version"] == 1 and sum(job["modality_counts"].values()) > 0
    assert client.get("/health").json()["version"] == 4
    response = client.post(
        "/query/stream",
        json={"mode": "E8", "question": "Which bay is printed on the Kestrel diagram?"},
    )
    messages = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]
    res = messages[-1]["result"]
    assert "".join(m["text"] for m in messages[:-1]) == res["answer"]
    assert "Bay Delta" in res["answer"] and res["status"] == "answered"
    chunk = next(e["chunk"] for e in res["evidence"] if e["chunk"]["id"] == res["citations"][0])
    original = next(d for d in client.get("/documents").json() if d["id"] == chunk["document_id"])
    assert chunk["origin"]["source_sha256"] == original["content_hash"]
    assert chunk["origin"]["method"] == "ocr"
    asset = "/assets/" + chunk["asset_id"]
    assert client.get(asset).content.startswith(b"\x89PNG")
    doc = next(d for d in client.get("/documents").json() if d["filename"] == "dispatch.pdf")
    src = "/sources/" + doc["id"] + "?version=1"
    assert client.get(src).content == (corpus / "dispatch.pdf").read_bytes()
    client.delete("/documents/" + chunk["document_id"]).raise_for_status()
    assert client.get(asset).status_code == 404
    client.delete("/documents/" + doc["id"]).raise_for_status()
    assert client.get(src).status_code == 404
    assert client.post("/query", json={"question": "What is the mass of panel PN-360?"}).json()[
        "citations"
    ]


def test_invalid(client):
    for name, data in [("../x.txt", b"1"), ("y.exe", b"x"), ("empty.txt", b"")]:
        assert client.post("/documents", files={"file": (name, data)}).status_code == 400
    assert client.get("/ingestion/bad").status_code == 404
    assert client.post("/query", json={"question": " "}).status_code == 422
    assert client.post("/query", json={"question": "x", "retry_limit": 3}).status_code == 422
    assert client.delete("/documents/absent").status_code == 404
    assert client.get("/documents").json() == []


def test_inbox(client):
    inbox = app.state.jobs.inbox
    (inbox / "change.txt").write_text("Project Sparrow is green.")
    deadline = monotonic() + 8
    while monotonic() < deadline and not client.get("/documents").json():
        sleep(0.2)
    assert client.get("/documents").json()[0]["source"] == "inbox:change.txt"
