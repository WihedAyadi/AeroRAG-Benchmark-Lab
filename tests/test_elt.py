"""Keep immutable input revisions separate from published transformations."""

import json
from contextlib import closing
from io import BytesIO
from pathlib import Path
from time import monotonic, sleep

from fastapi.testclient import TestClient
from PIL import Image

from aero import parser
from aero.api import app
from aero.elt import Chunking
from aero.lab import Lab
from aero.models import QueryConfig


def wait(client, job):
    deadline = monotonic() + 20
    while monotonic() < deadline:
        event = client.get("/ingestion/" + job).json()
        if event["progress"] == 100:
            return event
        sleep(0.03)
    raise AssertionError("Timed out waiting for ELT worker")


def test_store_restart_transform_rechunk_and_restore(tmp_path, monkeypatch):
    monkeypatch.setenv("AERO_ROOT", str(tmp_path / "library"))
    name = "manual.txt"
    data = b"Unit AX-321 is green. It travels in crate CX-715."
    with TestClient(app) as client:

        def store(body):
            return client.post("/originals", files={"file": (name, body)}).raise_for_status().json()

        raw = store(data)
        assert store(data)["id"] == raw["id"]
        assert client.get("/documents").json() == []
        assert not client.post("/query", json={"question": "Where is AX-321?"}).json()["evidence"]
        assert client.post("/originals", files={"file": ("alias.txt", data)}).status_code == 400
        assert client.post("/originals", files={"file": ("../bad.txt", data)}).status_code == 400
        assert client.post("/originals", files={"file": ("empty.txt", b"")}).status_code == 400
        assert client.get("/sources/" + raw["document_id"] + "?version=1").status_code == 404

    with TestClient(app) as client:
        saved = client.get("/originals").json()
        assert saved == [{**raw, "active": False}]
        url = "/originals/" + raw["id"]
        endpoint = url + "/transform"
        assert client.post(endpoint, json={"chunk_tokens": 5, "overlap": 5}).status_code == 422
        assert client.post(endpoint, json={"path": "/etc/passwd"}).status_code == 422
        job = client.post(endpoint)
        assert job.status_code == 202
        first = wait(client, job.json()["job_id"])
        assert first["outcome"] == "indexed" and first["pipeline"] == "elt"
        assert first["index_version"] == first["document_version"] == 1
        assert client.delete(url).status_code == 409
        old_ids = {c.id for c in app.state.lab.chunks()}
        options = {"chunk_tokens": 4, "overlap": 1}
        second = wait(client, client.post(endpoint, json=options).json()["job_id"])
        assert second["outcome"] == "rebuilt" and second["index_version"] == 2
        assert second["modality_counts"]["text"] > 1
        assert all(
            c.id not in old_ids and c.origin.original_id == raw["id"]
            for c in app.state.lab.chunks()
        )
        source = "/sources/" + raw["document_id"]
        assert client.get(source + "?version=1").status_code == 404
        assert client.get(source + "?version=2").content == data
        new = client.post("/originals", files={"file": (name, b"Unit AX-321 is blue.")}).json()
        assert new["id"] != raw["id"]
        assert client.get(source + "?version=2").content == data
        job = client.post("/originals/" + new["id"] + "/transform")
        assert wait(client, job.json()["job_id"])["outcome"] == "replaced"
        assert client.get(source + "?version=3").content == b"Unit AX-321 is blue."
        restored = wait(client, client.post(endpoint).json()["job_id"])
        assert restored["document_version"] == 4
        assert client.get(source + "?version=4").content == data
        assert client.get("/documents").json()[0]["chunks"] == 1

    with TestClient(app) as client:
        latest, older = client.get("/originals").json()
        assert latest["id"] == new["id"] and not latest["active"]
        assert older["active"] and [r["version"] for r in older["history"]] == [1, 2, 4]
        assert older["history"][1]["chunking"] == options
        assert older["history"][1]["engine"]
        assert client.delete("/originals/" + new["id"]).status_code == 204
        assert client.delete("/documents/" + raw["document_id"]).status_code == 200
        assert not client.get("/originals").json() and client.post(endpoint).status_code == 404
        assert not list(app.state.lab.sources.iterdir())


def test_failed_replay_keeps_raw_and_previous_index(tmp_path):
    with closing(Lab(tmp_path)) as lab:
        current = lab.store("labels.csv", BytesIO(b"item,color\nAX-321,green"))
        assert lab.replay(current, Chunking()).outcome == "indexed"
        broken = lab.store("labels.csv", BytesIO(b"item,color\nAX-321,blue,extra"))
        event = lab.replay(broken, Chunking())
        assert event.phase == "transform" and event.outcome == "failed"
        assert not lab.state.originals[broken.id].history
        assert (lab.sources / broken.content_hash).exists()
        (lab.sources / broken.content_hash).write_bytes(b"item,color\nAX-321,red")
        assert "checksum" in lab.replay(broken, Chunking()).error
        assert lab.state.version == 1
        assert "green" in lab.query(QueryConfig(question="What color is AX-321?")).answer
        lab.discard(broken.id)
        assert lab.replay(broken, Chunking()).outcome == "failed"
        assert lab.state.version == 1


def test_publication_failure_does_not_advance_history(tmp_path, monkeypatch):
    with closing(Lab(tmp_path)) as lab:
        raw = lab.store("note.txt", BytesIO(b"Gallery Pine."))
        assert lab.replay(raw, Chunking()).stage == "ready"
        state = lab.state.model_dump()
        replace = Path.replace

        def fail(src, target):
            if target == lab.root / "catalog.json":
                raise OSError("simulated failure")
            return replace(src, target)

        monkeypatch.setattr(Path, "replace", fail)
        assert lab.replay(raw, Chunking()).outcome == "failed"
        assert lab.state.model_dump() == state
        assert (lab.sources / raw.content_hash).read_bytes() == b"Gallery Pine."


def test_legacy_etl_catalog_upgrades_once(tmp_path):
    doc = tmp_path / "note.txt"
    doc.write_text("A blue crate.")
    root = tmp_path / "library"
    with closing(Lab(root)) as lab:
        lab.ingest(doc)
    path = root / "catalog.json"
    state = json.loads(path.read_text())
    state.pop("originals")
    for item in state["docs"].values():
        item.pop("original_id")
    for chunk in state["chunks"]:
        chunk["origin"].pop("original_id")
    path.write_text(json.dumps(state))
    doc.unlink()
    with closing(Lab(root)) as lab:
        (raw,) = lab.state.originals.values()
        assert raw.history[0].chunking is None
        assert lab.chunks()[0].origin.original_id == raw.id
        assert lab.state.version == 1
    with closing(Lab(root)) as lab:
        assert list(lab.state.originals) == [raw.id]
        assert lab.replay(raw, Chunking()).document_version == 2


def test_delete_waits_for_pinned_visual_reader(tmp_path, monkeypatch):
    monkeypatch.setattr(parser._Parser, "read_visual", lambda *a, **kw: ("Bay Delta", {}))
    image = BytesIO()
    Image.new("RGB", (30, 30), "green").save(image, "PNG")
    image.seek(0)
    with closing(Lab(tmp_path)) as lab:
        raw = lab.store("diagram.png", image)
        assert lab.replay(raw, Chunking()).outcome == "indexed"
        with lab.snapshot() as (index, _):
            visual = lab.assets / index.chunks[0].asset_id
            lab.delete(raw.document_id)
            assert visual.exists() and not lab.chunks()
        assert not visual.exists()
        assert not (lab.sources / raw.content_hash).exists()
