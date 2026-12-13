"""Human labels are versioned independently of the retrieval index."""

from contextlib import closing
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from aero.api import app
from aero.elt import Chunking
from aero.figure_reviews import Review, ReviewEdit, retained_reviews
from aero.figure_types import CAPTION_RULES
from aero.lab import Catalog, Lab
from aero.models import Chunk, Document
from evaluation.visual_fixtures import build


def test_review_restart_edit_clear_and_stale_browser(tmp_path, monkeypatch):
    root = tmp_path / "library"
    monkeypatch.setenv("AERO_ROOT", str(root))
    build(tmp_path, 0)
    with TestClient(app) as client:
        lab = app.state.lab
        assert lab.ingest(tmp_path / "orchard.pdf").stage == "ready"
        report = client.get("/figures").json()
        assert {name for name, _ in CAPTION_RULES} <= set(report["labels"])
        assert "Unclassified" not in report["labels"]
        row, other = report["figures"]
        assert row["review"] is None and row["kind"] == "Line chart"
        url = f"/figures/{row['id']}/review"
        data = {"label": "Line chart", "expected_revision": 0}
        for bad in [
            {"label": "Line chart"},
            {**data, "label": "Unclassified"},
            {**data, "suggestion": "Other"},
            {**data, "expected_revision": False},
        ]:
            assert client.put(url, json=bad).status_code == 422
        assert client.put("/figures/fake/review", json=data).status_code == 404
        assert client.get("/feedback/figures").json()["events"] == []
        index = lab.index
        saved = client.put(url, json=data).raise_for_status().json()
        assert lab.index is index and lab.state.version == report["version"]
        first = saved["review"]
        (event,) = client.get("/feedback/figures").json()["events"]
        assert event["decision"] == "confirm" and event["reward"] == 1
        assert first["label"] == first["suggestion"] == "Line chart"
        assert datetime.fromisoformat(first["reviewed_at"]).tzinfo
        assert client.get("/health").json()["review_version"] == saved["review_version"]
        assert client.put(url, json=data).status_code == 409
        assert all("review" not in c.metadata for c in lab.chunks())

    with TestClient(app) as client:
        rows = client.get("/figures").json()["figures"]
        assert rows[0]["review"] == first and rows[1] == other
        updated = {"expected_revision": first["revision"], "label": "Scatter plot"}
        second = client.put(url, json=updated).raise_for_status().json()["review"]
        (updated_event,) = client.get("/feedback/figures").json()["events"]
        assert updated_event["decision"] == "correct" and updated_event["reward"] == -1
        assert updated_event["prediction"] == "Line chart"
        assert second["revision"] > first["revision"]
        row = client.get("/figures").json()["figures"][0]
        assert row["kind"] == second["suggestion"] == "Line chart"
        assert row["review"]["label"] == "Scatter plot"
        undo = {"label": None, "expected_revision": first["revision"]}
        assert client.put(url, json=undo).status_code == 409
        undo["expected_revision"] = second["revision"]
        assert client.put(url, json=undo).raise_for_status().json()["review"] is None
        assert client.get("/feedback/figures").json()["events"] == []
        assert client.get("/figures").json()["figures"] == report["figures"]


def test_rebuild_replacement_and_deletion(tmp_path, monkeypatch):
    path = tmp_path / "chart.png"
    Image.new("RGB", (150, 80), "red").save(path)
    monkeypatch.setenv("AERO_ROOT", str(tmp_path / "lab"))
    with TestClient(app) as client:
        lab = app.state.lab
        lab.ingest(path)
        first = lab.chunks()[0]
        assert first.asset_id
        edit = ReviewEdit(label="Decorative", expected_revision=0)
        saved = lab.review_figure(first.id, edit)["review"]
        assert saved.suggestion == "Unclassified"
        (event,) = client.get("/feedback/figures").json()["events"]
        assert event["decision"] == "assign" and event["reward"] is None
        raw = next(iter(lab.state.originals.values()))
        other = tmp_path / "notes.txt"
        other.write_text("Unrelated document.")
        lab.ingest(other)
        assert lab.state.reviews == {first.id: saved}
        assert (
            client.put(f"/figures/{lab.chunks()[-1].id}/review", json=edit.model_dump()).status_code
            == 404
        )
        assert lab.replay(raw, Chunking()).outcome == "rebuilt"
        new = client.get("/figures").json()["figures"][0]
        assert new["id"] != first.id and new["review"] == saved.model_dump()
        assert client.put(f"/figures/{first.id}/review", json=edit.model_dump()).status_code == 404
        Image.new("RGB", (150, 80), "blue").save(path)
        assert lab.ingest(path).outcome == "replaced"
        assert not lab.state.reviews
        current = lab.chunks()[-1]
        lab.review_figure(current.id, edit)
        lab.delete(current.document_id)
        assert not lab.state.reviews
        assert not client.get("/figures").json()["figures"]


def test_duplicate_images_do_not_borrow_labels():
    def chunk(name, page):
        return Chunk(
            id=name,
            document_id="a",
            filename="book.pdf",
            version=1,
            text="figure",
            page=page,
            modality="image",
            asset_id="same.png",
        )

    doc = Document(
        id="a",
        filename="book.pdf",
        version=1,
        content_hash="one",
        mime="application/pdf",
        source="upload",
        created_at="today",
        pages=2,
        chunks=2,
    )
    review = Review(label="Table", suggestion="Unclassified", reviewed_at="today", revision=1)
    state = Catalog(
        docs={"a": doc}, chunks=[chunk("first", 1), chunk("second", 2)], reviews={"first": review}
    )
    single = [chunk("new", 1), chunk("another", 2)]
    assert retained_reviews(state, "a", doc, single) == {"new": review}
    assert not retained_reviews(state, "a", doc, [*single, chunk("duplicate", 1)])
    state.chunks.append(chunk("old_duplicate", 1))
    assert not retained_reviews(state, "a", doc, single)


def test_review_atomic_failure(tmp_path, monkeypatch):
    root = tmp_path / "lab"
    path = tmp_path / "icon.png"
    Image.new("RGB", (100, 100), "red").save(path)
    with closing(Lab(root)) as lab:
        lab.ingest(path)
        chunk = lab.chunks()[0]
        original = Path.replace

        def fail(self, target):
            if target == root / "catalog.json":
                raise OSError("cannot commit")
            return original(self, target)

        monkeypatch.setattr(Path, "replace", fail)
        with pytest.raises(OSError, match="cannot commit"):
            lab.review_figure(chunk.id, ReviewEdit(label="Other", expected_revision=0))
        assert not lab.state.reviews and lab.state.review_version == 0
    with closing(Lab(root)) as lab:
        assert not lab.state.reviews
