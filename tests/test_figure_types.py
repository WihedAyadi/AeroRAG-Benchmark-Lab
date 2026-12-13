"""Test classification separately from interpreting values or retrieving the target."""

import hashlib
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from aero.api import app
from aero.figure_types import classify, describe
from aero.models import Chunk
from aero.parser import parse
from evaluation.visual_fixtures import build


def visual(caption="", **metadata):
    return Chunk(
        id="item",
        document_id="book",
        filename="book.pdf",
        version=1,
        asset_id="a" * 64 + ".png",
        modality="image",
        text="private OCR text",
        metadata={"caption": caption, **metadata},
    )


@pytest.mark.parametrize("variant", [0, 1])
def test_paired_pdf_types(tmp_path, variant):
    build(tmp_path, variant)
    assets = tmp_path / "assets"
    actual = {}
    for path in tmp_path.glob("*.pdf"):
        chunks, *_ = parse(path, "book", 1, assets, lambda *_: None)
        for c in chunks:
            if c.asset_id:
                row = describe(c, assets)
                assert row["size"] and row["reason"]
                actual[path.name, c.page] = row["kind"]
    assert actual == {
        ("orchard.pdf", 1): "Line chart",
        ("orchard.pdf", 2): "Venn diagram",
        ("harbor.pdf", 1): "Bar chart",
        ("harbor.pdf", 2): "Flowchart",
    }


@pytest.mark.parametrize(
    ("caption", "expected"),
    [
        ("The overall architecture of the system", "Architecture"),
        ("A ﬂow\nchart", "Flowchart"),
        ("Figure 1. Comparison of methods", "Unclassified"),
        ("Figure 2. Results of the study", "Unclassified"),
    ],
)
def test_legacy_captions_without_geometry(caption, expected):
    c = visual(caption)
    assert classify(c, {}, None)[0] == expected
    c.modality = "scan"
    assert classify(c, {}, None)[0] == "Page scan"


def test_avoid_mistaking_table_for_line_plot_or_blocks_for_chart(tmp_path):
    png = tmp_path / "img.png"
    Image.new("RGB", (100, 100), "white").save(png)
    g = {
        "size": [100, 100],
        "lines": [[0, y, 100, y + 1] for y in range(60, 100, 10)]
        + [[x, 60, x + 1, 100] for x in range(0, 100, 10)],
    }
    assert classify(visual(), g, png)[0] == "Unclassified"

    def paths(tops):
        return {
            "size": [100, 100],
            "paths": [
                {"items": [["re"]], "bbox": [x, y, x + 10, 95], "fill": [1, 0, 0]}
                for x, y in zip((10, 30, 50), tops, strict=True)
            ],
        }

    assert classify(visual(), paths([10, 10, 10]), png)[0] == "Unclassified"
    assert classify(visual(), paths([10, 30, 60]), png)[0] == "Bar chart"


def test_missing_or_unrelated_geometry_is_not_used(tmp_path):
    data = json.dumps({"asset_id": "other.png", "schema": 1, "size": [5, 5]}).encode()
    name = hashlib.sha256(data).hexdigest() + ".json"
    c = visual(geometry_id=name)
    Image.new("RGB", (50, 50)).save(tmp_path / c.asset_id)
    target = tmp_path / name
    other = tmp_path / "other"
    other.write_bytes(data)
    for mode in ("missing", "symlink", "mismatch", "corrupt"):
        if mode == "symlink":
            target.symlink_to(other)
        elif mode == "mismatch":
            target.unlink()
            target.write_bytes(data)
        elif mode == "corrupt":
            target.write_bytes(b"{}")
        row = describe(c, tmp_path)
        assert row["kind"] == "Unclassified"
        assert row["size"] is None and row["metadata"]["geometry_id"] is None


def test_only_active_visuals_are_listed(tmp_path, monkeypatch):
    monkeypatch.setenv("AERO_ROOT", str(tmp_path / "library"))
    build(tmp_path, 0)
    with TestClient(app) as client:
        assert client.get("/figures").json()["figures"] == []
        lab = app.state.lab
        lab.ingest(tmp_path / "orchard.pdf")
        data = client.get("/figures").json()
        assert data["version"] == lab.state.version and len(data["figures"]) == 2
        for row in data["figures"]:
            assert row["metadata"]["caption"] and "text" not in row
            assert client.get("/assets/" + row["asset_id"]).status_code == 200
        lab.delete(data["figures"][0]["document_id"])
        updated = client.get("/figures").json()
        assert updated["version"] > data["version"] and not updated["figures"]


def test_grid_breaks_do_not_merge_distinct_components():
    def strips(gap):
        return {
            "size": [1000, 1000],
            "regions": [
                {"bbox": [x, top, x + 80, bottom], "rgb": [20, 100, 180]}
                for x, top, bottom in [
                    (10, 100, 600),
                    (10, 600 + gap, 900),
                    (180, 600, 900),
                    (350, 590, 900),
                ]
            ],
        }

    assert classify(visual(), strips(10), None)[0] == "Bar chart"
    assert classify(visual(), strips(40), None)[0] == "Unclassified"
