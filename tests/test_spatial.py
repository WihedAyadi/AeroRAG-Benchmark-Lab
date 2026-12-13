"""Check figure geometry against known pixels, independently of OCR accuracy."""

import json
from contextlib import closing

import pymupdf as pdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from aero import etl, ollama, parser, spatial
from aero.api import app
from aero.lab import Lab
from aero.models import Evidence


def vector_pdf(path):
    with pdf.open() as doc:
        page = doc.new_page()
        for i in range(4):
            x = 20.25 + 25 * i
            page.draw_rect((x, 70.25 + 5 * i, x + 21, 162), fill=(0, 0, 1))
        page.draw_line((17, 162), (124, 162), color=(1, 0, 0))
        page.insert_text((28, 182), "Figure 3. Harvest by season.")
        page.draw_rect((320, 320, 400, 370), fill=(1, 0, 0))
        doc.save(path)


def test_pixel_mapping_detail_and_scoped_vector_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(parser.shutil, "which", lambda _: None)
    path = tmp_path / "chart.pdf"
    vector_pdf(path)
    assets = tmp_path / "assets"
    chunks, *_ = parser.parse(path, "d", 1, assets, lambda *_: None)
    (c,) = [c for c in chunks if c.asset_id]
    data = json.loads((assets / c.metadata["geometry_id"]).read_bytes())
    assert data["asset_id"] == c.asset_id and data["page_bbox"] == c.bbox
    assert len(data["paths"]) == 5 and not data["paths_truncated"]
    rect, *_, axis = data["paths"]
    assert rect["fill"] == [0, 0, 1] and rect["items"][0][0] == "re"
    assert axis["items"][0][0] == "l" and axis["stroke"] == [1, 0, 0]
    assert axis["bbox"][1] == axis["bbox"][3]
    center = pdf.Point(30, 90) * pdf.Matrix(data["pdf_to_pixels"])
    with Image.open(assets / c.asset_id) as img, Image.open(assets / data["detail_id"]) as detail:
        assert img.size == tuple(data["size"])
        assert detail.size == tuple(data["detail_size"])
        assert detail.width > img.width
        assert img.getpixel(tuple(map(int, center))) == (0, 0, 255)
        scaled = center * pdf.Matrix(data["pixels_to_detail"])
        assert detail.getpixel(tuple(map(int, scaled))) == (0, 0, 255)
    assert c.origin.parser_version == 12
    assert "geometry_id" not in ollama.prompt("What is shown?", [Evidence(chunk=c)])


def test_word_boxes_stay_out_of_the_prompt_and_share_the_asset(tmp_path, monkeypatch):
    monkeypatch.setattr(parser.shutil, "which", lambda _: "tesseract")

    def read(*args, **kwargs):
        return {
            "text": ["Orchid", "Tulip"],
            "left": [5, 58],
            "top": [8, 15],
            "width": [39, 40],
            "height": [10, 12],
            "conf": [94.5, 86],
            "block_num": [1, 1],
            "par_num": [1, 1],
            "line_num": [1, 2],
        }

    monkeypatch.setattr(parser.pytesseract, "image_to_data", read)
    path = tmp_path / "labels.png"
    Image.new("RGB", (110, 42), "white").save(path)
    assets = tmp_path / "assets"
    (c,), *_ = parser.parse(path, "d", 1, assets, lambda *_: None)
    data = json.loads((assets / c.metadata["geometry_id"]).read_text())
    assert data["words"][0] == {
        "text": "Orchid",
        "bbox": [5, 8, 44, 18],
        "confidence": 94.5,
        "line": [1, 1, 1],
        "mode": "default",
    }
    assert data["words"][1]["bbox"] == [58, 15, 98, 27]
    assert data["size"] == [110, 42] and not data["words_truncated"]
    assert c.origin.parser_version == 7 and c.text == "Orchid\n\nTulip"
    assert "94.5" not in ollama.prompt("Which flower?", [Evidence(chunk=c)])


def test_grid_intersections_do_not_break_lines_or_split_filled_shapes():
    img = Image.new("RGB", (600, 270), "white")
    pen = ImageDraw.Draw(img)
    for x in (30, 155, 280):
        pen.line((x, 30, x, 230), fill="black", width=3)
    for y in (30, 130, 230):
        pen.line((30, y, 280, y), fill="black", width=3)
    pen.rectangle((350, 45, 570, 215), fill=(56, 56, 56))
    pen.text((390, 100), "Archive", fill="white")
    b = spatial.boundaries(img)
    assert len(b["lines"]) == 6
    assert all(line[2] < 300 for line in b["lines"])
    assert any(
        left <= 155 < right and top <= 30 and bottom >= 230
        for left, top, right, bottom in b["lines"]
    )
    assert any(r["rgb"] == [56, 56, 56] and r["bbox"][0] >= 350 for r in b["regions"])


def test_limit_and_invalid_box_reporting(monkeypatch):
    monkeypatch.setattr(spatial, "MAX_WORDS", 1)
    words = [parser.figures.Word("point", 10, 10, 10, 8, 85)] * 3
    kept = list(spatial.word_boxes(words, "sparse", (15, 15)))
    data = json.loads(
        spatial.encode("a.png", (15, 15), kept, {"lines": [], "regions": []}, None, None)
    )
    assert data["words_truncated"] and len(data["words"]) == 1
    assert data["words"][0]["bbox"] == [10, 10, 15, 15]
    assert data["words"][0]["mode"] == "sparse"


def test_assets_survive_restart_and_are_retired_with_their_last_reader(tmp_path, monkeypatch):
    monkeypatch.setattr(parser.shutil, "which", lambda _: None)
    path = tmp_path / "chart.pdf"
    vector_pdf(path)
    root = tmp_path / "library"
    with closing(Lab(root)) as lab:
        assert lab.ingest(path).stage == "ready"
        (chunk,) = [c for c in lab.chunks() if c.asset_id]
        names = set(chunk.asset_names())
        assert len(names) == 3
        assert set(next(iter(lab.state.originals.values())).history[0].assets) == names
    monkeypatch.setenv("AERO_ROOT", str(root))
    with TestClient(app) as client:
        lab = app.state.lab
        for name in names:
            response = client.get("/assets/" + name)
            assert response.status_code == 200
            assert response.headers["content-type"] == (
                "image/png" if name.endswith(".png") else "application/json"
            )
        with lab.snapshot():
            lab.delete(chunk.document_id)
            assert all((lab.assets / name).exists() for name in names)
            assert all(client.get("/assets/" + name).status_code == 404 for name in names)
        assert not list(lab.assets.iterdir())


@pytest.mark.parametrize("field", ["geometry_id", "detail_id"])
def test_corrupt_supplement_stops_publication(tmp_path, monkeypatch, field):
    monkeypatch.setattr(parser.shutil, "which", lambda _: None)
    path = tmp_path / "chart.pdf"
    vector_pdf(path)
    assets = tmp_path / "assets"
    records, pages, *_ = parser.extract(path, assets, lambda *_: None)
    c = next(r for r in records if r.asset_id)
    (assets / c.metadata[field]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="corrupted visual"):
        etl.transform(records, pages, path, "d", 1, assets, etl.checksum(path))


def test_touching_fills_with_equal_minimum_channel_stay_separate():
    image = Image.new("RGB", (120, 90), "white")
    pen = ImageDraw.Draw(image)
    pen.rectangle((10, 15, 59, 75), fill=(240, 20, 20))
    pen.rectangle((60, 15, 109, 75), fill=(20, 240, 20))
    left, right = spatial.fill_regions(image)
    assert left["bbox"][2] < right["bbox"][0]
    assert left["rgb"] == [240, 20, 20] and right["rgb"] == [20, 240, 20]
