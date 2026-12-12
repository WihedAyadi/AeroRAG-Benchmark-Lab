import shutil
from hashlib import sha256

import docx
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from aero import parser


def read(path, version=1):
    events = []
    result = parser.parse(
        path,
        "fixture",
        version,
        path.parent / "assets",
        lambda stage, pct: events.append((stage, pct)),
    )
    assert events[0][0] == "parse"
    assert events[-1][0] == "segment"
    assert sorted(pct for _, pct in events) == [pct for _, pct in events]
    return result


def test_markdown_segments_are_stable_and_respect_heading_boundaries(tmp_path, monkeypatch):
    monkeypatch.setenv("AERO_CHUNK_TOKENS", "5")
    monkeypatch.setenv("AERO_OVERLAP_TOKENS", "2")
    path = tmp_path / "rules.md"
    path.write_text(
        "# Calibration\n## Gauges\none two three four five six seven eight\n# Safety\nStop"
    )
    chunks, _, _, _ = read(path)
    assert [c.section for c in chunks] == ["Calibration"] + ["Calibration / Gauges"] * 3 + [
        "Safety"
    ]
    assert chunks[2].text == "one two three four five"
    assert chunks[3].text == "four five six seven eight"
    assert chunks[-1].text == "Safety\n\nStop"
    assert chunks == read(path)[0]
    assert all(a.id != b.id for a, b in zip(chunks, read(path, 2)[0], strict=True))
    assert all(c.page is None for c in chunks)


def test_csv_preserves_units_missing_and_quoted_cells(tmp_path):
    path = tmp_path / "values.csv"
    path.write_text('part,temperature (K),notes\nAX-331,310,"brass, coated"\nAX-332,,\n')
    (table,), _, _, _ = read(path)
    assert table.modality == "table"
    assert "temperature (K)" in table.text
    assert table.metadata == {
        "header": ["part", "temperature (K)", "notes"],
        "rows": [["AX-331", "310", "brass, coated"], ["AX-332", "", ""]],
    }


def test_word_document_order(tmp_path):
    path = tmp_path / "notes.docx"
    document = docx.Document()
    document.add_heading("Archive", 1)
    table = document.add_table(rows=2, cols=1)
    table.cell(0, 0).text = "Date"
    table.cell(1, 0).text = "2024"
    document.add_paragraph("Revision 1")
    document.save(path)
    chunks, _, _, _ = read(path)
    assert [c.modality for c in chunks] == ["text", "table", "text"]
    assert all(c.section == "Archive" for c in chunks)
    assert chunks[1].metadata["rows"] == [["2024"]]


def test_pdf_caption_bbox_native_pixels_and_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(parser.shutil, "which", lambda _: None)
    photo = tmp_path / "figure.png"
    Image.new("RGB", (240, 120), "green").save(photo)
    path = tmp_path / "manual.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((50, 50), "Equipment manual")
        page = doc.new_page()
        page.insert_image(pymupdf.Rect(50, 100, 250, 200), filename=str(photo))
        page.insert_text((50, 220), "Fig. 3. Status of bay 4")
        doc.save(path)
    chunks, pages, warnings, _ = read(path)
    assert pages == 2
    assert chunks[0].page == 1 and chunks[0].text == "Equipment manual"
    assert parser.OCR_MISSING in warnings
    (figure,) = [c for c in chunks if c.asset_id]
    assert figure.page == 2 and figure.modality == "image"
    assert figure.bbox == pytest.approx([50, 100, 250, 200], abs=0.001)
    assert "Status of bay 4" in figure.text
    assert figure.metadata["text_source"] == "caption"
    asset = tmp_path / "assets" / figure.asset_id
    assert sha256(asset.read_bytes()).hexdigest() == asset.stem
    with Image.open(asset) as image:
        assert image.size == (240, 120)


@pytest.mark.skipif(not shutil.which("tesseract"), reason="Requires local Tesseract")
def test_scan_ocr_real(tmp_path):
    photo = tmp_path / "scan.png"
    image = Image.new("RGB", (720, 360), "white")
    ImageDraw.Draw(image).text(
        (60, 100), "PRESSURE 420", font=ImageFont.load_default(size=60), fill="black"
    )
    image.save(photo)
    path = tmp_path / "scan.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=360, height=180)
        page.insert_image(page.rect, filename=str(photo))
        doc.save(path)
    (chunk,), _, warnings, timings = read(path)
    assert not warnings
    assert "420" in chunk.text and chunk.modality == "scan"
    assert chunk.metadata["text_source"] == "ocr" and timings["ocr_ms"] > 0


@pytest.mark.parametrize("name", ["bad.exe", "empty.txt", "invalid.md"])
def test_reject_non_documents(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"" if name == "empty.txt" else b"\x00")
    with pytest.raises(ValueError):
        read(path)


def test_markdown_table_keeps_section_and_following_text(tmp_path):
    path = tmp_path / "parts.md"
    path.write_text("# Bay 4\n| Pin | Width (mm) |\n| :--- | ---: |\n| BZ-8 | 42 |\n# Audit\nReady")
    chunks, _, _, _ = read(path)
    assert [c.modality for c in chunks] == ["text", "table", "text"]
    assert chunks[1].section == "Bay 4"
    assert chunks[1].metadata["rows"] == [["BZ-8", "42"]]
    assert chunks[2].section == "Audit"


def test_visual_text_keeps_ocr_lines_even_when_numbering_restarts(tmp_path, monkeypatch):
    path = tmp_path / "labels.png"
    Image.new("RGB", (450, 240), "white").save(path)
    monkeypatch.setattr(parser.shutil, "which", lambda _: "tesseract")
    monkeypatch.setattr(parser.bar_charts, "extract", lambda *_: None)
    monkeypatch.setattr(parser.figures, "diagram_blocks", lambda *_: [])
    monkeypatch.setattr(
        parser.pytesseract,
        "image_to_data",
        lambda *a, **k: {
            "block_num": [1, 1, 1, 1, 2, 2],
            "par_num": [1] * 6,
            "line_num": [1, 1, 2, 2, 1, 1],
            "text": ["Route", "North", "Section", "Red", "Desk", "Blue"],
            "top": [10, 10, 70, 70, 130, 130],
            "left": [20, 180] * 3,
            "width": [55] * 6,
            "height": [15] * 6,
            "conf": [95] * 6,
        },
    )
    (chunk,), *_ = read(path)
    assert chunk.text == "Route North\n\nSection Red\n\nDesk Blue"
    assert "Red Desk" not in chunk.text
