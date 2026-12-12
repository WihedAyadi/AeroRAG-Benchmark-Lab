"""Independent layout fixtures for screenshots and process diagrams."""

from contextlib import closing
from dataclasses import replace

import pytest
from PIL import Image, ImageDraw

from aero import charts, figures, parser
from aero.models import Chunk, QueryConfig
from aero.retrieval import Index
from aero.workflow import answer


def word(text, x, y, confidence=95):
    return figures.Word(text, x, y, 8 * len(text), 16, confidence)


def screenshot():
    return [
        word("Shortlist", 10, 8),
        word("Name", 5, 60),
        word("Top", 150, 60),
        word("3", 180, 60),
        word("Item_Label", 195, 60),
        word("Score", 320, 60),
        word("ID", 425, 60),
        word("Blue", 150, 105),
        word("oak", 188, 107),
        word("8.5", 320, 104),
        word("7654", 425, 111),
        word("Group", 5, 145),
        word("Birch", 150, 145),
        word("7", 321, 145),
        word("Ash", 150, 190),
        word("7", 320, 190),
    ]


def test_reject_partial_ambiguous_and_low_confidence_columns():
    words = screenshot()
    assert figures.ranking(words)["rows"] == [["Blue oak", "8.5"], ["Birch", "7"], ["Ash", "7"]]
    for broken in [
        words[:-1],
        words[:-2],
        [*words, word("9", 321, 191)],
        [*words[:-1], replace(words[-1], confidence=50)],
        [*words[:-2], word("Birch", 150, 190), words[-1]],
        [*words[:-2], word("Ash", 150, 175), words[-1]],
    ]:
        assert figures.ranking(broken) is None


@pytest.mark.parametrize("mode", ["E7", "E8"])
def test_screenshot_evidence_keeps_pairs_and_links_discussion(tmp_path, monkeypatch, mode):
    image = tmp_path / "candidates.png"
    Image.new("RGB", (500, 230), "white").save(image)
    monkeypatch.setattr(parser._Parser, "ocr", lambda *_: screenshot())
    (pic,), *_ = parser.parse(image, "doc", 1, tmp_path, lambda *_: None)
    caption = "Figure 9. Shortlist scores."
    pic.metadata["caption"] = caption
    pic.text = caption + "\n" + pic.text
    discussion = Chunk(
        id="d" * 24,
        document_id="doc",
        version=1,
        filename="report.pdf",
        page=1,
        text="Figure 9 shows the shortlist scores for the tree survey with 3 candidates.",
    )
    with closing(Index([pic, discussion], tmp_path / "index")) as index:

        def ask(q):
            return answer(index, 1, QueryConfig(question=q, mode=mode), tmp_path, lambda _: None)

        res = ask("What are the shortlist scores for the tree survey in Fig.9?")
        assert res.status == "answered"
        assert "Blue oak | 8.5\nBirch | 7\nAsh | 7" in res.answer
        assert "7654" not in res.answer and "Group" not in res.answer
        assert set(res.citations) == {pic.id, discussion.id}
        assert res.evidence[0].chunk.asset_id == pic.asset_id
        assert ask("In Figure 9 which tree has score 7654?").status == "abstained"
        assert ask("In Figure 9 which tree has score 3?").status == "abstained"
        assert "7654" in pic.text


def test_saturated_blocks_separate_interleaved_words_and_ignore_connectors():
    image = Image.new("RGB", (500, 130), "white")
    draw = ImageDraw.Draw(image)
    draw.line((50, 65, 450, 65), fill="#4099dd", width=3)
    for x in (10, 170, 330):
        draw.rectangle((x, 15, x + 120, 115), fill="#4099dd")
    words = [
        (50, 45, 95, "Load"),
        (230, 45, 98, "Check"),
        (385, 45, 94, "Publish"),
        (150, 65, 99, "noise"),
        (50, 85, 95, "data"),
        (230, 85, 92, "fields"),
        (385, 85, 95, "report"),
    ]
    assert figures.diagram_blocks(image, lambda _: words) == [
        ("Load data", "blue #4099DD"),
        ("Check fields", "blue #4099DD"),
        ("Publish report", "blue #4099DD"),
    ]
    assert not figures.diagram_blocks(image, lambda _: words[:-1])


def test_repeated_panel_mentions_stop_at_other_figure():
    text = "Figure 8(a) shows preparation. Fig. 8(b) shows completion. Figure 80 shows failure."
    passages = list(
        charts._discussion(
            text, "8", "Figure 8. Cycle.", {"preparation", "completion"}, chart=False
        )
    )
    assert any("preparation" in p and "completion" in p for _, p in passages)
    assert all("failure" not in p for _, p in passages)


def test_pdf_vector_overlay_kept_in_figure_and_sparse_ocr(tmp_path, monkeypatch):
    import pymupdf

    raster = tmp_path / "background.png"
    Image.new("RGB", (360, 180), "white").save(raster)
    path = tmp_path / "system.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_image(pymupdf.Rect(10, 10, 370, 190), filename=str(raster))
        page.draw_rect(pymupdf.Rect(50, 40, 100, 100), fill=(0, 0, 0))
        page.insert_text((25, 210), "Fig. 6. Network training framework.")
        doc.save(path)

    def ocr(self, image, *, positions=False):
        return (
            [(50, 40, 94, "Training"), (80, 40, 96, "data"), (110, 35, 15, "noise")]
            if positions
            else []
        )

    monkeypatch.setattr(parser._Parser, "ocr", ocr)
    chunks, *_ = parser.parse(path, "doc", 1, tmp_path, lambda *_: None)
    hits, reason = charts.select(
        QueryConfig(question="In Figure 6 what training data are shown?"), [], chunks
    )
    assert not reason
    visual = hits[0].chunk
    assert visual.metadata["chart_role"] == "figure"
    assert "Training data" in visual.text and "noise" not in visual.text
    with Image.open(tmp_path / visual.asset_id) as image:
        assert image.getpixel((180, 150)) == (0, 0, 0)


def test_local_vision_uses_measured_colors_only_for_color_questions():
    caption = "Fig. 9. Data pipeline."
    labels = ["Load items", "Transform items", "Save items"]
    figure = Chunk(
        id="9" * 24,
        document_id="doc",
        filename="workflow.pdf",
        version=1,
        modality="image",
        asset_id="a" * 64 + ".png",
        text=caption,
        metadata={
            "caption": caption,
            "diagram_labels": labels,
            "diagram_colors": ["blue #4099DD", "orange #EF8022", ""],
        },
    )
    cfg = QueryConfig(
        mode="E8", provider="ollama_vision", question="What colours are the blocks in Figure 9?"
    )
    hits, reason = charts.select(cfg, [], [figure])
    assert not reason
    assert "Transform items (approximate fill orange #EF8022)" in hits[0].chunk.text
    assert hits[0].chunk.text.endswith("Save items")
    for change in ({"mode": "E7"}, {"provider": "ollama"}, {"question": "Explain Figure 9."}):
        hits, _ = charts.select(cfg.model_copy(update=change), [], [figure])
        assert "approximate fill" not in hits[0].chunk.text
    assert labels == figure.metadata["diagram_labels"]


def test_one_caption_over_three_adjacent_strips(tmp_path, monkeypatch):
    import pymupdf

    monkeypatch.setattr(parser._Parser, "read_visual", lambda *a, **kw: ("Process stages", {}))
    path = tmp_path / "strips.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        for i, color in enumerate(("red", "green", "blue")):
            tile = tmp_path / f"{i}.png"
            Image.new("RGB", (320, 40), color).save(tile)
            page.insert_image(pymupdf.Rect(30, 30 + i * 40, 350, 70 + i * 40), filename=str(tile))
        page.insert_text((45, 170), "Fig. 2. Process stages.")
        doc.save(path)
    chunks, *_ = parser.parse(path, "doc", 1, tmp_path, lambda *_: None)
    (image,) = [c for c in chunks if c.asset_id]
    assert image.bbox == [30, 30, 350, 150]
    with Image.open(tmp_path / image.asset_id) as pixels:
        assert pixels.getpixel((80, 45)) == (255, 0, 0)
        assert pixels.getpixel((80, 310)) == (0, 0, 255)


def test_captioned_vector_chart_is_searchable(tmp_path, monkeypatch):
    import pymupdf

    monkeypatch.setattr(parser._Parser, "read_visual", lambda *a, **kw: ("Annual series", {}))
    path = tmp_path / "output.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        for x in range(40, 180, 20):
            page.draw_rect(pymupdf.Rect(x, 40, x + 16, 115), fill=(0, 0, 1))
        page.insert_text((45, 136), "Fig. 2. Annual output.")
        doc.save(path)
    chunks, *_ = parser.parse(path, "doc", 1, tmp_path, lambda *_: None)
    (pic,) = [c for c in chunks if c.asset_id]
    assert pic.metadata["caption"] == "Fig. 2. Annual output."
    assert "Annual series" in pic.text
