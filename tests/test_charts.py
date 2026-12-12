"""Independent chart fixtures. OCR locations are stubbed, pixel analysis is real."""

from contextlib import closing

import pytest
from PIL import Image, ImageDraw

from aero import bar_charts, charts, parser
from aero.models import Chunk, QueryConfig
from aero.retrieval import Index
from aero.workflow import answer


def grouped_bars():
    image = Image.new("RGB", (450, 320), "white")
    pen = ImageDraw.Draw(image)
    colors = ["#267cca", "#dd6612"]
    words = []
    for i, (x, value) in enumerate([(100, 12), (140, 19), (300, 15), (340, 5)]):
        top = 230 - 10 * value
        pen.rectangle((x - 10, top, x + 9, 229), colors[i % 2])
        words.append((x, top - 15, 95, str(value)))
    for x, color in zip([80, 230], colors, strict=True):
        pen.rectangle((x, 285, x + 11, 296), color)
    words.extend(
        [
            (120, 250, 91, "East"),
            (320, 250, 93, "West"),
            (125, 292, 98, "Day"),
            (280, 292, 92, "Night"),
        ]
    )
    return image, words


def test_color_geometry_matches_repeated_series_and_printed_values():
    image, words = grouped_bars()
    assert bar_charts.extract(image, lambda _: words) == {
        "series": ["Day", "Night"],
        "rows": [["East", "12", "19"], ["West", "15", "5"]],
    }
    for broken in [
        words[1:],
        [(100, 95, 94, "120"), *words[1:]],
        [(100, 95, 30, "12"), *words[1:]],
    ]:
        assert bar_charts.extract(image, lambda _, w=broken: w) is None
    ImageDraw.Draw(image).rectangle((230, 285, 241, 296), "green")
    assert bar_charts.extract(image, lambda _: words) is None


def test_chart_metadata_and_ocr_fallback(tmp_path, monkeypatch):
    path = tmp_path / "visits.png"
    image, words = grouped_bars()
    image.save(path)
    monkeypatch.setattr(parser.shutil, "which", lambda _: "tesseract")

    def ocr(self, im, *, positions=False):
        return words if positions else [parser.figures.Word("original OCR", 0, 0, 100, 20, 95)]

    monkeypatch.setattr(parser._Parser, "ocr", ocr)

    def read():
        chunks, *_ = parser.parse(path, "visits", 1, tmp_path, lambda *_: None)
        return chunks[0]

    c = read()
    assert c.asset_id and "East — Day = 12, Night = 19" in c.text
    assert c.metadata["bar_chart"]["series"] == ["Day", "Night"]
    words.clear()
    assert read().text == "original OCR"


def source(id, text, page=4, doc="a", **kwargs):
    return Chunk(
        id=id * 24,
        document_id=doc,
        filename=doc + ".pdf",
        version=1,
        page=page,
        text=text,
        **kwargs,
    )


def visual(id="a", doc="a"):
    caption = "Fig. 3. Network graph of routes."
    return source(
        id,
        caption + "\nUnreliable OCR 782",
        doc=doc,
        modality="image",
        asset_id=id + ".png",
        metadata={"caption": caption},
    )


@pytest.mark.parametrize("mode", ["E7", "E8"])
def test_link_across_pages_without_ocr_or_foreign_references(tmp_path, mode):
    chunks = [
        visual(),
        source(
            "b", "Figure 3 shows red nodes for stations. Edge thickness indicates visits.", page=3
        ),
        source("c", "Figure 30 red nodes mean terminals. Edge thickness indicates losses."),
        source(
            "d", "Figure 3 red nodes mean stores. Edge thickness indicates returns.", doc="foreign"
        ),
    ]
    with closing(Index(chunks, tmp_path)) as index:

        def ask(q):
            return answer(index, 1, QueryConfig(question=q, mode=mode), tmp_path, lambda _: None)

        res = ask("In Fig.3 what do red nodes and edge thickness indicate?")
        assert res.status == "answered" and "visits" in res.answer and "stations" in res.answer
        assert {h.chunk.page for h in res.evidence} == {3, 4}
        assert set(res.citations) == {chunks[0].id, chunks[1].id}
        assert "782" not in res.answer
        assert ask("In Figure 3 what does edge thickness 782 indicate?").status == "abstained"
        assert ask("In Figure 33 what do red nodes indicate?").status == "abstained"


def test_repeated_numbers_require_a_clear_source():
    hits, reason = charts.select(
        QueryConfig(question="Explain Figure 3."), [], [visual(), visual("b", "b")]
    )
    assert hits == [] and "ambiguous" in reason


def test_caption_alone_cannot_establish_exact_graph_values():
    config = QueryConfig(question="Figure 3 red nodes?", mode="E8")
    hits, reason = charts.select(config, [], [visual()])
    assert reason and hits[0].chunk.asset_id == "a.png"
    # A configured vision provider can inspect pixels directly.
    hits, reason = charts.select(config.model_copy(update={"provider": "openai"}), [], [visual()])
    assert not reason and hits[0].chunk.asset_id == "a.png"


def test_chart_lookup_separates_categories_and_checks_reported_decimals():
    caption = "Fig. 2. Comparison of sample scores."
    data = {
        "series": ["Early", "Late"],
        "rows": [["City", "0.40", "0.62"], ["Field", "0.22", "0.31"]],
    }
    pic = source(
        "a",
        caption,
        modality="image",
        asset_id="bar.png",
        metadata={"bar_chart": data, "caption": caption},
    )
    question = "In Figure 2 what are the scores for City in both series?"
    hits, reason = charts.select(QueryConfig(question=question), [], [pic])
    assert not reason
    assert "0.62" in charts.excerpt(question, hits)
    assert "0.31" not in charts.excerpt(question, hits)
    assert not charts.unsupported_values(question, "City has 0.4 and 0.62.", hits)
    assert charts.unsupported_values(question, "City has 0.4 and 0.31.", hits)


def test_a_year_alone_cannot_select_between_papers():
    a, b = visual(), visual("b", "b")
    a.metadata["caption"] = "Fig. 3. Bus routes in 2024."
    b.metadata["caption"] = "Fig. 3. River depth."
    hits, reason = charts.select(
        QueryConfig(question="What did Figure 3 report for 2024?"), [], [a, b]
    )
    assert not hits and "ambiguous" in reason
    hits, _ = charts.select(
        QueryConfig(question="What river depth is shown in Figure 3 for 2024?"), [], [a, b]
    )
    assert hits[0].chunk.id == b.id


def test_figure_subject_tie_uses_filename_to_confirm_paper():
    a, b = visual(), visual("b", "b")
    a.filename = "Seasonal rainfall.pdf"
    a.metadata["caption"] = "Fig. 3. Seasonal rainfall."
    b.filename = "Rainfall.pdf"
    b.metadata["caption"] = "Fig. 3. Rainfall across valleys."
    hits, _ = charts.select(
        QueryConfig(question="In the seasonal rainfall paper, what valleys does Figure 3 show?"),
        [],
        [a, b],
    )
    assert hits[0].chunk.id == a.id


@pytest.mark.parametrize("period", ["between 2017 and 2023", "2017–2023", "2017 to 2023"])
def test_access_date_in_discussion_is_not_a_plotted_year(period):
    image = visual()
    image.metadata["caption"] = f"Fig. 3. Network graph of routes {period}."
    discussion = source("b", "Fig. 3 shows 12 routes in 2023 from records accessed in 2025.")
    question = "How many routes are shown in Figure 3 for 2025?"
    hits, reason = charts.select(QueryConfig(question=question), [], [image, discussion])
    assert not reason and any("2025" in h.chunk.text for h in hits)
    assert "outside" in charts.check(question, hits)
    assert not charts.check(question.replace("2025", "2023"), hits)
