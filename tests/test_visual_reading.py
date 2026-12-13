"""Artwork changes must change answers with the same caption and question."""

from contextlib import closing

import pytest

from aero.lab import Lab
from aero.plot_readers import bar_answer, scale
from evaluation.visual_fixtures import PROBES, build
from evaluation.visual_rca import measure, target_ids


@pytest.mark.parametrize("variant", [0, 1])
def test_numbered_visual_answers(tmp_path, variant):
    build(tmp_path, variant)
    with closing(Lab(tmp_path / "library")) as lab:
        for path in tmp_path.glob("*.pdf"):
            assert lab.ingest(path).stage == "ready"
        for probe in PROBES:
            targets = target_ids(lab, probe, variant)
            for mode in ("E7", "E8"):
                result = measure(lab, probe, variant, mode, "local", targets)
                assert result["passed"], result["result"]["answer"]
                assert result["terms_visible"]


def test_no_axis_estimate_for_nonlinear_ticks_or_relative_pixels():
    g = {
        "words": [
            {"text": str(t), "bbox": [1, y - 2, 5, y + 2], "confidence": 90, "mode": "default"}
            for y, t in [(100, 0), (75, 10), (50, 20), (25, 30)]
        ]
    }
    assert scale(g, 10, 100) == 2.5
    g["words"][-1]["text"] = "90"
    assert scale(g, 10, 100) is None
    chart = {
        "header": ["Category", "Blue", "Gold"],
        "rows": [["2023", "20 px", "20 px"]],
        "heights": [[20, 20]],
    }
    assert not bar_answer("Which series is tallest in 2023?", chart)
    assert not bar_answer("Blue value in 2023?", chart)


def test_grid_lookup_trend_and_interpolation_bounds():
    from aero.line_charts import line_answer

    data = {"header": ["Series", "2010", "2012", "2014"], "rows": [["Costs", "2", "8", "—"]]}
    assert line_answer("Operational costs in 2012 and 2010?", data)[0] == "8, 2"
    assert "decrease" in line_answer("Cost trend from 2012 to 2010?", data)[0]
    assert line_answer("Interpolate cost in 2011", data)[0] == "≈ 5 (linear interpolation)"
    for question in [
        "Cost in 2011",
        "Estimate cost in 2015",
        "Estimate cost in 2013",
        "Cost in 2014",
        "Other in 2010",
    ]:
        assert line_answer(question, data) is None


def test_venn_does_not_use_pairwise_counts_or_invent_a_zero():
    import numpy as np

    from aero.venn import answer, circles

    assert not circles(np.zeros((120, 100), dtype=bool))
    data = {"rows": [["A ∩ C", "6"]]}
    q = "How many papers lie in the intersection of all three sets?"
    assert answer(q, data) is None
    data["rows"].append(["A ∩ B ∩ C", "9"])
    assert answer(q, data)[0] == "9"
    assert answer("How many in A and C?", data) is None


def test_arrow_geometry_and_ambiguous_paths():
    import numpy as np
    from PIL import Image, ImageDraw

    from aero.flow import answer, direction

    image = Image.new("L", (220, 100))
    draw = ImageDraw.Draw(image)
    a, b = (0, 20, 40, 80), (180, 20, 220, 80)
    draw.line((40, 50, 180, 50), fill=255, width=4)
    assert not direction(np.asarray(image) > 0, a, b)
    draw.polygon([(180, 50), (147, 36), (147, 64)], fill=255)
    mask = np.asarray(image) > 0
    assert direction(mask, a, b) == 1 and direction(mask, b, a) == -1
    assert direction(mask[:, ::-1], a, b) == -1
    assert direction(mask.T, (20, 0, 80, 40), (20, 180, 80, 220)) == 1
    graph = {"rows": [["Start", "Review"], ["Start", "Check"], ["Check", "End"]]}
    assert answer("Which step follows Start?", graph) is None
    assert answer("What follows Start and precedes End?", graph)[0] == "Check"
    assert answer("What follows Start and precedes Missing?", graph) is None


def test_architecture_branch_and_merge():
    import numpy as np
    from PIL import Image, ImageDraw

    from aero.architecture import answer, wires

    boxes = [(10, 70, 60, 110), (180, 10, 240, 60), (180, 125, 240, 175)]
    im = Image.new("L", (250, 185))
    draw = ImageDraw.Draw(im)
    draw.line([(60, 90), (115, 90)], 255, 3)
    draw.line([(180, 35), (115, 35), (115, 150), (180, 150)], 255, 3)
    assert wires(np.asarray(im) > 0, boxes) == []
    for y in (35, 150):
        draw.polygon([(180, y), (165, y - 8), (165, y + 8)], 255)
    assert wires(np.asarray(im) > 0, boxes) == [(0, 1), (0, 2)]
    graph = {"rows": [["Input", "Router"], ["Cache", "Router"]]}
    assert answer("What feeds Router?", graph)[0] == "Input, Cache"
    assert answer("What is downstream of Cache?", graph)[0] == "Router"
    assert not answer("What feeds Unknown?", graph)
    assert not answer("What feeds RouterX?", graph)
