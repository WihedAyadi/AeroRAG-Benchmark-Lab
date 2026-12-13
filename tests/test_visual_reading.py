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
            if probe.kind not in {"bars"}:
                continue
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
