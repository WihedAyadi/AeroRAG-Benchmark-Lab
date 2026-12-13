import pytest

from evaluation.routing_audit import diagnose, digest


def test_agreement_can_be_wrong():
    row = {
        "id": "f",
        "label": "Flowchart",
        "dino": "Architecture",
        "siglip": "Architecture",
        "clip": "Flowchart",
        "pixels": "Table",
        "rules": "Unclassified",
    }
    stats = diagnose([row], {"f": "Flowchart"})
    assert stats["shared_errors"] == [row] and not stats["disagreements"]
    assert stats["confusions"]["clip"] == []
    assert digest([{"a": 1}, {"b": 2}]) != digest([{"b": 2}, {"a": 1}])
    with pytest.raises(ValueError):
        diagnose([row, row], {"f": "Flowchart"})
    with pytest.raises(ValueError):
        diagnose([row], {"f": "Architecture"})


def test_blend_and_out_of_fold_predictions():
    import numpy as np

    from evaluation.visual_ensemble import blend, infer

    scores = {"dino": {"A": 0.8, "B": 0.2}, "siglip": {"A": 0.2, "B": 0.8}}
    assert blend(scores, "Unclassified") == {"A": 0.5, "B": 0.5}
    assert blend(scores, "B") == pytest.approx({"A": 0.45, "B": 0.55})
    labels = np.array(["A", "B"] * 3)
    x = np.array([0, 1] * 4).reshape(-1, 1)
    result = infer(x, labels, [1, 1, 2, 2, 3, 3])
    x[-1] = 1000
    assert result[:-1] == infer(x, labels, [1, 1, 2, 2, 3, 3])[:-1]
    assert len(result) == 8 and result[0]["A"] > 0.5


def test_temperature_uses_development_only():
    from evaluation.calibration import METHODS, adjust, calibrate

    scores = {m: {"A": 0.99, "B": 0.01} for m in METHODS}
    a, b = ({"label": label, "scores": scores} for label in ("A", "B"))
    data = {"reference_sha256": "test", "development": [a, a, b], "test": [a]}
    result = calibrate(data)
    assert result["temperatures"]["hybrid"] > 1
    assert (
        result["development"]["hybrid"]["scaled"]["log_loss"]
        < result["development"]["hybrid"]["raw"]["log_loss"]
    )
    data["test"] = [b]
    assert calibrate(data)["temperatures"] == result["temperatures"]
    with pytest.raises(ValueError):
        adjust({"A": -1, "B": 2}, 1)
