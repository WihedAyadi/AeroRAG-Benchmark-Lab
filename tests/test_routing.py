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
