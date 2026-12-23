from pathlib import Path

import numpy as np
import pytest

from aero import embedding
from evaluation import onnx_tune as tune
from evaluation.routing_audit import digest, read


def test_environment_and_bad_thread_counts(monkeypatch):
    monkeypatch.delenv("AERO_ONNX_THREADS", raising=False)
    monkeypatch.delenv("AERO_ONNX_SPIN", raising=False)
    assert embedding.settings() == (2, 1)
    for value in ("", "-1", "0", "257", "1.0", "99999"):
        monkeypatch.setenv("AERO_ONNX_THREADS", value)
        with pytest.raises(ValueError, match="THREADS"):
            embedding.settings()
    monkeypatch.setenv("AERO_ONNX_THREADS", "3")
    monkeypatch.setenv("AERO_ONNX_SPIN", "0")
    assert embedding.settings() == (3, 0)
    monkeypatch.setenv("AERO_ONNX_SPIN", "yes")
    with pytest.raises(ValueError, match="SPIN"):
        embedding.settings()


def test_exact_comparison_excludes_a_changed_vector(monkeypatch):
    monkeypatch.setattr(embedding, "new_session", lambda *args: args)
    monkeypatch.setattr(embedding, "_batch", lambda q, session: np.array([session[0]]))
    base, other = tune.compare([tune.DEFAULT, (1, 0)], ["x"], 2)
    assert base["exact"] and not other["exact"]
    assert tune.select([base, other]) == tune.DEFAULT


def test_selection_guards_median_and_tail():
    base = {"threads": 2, "spin": 1, "median_ms": 10.0, "p95_ms": 12.0, "exact": True}
    fast = {**base, "threads": 4, "median_ms": 8.0}
    assert tune.select([base, fast]) == (4, 1)
    for change in ({"median_ms": 9.9}, {"p95_ms": 13}, {"exact": False}):
        assert tune.select([base, {**fast, **change}]) == tune.DEFAULT


def test_published_mini_lm_selection():
    dev, test = tune.inputs()
    r = read(Path(__file__).resolve().parents[1] / "results/step23/onnx.json")
    assert r["split_sha256"] == digest([dev, test])
    assert r["development_queries"] == len(dev) == 70
    assert r["validation_queries"] == len(test) == 42
    assert list(tune.select(r["development"])) == r["selected"]
    assert tune.select(r["validation"]) == tuple(r["selected"])
    assert r["engine"] == embedding.ENGINE
