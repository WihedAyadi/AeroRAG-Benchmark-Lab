"""Paired measurements must keep the same questions, evidence and denominators."""

import csv
import hashlib
import json
import shutil
from io import StringIO
from types import SimpleNamespace

import pytest

from evaluation import ab, corpus

MODES = {"A": "E7", "B": "E8"}


@pytest.mark.skipif(not shutil.which("tesseract"), reason="requires English OCR")
def test_holdout_pairs_are_isolated_and_counterbalanced(tmp_path):
    out = tmp_path / "trial"
    report = ab.run(out, "holdout", MODES, "local")
    result = json.loads((out / "comparison.json").read_text())
    manifest = result["manifest"]
    rows = [json.loads(line) for line in (out / "queries.jsonl").read_text().splitlines()]
    assert len(rows) == 20
    assert {row["index_version"] for row in rows} == {manifest["index_version"]}
    assert manifest["modes"] == MODES
    assert result["metrics"]["success"]["n"] == 10
    assert result["metrics"]["images_sent"]["B"] == 0
    assert report == (out / "report.md").read_text()
    with (out / "pairs.csv").open() as stream:
        pairs = list(csv.DictReader(stream))
    assert len(pairs) == len({row["id"] for row in pairs}) == 10
    for i, pair in enumerate(pairs):
        first, second = rows[2 * i : 2 * i + 2]
        assert first["id"] == second["id"] == pair["id"]
        assert first["question"] == second["question"] == pair["question"]
        assert first["relevant_ids"] == second["relevant_ids"]
        assert first["arm"] + second["arm"] == ("BA" if i % 2 else "AB")
        for row in (first, second):
            arm = row["arm"]
            assert row["mode"] == pair[arm + "_mode"] == MODES[arm]
            assert pair[arm + "_citations"] == " ".join(row["citations"])
    dev = tmp_path / "dev"
    corpus.build(dev)
    sources = manifest["source_sha256"]
    assert len(sources) == 6
    assert set(sources).isdisjoint(path.name for path in dev.iterdir())
    assert set(sources.values()).isdisjoint(
        hashlib.sha256(path.read_bytes()).hexdigest() for path in dev.iterdir()
    )
    with pytest.raises(FileExistsError):
        ab.run(out, "holdout", MODES, "local")


def test_paired_deltas_and_missing_costs():
    def row(success, latency, cost):
        return {
            "success": success,
            "exact": success,
            "recall": 1,
            "mrr": 1,
            "citation_validity": None,
            "citation_relevance": None,
            "quotation_support": None,
            "abstained": False,
            "wall_ms": latency,
            "images_sent": 0,
            "estimated_usd": cost,
            "actual_usd": None,
        }

    pairs = [
        (row(True, 1, 0), row(False, 9, 0.25)),
        (row(False, 9, None), row(True, 10, 0.75)),
        (row(True, 10, 0.5), row(True, 15, None)),
    ]
    summary = ab.metrics(pairs)
    assert [ab.comparison(a, b) for a, b in pairs] == ["A only", "B only", "both pass"]
    assert summary["success"]["delta"] == 0
    assert summary["wall_ms"] == {"A": 9, "B": 10, "delta": 5, "n": 3}
    assert summary["estimated_usd"] == {"A": 0, "B": 0.25, "delta": 0.25, "n": 1}
    assert summary["actual_usd"] == {"A": None, "B": None, "delta": None, "n": 0}


@pytest.mark.parametrize("failure", ["error", "unavailable", "index changed"])
def test_incomplete_comparisons_stop_immediately(monkeypatch, failure):
    lab = SimpleNamespace(state=SimpleNamespace(version=1))
    case = SimpleNamespace(id="trial", question="test question")
    log = StringIO()
    monkeypatch.setattr(ab, "encode", lambda questions: None)

    def query(lab, config, case):
        ok = config.mode == "E7"
        return {
            "index_version": 2 if not ok and failure == "index changed" else 1,
            "status": "answered" if ok or failure == "index changed" else failure,
            "success": ok,
            "reason": failure,
        }

    monkeypatch.setattr(ab, "query", query)
    with pytest.raises(RuntimeError, match=failure):
        ab.run_pairs(lab, [case, case], MODES, "local", log)
    assert len(log.getvalue().splitlines()) == 2


@pytest.mark.parametrize("mode", ["E7", "E0"])
def test_exclude_identical_modes_and_uncited_baseline(tmp_path, mode):
    with pytest.raises(ValueError, match="different retrieval modes"):
        ab.run(tmp_path, "dev", {"A": "E7", "B": mode}, "local")
