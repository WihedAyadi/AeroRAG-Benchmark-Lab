"""Test controlled benchmark definitions independently of the answer engine."""

import math
import shutil

import pytest

from aero.models import BenchmarkCase, Chunk, Evidence, QueryResult
from aero.parser import parse
from evaluation.cases import LabeledCase, contains, resolve
from evaluation.corpus import build
from evaluation.metrics import ranking, score, stats, summarize


def test_ranking_and_missing_retrieval():
    scores = ranking(["x", "a", "a", "b"], ["a", "b"], 3)
    assert scores["precision"] == pytest.approx(2 / 3)
    assert (scores["recall"], scores["hit"], scores["mrr"]) == (1, 1, 0.5)
    assert scores["ndcg"] == pytest.approx((1 / math.log2(3) + 0.5) / (1 + 1 / math.log2(3)))
    assert all(value == 0 for value in ranking([], ["a"], 5).values())
    assert all(value is None for value in ranking(["x"], [], 5).values())


def test_answer_and_provenance_required():
    case = BenchmarkCase(
        id="v",
        question="both?",
        reference="Red | Blue",
        relevant=["a", "b"],
        category="conflict",
        provenance="fixture",
    )
    evidence = [
        Evidence(chunk=Chunk(id=i, document_id=i, filename=i, version=1, text=label))
        for i, label in zip(("a", "b"), ("Red", "Blue"))
    ]
    result = QueryResult(
        answer="Red, blue",
        citations=["a"],
        evidence=evidence,
        status="answered",
        index_version=1,
        model="test",
    )
    assert not score(case, result, 5, False)["success"]
    result.citations = ["a", "b"]
    assert score(case, result, 5, False)["success"]
    result.citations.append("fake")
    assert not score(case, result, 5, False)["success"]
    assert not contains("B-448 g", "48 g")
    assert not contains("Part SN-731-A", "SN-731")
    assert contains("Mass\n48   g.", "48 g")


def test_abstention_and_unavailable_accounting():
    def row(answerable, status, success):
        return dict(
            mode="E4",
            answerable=answerable,
            status=status,
            success=success,
            estimated_usd=0.1,
            actual_usd=None,
            timings={},
            tokens={},
            wall_ms=12,
            citation_validity=None,
            citation_relevance=None,
            quotation_support=None,
            exact=None,
            **ranking([], [], 5),
        )

    summary = summarize(
        [
            row(True, "abstained", False),
            row(False, "abstained", True),
            row(False, "answered", False),
            row(True, "unavailable", None),
        ]
    )
    assert summary["n"] == 3
    assert summary["unavailable"] == 1
    assert summary["abstention_f1"] == 0.5
    assert summary["success"] == pytest.approx(1 / 3)
    assert summary["usd_per_success"] == pytest.approx(0.3)
    assert summary["actual_usd_per_query"] is None
    assert stats("sample", range(1, 21))["sample_p95_ms"] == 19


@pytest.mark.skipif(not shutil.which("tesseract"), reason="requires Tesseract with English data")
def test_all_benchmark_references_resolve(tmp_path):
    directory = tmp_path / "samples"
    build(directory)
    assets = tmp_path / "assets"
    assets.mkdir()
    chunks = []
    for file in sorted(directory.iterdir()):
        chunks.extend(parse(file, file.stem, 1, assets, lambda *_: None)[0])
    cases = resolve(chunks)
    assert len(cases) == len({case.question for case in cases}) == 26
    assert sum(not case.answerable for case in cases) == 4
    assert {case.modality for case in cases} == {"image", "table", "text", "scan"}
    assert all(len(case.relevant) == 2 for case in cases if case.category == "multi-hop")
    with pytest.raises(ValueError, match="exactly one match"):
        resolve([chunk for chunk in chunks if chunk.modality != "image"])


def test_quotation_support_distinguishes_extra_or_invalid_citations():
    chunk = Chunk(id="a", document_id="d", filename="x", version=1, text="Gate 5. Gate 6.")
    case = LabeledCase(
        id="x",
        question="Gate?",
        reference="Gate 5",
        category="example",
        provenance="fixture",
        relevant=["a"],
        support_fragments={"a": "Gate 5"},
    )
    result = QueryResult(
        answer="“Gate 5.” [a]",
        citations=["a"],
        evidence=[Evidence(chunk=chunk)],
        status="answered",
        index_version=1,
        model="local/test",
    )
    assert score(case, result, 5, False)["quotation_support"] == 1
    result.answer = "“Gate 6.” [a]"
    assert score(case, result, 5, False)["quotation_support"] == 0
    result.answer = "“Gate 5 is closed.” [a] [unknown]"
    metrics = score(case, result, 5, False)
    assert metrics["citation_validity"] == 0.5
    assert metrics["quotation_support"] == 0
    assert not metrics["success"]


def test_regression_gate_rejects_new_failures_even_if_total_is_unchanged():
    from evaluation.cases import CASES
    from evaluation.regression import check

    rows = [
        {
            "provider": "local",
            "mode": mode,
            "id": f"Q{number:02}",
            "question": question,
            "reference": reference,
            "answerable": bool(sources),
            "status": "answered" if sources else "abstained",
            "success": True,
        }
        for mode in ("E7", "E8")
        for number, (_, question, reference, sources) in enumerate(CASES, 1)
    ]
    assert not check(rows)
    for i in (4, 5, 17):
        rows[i].update(success=False, status="abstained")
    assert not check(rows)
    rows[4].update(success=True, status="answered")
    rows[0].update(success=False, status="abstained")
    assert check(rows) == ["E7/Q01 regression (abstained)"]
    rows[0].update(success=True, status="answered")
    rows[5]["status"] = "answered"
    assert check(rows) == ["E7/Q06 regression (answered)"]
    rows[5]["status"] = "abstained"
    assert check(rows[:-1]) == ["E8/Q26 missing"]
    assert check(rows + rows[:1]) == ["E7/Q01 unexpected or duplicate case"]
    rows[0]["provider"] = "ollama"
    assert check(rows) == ["E7/Q01 mismatched case or provider"]
