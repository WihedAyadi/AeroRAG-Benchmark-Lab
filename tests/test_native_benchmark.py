"""Benchmark integrity checks that also run in a Python-only environment."""

from pathlib import Path

import pytest

from aero.retrieval import tokens
from evaluation import native_benchmark as bench
from evaluation import paper_corpus
from evaluation.routing_audit import digest, read
from evaluation.sparse_benchmark import LIMITS, questions


def test_pairs_alternate_and_evict_before_each_call(monkeypatch):
    events = []
    clock = iter([0, 3000000, 0, 1000000, 0, 1000000, 0, 5000000] * 2)
    monkeypatch.setattr(bench, "perf_counter_ns", lambda: next(clock))

    def run(backend, query):
        events.append((backend, query))
        return query

    methods = {k: lambda q, k=k: run(k, q) for k in bench.BACKENDS}
    record = bench.measure(methods, [0, 1], 2, reset=lambda: events.append("reset"))
    assert events[::2] == ["reset"] * 8
    assert events[1::2] == [
        ("python", 0),
        ("cpp", 0),
        ("cpp", 1),
        ("python", 1),
        ("cpp", 0),
        ("python", 0),
        ("python", 1),
        ("cpp", 1),
    ]
    assert record["python"]["pass_ms"] == [8, 2]
    assert record["cpp"]["pass_ms"] == [2, 8]
    assert record["queries_faster_cpp"] == 0
    assert record["paired_median_saved_ms"] == 0


def test_unpaired_or_unequal_results_cannot_be_reported():
    methods = {"python": lambda q: [q], "cpp": lambda q: [q + 1]}
    with pytest.raises(ValueError, match="Output mismatch"):
        bench.measure(methods, [0], 2)
    for cases, passes in (([], 2), ([0], 0), ([0], 3)):
        with pytest.raises(ValueError, match="even"):
            bench.measure(methods, cases, passes)


def test_published_native_report_uses_the_same_corpus_and_queries():
    folder = Path(__file__).resolve().parents[1] / "results"
    report = read(folder / "step22" / "native.json")
    prior = read(folder / "step21" / "sparse.json")
    papers, _ = paper_corpus.manifest()
    cases = [tokens(q) for q in questions(papers)]
    assert report["papers"] == len(papers)
    assert report["papers_sha256"] == prior["papers_sha256"] == digest(papers)
    assert report["terms_sha256"] == prior["queries_sha256"] == digest(cases)
    assert report["passages"] == prior["passages"]
    assert report["queries"] == len(cases)
    assert report["limits"] == list(LIMITS)
    assert report["verified"] == {
        "score_vectors": len(cases),
        "bm25_rankings": len(cases) * len(LIMITS),
        "graph_rankings_with_paths": len(cases) * len(LIMITS),
        "full_candidate_lists": len(cases),
    }
    for backend in bench.BACKENDS:
        assert len(report["builds"][backend]) == 4
    assert set(report["timing"]) == {
        "bm25",
        "graph",
        "keyword_with_reranking",
        "hybrid_cached",
        "hybrid_uncached",
        "local_answer_uncached",
    }
    for stage in report["timing"].values():
        py, cpp = stage["python"], stage["cpp"]
        assert len(py["pass_ms"]) == len(cpp["pass_ms"]) == report["passes"]
        assert stage["median_speedup"] == pytest.approx(py["median_ms"] / cpp["median_ms"])
        assert stage["throughput_ratio"] == pytest.approx(sum(py["pass_ms"]) / sum(cpp["pass_ms"]))
        assert 0 <= stage["queries_faster_cpp"] <= len(cases)
