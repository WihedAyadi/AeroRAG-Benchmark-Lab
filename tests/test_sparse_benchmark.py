from pathlib import Path

from aero.retrieval import tokens
from evaluation import paper_corpus
from evaluation.routing_audit import digest, read
from evaluation.sparse_benchmark import LIMITS, TOPICS, benchmark


def test_comparison_exercises_original_and_compiled_search():
    report = benchmark(
        ["Fig.1. Rotor shaft", "Rotor and bearing", "the"], [["rotor"], ["shaft"], ["missing"]]
    )
    assert report["score_vectors_matched"] == report["rerankings_matched"] == 3
    assert report["rankings_matched"] == 3 * len(LIMITS)
    assert len(report["timing"]["postings"]["pass_ms"]) == report["passes"]


def test_report_matches_locked_paper_queries_and_cutoffs():
    report = read(Path(__file__).resolve().parents[1] / "results" / "step21" / "sparse.json")
    papers, _ = paper_corpus.manifest()
    titles = [tokens(p["title"]) for p in papers]
    queries = titles + [q[:3] for q in titles] + [tokens(q) for q in TOPICS]
    assert report["papers_sha256"] == digest(papers)
    assert report["queries_sha256"] == digest(queries)
    assert report["score_vectors_matched"] == report["rerankings_matched"] == len(queries)
    assert report["rankings_matched"] == len(queries) * len(LIMITS)
    assert report["limits"] == list(LIMITS)
    before, after = report["timing"]["scan"], report["timing"]["postings"]
    for key in ("query", "with_reranking"):
        metric = f"median_{key}_ms"
        assert report[f"median_{key}_speedup"] == before[metric] / after[metric]
