"""Retriever behavior on independent, synthetic examples using real local MiniLM."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import networkx as nx
import pytest

from aero.models import Chunk, QueryConfig
from aero.retrieval import Index, fuse, tokens


def chunk(name, text, **kwargs):
    return Chunk(
        id=name, document_id=name + "-doc", filename=name + ".md", version=1, text=text, **kwargs
    )


@pytest.fixture()
def index(tmp_path):
    chunks = [
        chunk("fan", "Fan FT-03/7 uses bearing BZ-21.", page=7),
        chunk("bearing", "Bearing BZ-21 attaches to collar RB-8."),
        chunk("collar", "Collar RB-8 is green."),
        chunk("weather", "Strong winds and rain delay flights."),
    ]
    with closing(Index(chunks, tmp_path)) as snapshot:
        yield snapshot


def test_bm25_preserves_identifiers(index):
    assert tokens("P/N AX‑2a.1 vs VA_15 1.75") == ["p/n", "ax-2a.1", "vs", "va_15", "1.75"]
    hits, _ = index.search(QueryConfig(question="ft‐03/7", mode="E2"))
    assert [h.chunk.id for h in hits] == ["fan"]
    assert hits[0].ranks == {"bm25": 1}
    assert not index.search(QueryConfig(question="ft-03/8", mode="E2"))[0]


def test_graph_one_hop_and_persisted_sources(index, tmp_path):
    hits, _ = index.search(QueryConfig(question="FT-03/7", mode="E3"))
    # A two-bridge walk through BZ-21 and RB-8 would incorrectly return collar too.
    assert [h.chunk.id for h in hits] == ["fan", "bearing"]
    assert "bz-21" in hits[1].paths[0]
    assert "fan" in hits[1].paths[0]
    data = json.loads((tmp_path / "graph.json").read_text())
    graph = nx.node_link_graph(data, edges="edges")
    assert graph.graph["sources"]["fan"] == ["fan-doc", 1, 7]
    assert graph["ft-03/7"]["bz-21"] == {"relation": "co_occurs", "sources": ["fan"]}
    assert graph.nodes["bz-21"]["mentions"] == ["fan", "bearing"]


def test_graph_rebuild_preserves_only_live_mentions(index, tmp_path):
    with closing(Index(index.chunks[1:], tmp_path)) as updated:
        assert not updated.search(QueryConfig(question="FT-03/7", mode="E3"))[0]
        hits, _ = updated.search(QueryConfig(question="BZ-21", mode="E3"))
        assert hits[0].chunk.id == "bearing"
    data = json.loads((tmp_path / "graph.json").read_text())
    graph = nx.node_link_graph(data, edges="edges")
    assert graph.nodes["bz-21"]["mentions"] == ["bearing"]
    assert "fan" not in graph.graph["sources"]


def test_rrf_uses_ranks_deduplicates_and_keeps_contributions():
    chunks = [chunk("one", "alfa"), chunk("two", "beta"), chunk("three", "gamma")]
    hits = fuse(
        chunks,
        {
            "dense": [(0, 0.99, []), (1, 0.97, []), (0, 0.95, [])],
            "bm25": [(2, 10000, []), (1, 0.01, [])],
        },
    )
    assert len(hits) == 3
    assert hits[0].chunk.id == "two"
    assert hits[0].fused == pytest.approx(2 / 62)
    assert hits[0].scores == {"dense": 0.97, "bm25": 0.01}
    assert hits[1].fused == hits[2].fused == pytest.approx(1 / 61)


def test_dense_search_without_shared_words(index):
    question = "Can bad weather postpone an airplane departure?"
    assert not index.search(QueryConfig(question=question, mode="E2"))[0]
    hits, _ = index.search(QueryConfig(question=question, mode="E1", top_k=1))
    assert [e.chunk.id for e in hits] == ["weather"]
    assert hits[0].ranks == {"dense": 1}


def test_concurrent_hybrid_and_candidate_limit(index):
    config = QueryConfig(question="Bearing BZ-21", mode="E6", top_k=2, candidate_k=1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(index.search, [config] * 8))
    for hits, timings in results:
        assert len(hits) <= 2
        assert hits[0].chunk.id == results[0][0][0].chunk.id
        assert all(h.rerank is not None and max(h.ranks.values()) == 1 for h in hits)
        assert {"graph_ms", "bm25_ms", "dense_ms", "fusion_ms", "rerank_ms"} <= timings.keys()


def test_visual_bonus_requires_intent_and_linked_asset(tmp_path):
    text = "Cabin panel CP-3 diagram"
    chunks = [chunk("manual", text), chunk("figure", text, modality="image", asset_id="panel.png")]
    with closing(Index(chunks, tmp_path)) as visual_index:
        hits, _ = visual_index.search(QueryConfig(question=text, mode="E8"))
        assert hits[0].chunk.asset_id == "panel.png"
        hits, _ = visual_index.search(QueryConfig(question="CP-3", mode="E8"))
        plain, _ = visual_index.search(QueryConfig(question="CP-3", mode="E7"))
        assert hits == plain


def test_rejected_graph_keeps_previous_snapshot(tmp_path, monkeypatch):
    with closing(Index([], tmp_path)) as previous:
        assert not previous.search(QueryConfig(question="P-5"))[0]
    monkeypatch.setattr("aero.retrieval._MAX_GRAPH_REFS", 2)
    with pytest.raises(ValueError, match="graph references"):
        Index([chunk("dense", "P-5 Q-6 R-7")], tmp_path)
    assert not json.loads((tmp_path / "graph.json").read_text())["nodes"]


@pytest.mark.parametrize("mode", ["E7", "E8"])
def test_exact_numbered_reference_preferred_over_unrelated_number(tmp_path, mode):
    chunks = [
        chunk("distractor", "Figure 12. Projected growth in 2 regions."),
        chunk("correct", "Fig.2. Projected growth in regions."),
    ]
    with closing(Index(chunks, tmp_path)) as idx:
        hits, _ = idx.search(QueryConfig(question="Figure 2 projected growth", mode=mode))
        assert hits[0].chunk.id == "correct"


@pytest.mark.parametrize("mode", ["E7", "E8"])
def test_split_questions_keep_two_sources_and_respect_top_k(mode, tmp_path, monkeypatch):
    from aero.workflow import answer

    corpus = [
        chunk(
            "a" * 24,
            "The AURORA garden census found 122 mature trees. " + "Notes on the garden. " * 90,
        ),
        chunk("b" * 24, "The SAPPHIRE catalogue lists 42 rare birds."),
        *[chunk(f"other-{i}", "AURORA garden census methods and mature trees.") for i in range(6)],
    ]
    q = "How many mature trees did the AURORA garden census find, and how many rare birds does the SAPPHIRE catalogue list?"
    with closing(Index(corpus, tmp_path)) as idx:
        cfg = QueryConfig(question=q, mode=mode, top_k=2)
        hits, timings = idx.search(cfg)
        assert [h.chunk.id for h in hits] == ["a" * 24, "b" * 24]
        assert "subqueries_ms" in timings and all(h.subquestion for h in hits)
        result = answer(idx, 1, cfg, None, lambda _: None)
        assert result.status == "answered" and "122" in result.answer and "42" in result.answer
        assert set(result.citations) == {"a" * 24, "b" * 24}

        def partial(config, hits, send, **kwargs):
            assert len(hits) == 2
            return {"model": "fixture", "answer": f"122 trees [{hits[0].chunk.id}]. 42 birds."}

        monkeypatch.setattr("aero.ollama.generate", partial)
        missing = answer(
            idx, 1, cfg.model_copy(update={"provider": "ollama"}), None, lambda _: None
        )
        assert missing.status == "invalid" and "not cited" in missing.reason
        one, _ = idx.search(cfg.model_copy(update={"top_k": 1}))
        assert len(one) == 1 and not one[0].subquestion
        short = answer(idx, 1, cfg.model_copy(update={"context_chars": 512}), None, lambda _: None)
        assert short.status == "abstained"
        assert all(
            not hit.subquestion
            for hit in idx.search(QueryConfig(question="mature trees and rare birds"))[0]
        )


def test_count_needs_both_subjects_and_stays_within_the_best_document():
    from aero.models import Evidence
    from aero.retrieval import _count_hit

    q = "How many records and labels were in the annotated collection?"
    title = chunk("first", "The annotated collection contains records and labels.")
    partial = title.model_copy(
        update={"id": "other", "text": "Earlier work used 25 annotated records."}
    )
    foreign = chunk("second", "The other collection used 100 records and 2 labels.")
    actual = title.model_copy(
        update={"id": "actual", "text": "We compiled 700 records and 8 labels."}
    )
    hits = [Evidence(chunk=c) for c in (title, partial, foreign, actual)]
    assert _count_hit(q, hits[:-1]) is None
    assert _count_hit(q, hits) == hits[-1]


def test_count_span_distinguishes_stages_with_similar_words():
    from aero.retrieval import count_span

    q = "How many proposals survived the second Harbor review?"
    text = "The first Harbor review had 60 proposals. The second review had 28 proposals."
    span = count_span(q, text, 200)
    assert span and text[slice(*span)] == "The second review had 28 proposals."
    assert count_span(q, text.split(".")[0], 200) is None
