"""Differential checks for the optional C++ retrieval backend."""

import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from aero.models import Chunk, QueryConfig
from aero.native import NativeLexical, load_backend
from aero.retrieval import Index, Mentions, _rerank, fuse, references, tokens
from aero.sparse import BM25Index


@pytest.fixture(scope="module")
def cpp():
    return pytest.importorskip("aerorag_native")


def chunk(i, text, **attrs):
    return Chunk(
        id=f"c-{i}", document_id=f"d-{i}", filename=f"manual-{i}.pdf", version=1, text=text, **attrs
    )


def test_missing_optional_package_and_explicit_selection(monkeypatch, tmp_path):
    monkeypatch.delenv("AERO_RETRIEVAL_BACKEND", raising=False)
    monkeypatch.setitem(sys.modules, "aerorag_native", None)
    assert load_backend() is None
    with closing(Index([], tmp_path)) as index:
        assert index.backend == "python"
        assert index.search(QueryConfig(question="FT-03/7")) == ([], {})
    monkeypatch.setenv("AERO_RETRIEVAL_BACKEND", "cpp")
    assert load_backend("python") is None
    with pytest.raises(RuntimeError, match="--extra native"):
        load_backend()
    with pytest.raises(ValueError, match="AERO_RETRIEVAL_BACKEND"):
        load_backend("typo")
    monkeypatch.setitem(sys.modules, "aerorag_native", SimpleNamespace(API_VERSION=-1))
    with pytest.raises(RuntimeError, match="Incompatible"):
        load_backend("auto")


def test_keyword_scores_and_tie_order_with_repeated_unicode_terms(cpp):
    rng = np.random.default_rng(22)
    vocab = ["gear", "σ", "β-21", "P/N", "shaft", "AX‑7.2", "1.25", "VA_1", "Öl", "转子", "the"]
    docs = [tokens(" ".join(rng.choice(vocab, size=n))) for n in rng.integers(0, 70, 180)]
    docs.extend([["tie", "term"]] * 150 + [[], [], ["single"]])
    py = BM25Index(docs)
    native = cpp.LexicalIndex(iter(docs))
    queries = [[], [""], ["absent"], ["tie"], ["single"], ["σ", "shaft", "σ"]]
    queries.extend(tokens(" ".join(rng.choice(vocab, size=n))) for n in rng.integers(1, 30, 100))

    def check(q):
        assert np.array_equal(py.get_scores(q), native.get_scores(q))
        for k in (0, 1, 5, 20, 100, 2000):
            assert py.search(q, k) == native.search(q, k)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(check, queries))
    assert cpp.LexicalIndex([]).search(["word"], 10) == []


def test_graph_deduplication_named_neighbor_limits_and_path_order(cpp, tmp_path):
    # Fourteen equal-IDF bridges test stable top-12 selection. More than 32
    # destinations test the per-neighbor cap and multiple paths to a shared row.
    codes = [f"AX-{i}" for i in range(14)]
    texts = [f"rotor {code}." for code in codes]
    texts.extend([" ".join(codes)] * 36)
    texts.extend([" ".join(f"key{i}" for i in range(10)), "RÉGULATEUR β-21 P/N. rotor AX-0."])
    chunks = [chunk(i, t) for i, t in enumerate(texts)]
    before = Mentions(chunks, tmp_path / "py")
    after = Mentions(chunks, tmp_path / "cpp", cpp)
    assert (tmp_path / "py/graph.json").read_bytes() == (tmp_path / "cpp/graph.json").read_bytes()
    questions = [["rotor"], ["rotor", "rotor", "ax-3"], ["absent"], tokens("RÉGULATEUR P/N β-21")]
    questions.extend([tokens(t) for t in texts])

    def check(terms):
        for limit in (1, 7, 20, 100):
            assert before.search(terms, limit) == after.search(terms, limit)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(check, questions))
    assert len(after.search([f"key{i}" for i in range(10)], 1)[0][2]) == 6


def test_reranking_covers_reference_aliases_without_inventing_pairs(cpp):
    chunks = [
        chunk(0, "Fig.2. Rotor and BZ-21 bearing", section="P/N AX‑3", asset_id="diagram.png"),
        chunk(1, "Table 2. Bearing housing beside AX-3."),
        chunk(2, "The and"),
        chunk(3, "Housing housing housing and rotor."),
    ]
    texts = [c.section + " " + c.text for c in chunks]
    native = NativeLexical(cpp, (tokens(t) for t in texts), {c.id: i for i, c in enumerate(chunks)})
    ranks = {"dense": [(i, 0.75, []) for i in range(len(chunks))]}
    for q in (
        "Figure 2 rotor",
        "Fig.2 bearing",
        "Table 2",
        "housing housing housing",
        "AX-3",
        "the",
        "missing",
        "β-21",
    ):
        a, b = fuse(chunks, ranks), fuse(chunks, ranks)
        _rerank(a, tokens(q), True, references(q))
        _rerank(b, tokens(q), True, references(q), native=native)
        assert a == b


def test_native_rejects_out_of_range_inputs(cpp):
    idx = cpp.LexicalIndex([["ok"]])
    with pytest.raises(IndexError):
        idx.overlap([1], [], [], [])
    with pytest.raises(ValueError, match="alias"):
        idx.overlap([0], [], [], [[], []])
    with pytest.raises(IndexError, match="mention"):
        cpp.MentionIndex(["p"], ["node"], [(1.0, True, [3], [])])
    with pytest.raises(IndexError, match="link"):
        cpp.MentionIndex(["p"], ["node"], [(1.0, True, [0], [(1, 0)])])
    with pytest.raises(ValueError, match="weight"):
        cpp.MentionIndex(["p"], ["node"], [(float("nan"), True, [0], [])])


def test_real_hybrid_search_agrees_across_all_modes(cpp, tmp_path):
    chunks = [
        chunk(
            0, "Rotor FR-2 uses bearing ZT-4. Figure 2. Component diagram.", asset_id="diagram.png"
        ),
        chunk(1, "Bearing ZT-4 sits inside the housing.", section="FR-2"),
        chunk(2, "There are 12 rotors installed in Bay Delta."),
        chunk(3, "The pressure is 1.20 bar. Fig.2."),
    ]
    with (
        closing(Index(chunks, tmp_path / "a", backend="python")) as python,
        closing(Index(chunks, tmp_path / "b", backend="cpp")) as native,
    ):
        assert native.backend == "cpp" and python.backend == "python"
        for i in range(9):
            for query in (
                "FR‑2 bearing",
                "Which figure 2 diagram?",
                "How many rotors are installed?",
                "Which bearing fits FR-2 and what is the pressure?",
                "the",
            ):
                config = QueryConfig(question=query, mode=f"E{i}")
                assert native.search(config)[0] == python.search(config)[0]


def test_graph_builder_keeps_full_provenance_and_clause_limits(cpp, tmp_path):
    import json

    # The same named token later appears in lowercase. An earlier uppercase
    # occurrence must not introduce an edge in a different, lowercase clause.
    codes = [f"Q-{i}" for i in range(30)]
    texts = [
        "ROTOR. rotor housing. rotor AX-7. AX-7 rotor. rotor rotor AX-7.",
        "AX-7 rotor. housing unit UNIT; BÉ-1 filter. pressure. " + " ".join(codes),
        " ".join(codes),
        "the",
    ]
    chunks = [chunk(i, t) for i, t in enumerate(texts)]
    before = Mentions(chunks, tmp_path / "original")
    after = Mentions(chunks, tmp_path / "compiled", cpp)
    saved = (tmp_path / "compiled/graph.json").read_bytes()
    assert saved == (tmp_path / "original/graph.json").read_bytes()
    data = json.loads(saved)
    edges = {frozenset((e["source"], e["target"])): e["sources"] for e in data["edges"]}
    assert frozenset(("rotor", "housing")) not in edges
    assert edges[frozenset(("rotor", "ax-7"))] == ["c-0", "c-1"]
    assert frozenset(("q-0", "q-24")) not in edges
    assert frozenset(("q-0", "q-23")) in edges
    assert after.search(["q-29"], 10) == before.search(["q-29"], 10)
    assert after.search(["q-29"], 10)
    assert after.search(["housing", "rotor"], 10) == before.search(["housing", "rotor"], 10)


def test_graph_builder_bounds_and_atomicity(cpp, tmp_path, monkeypatch):
    with pytest.raises(IndexError, match="clause"):
        cpp.build_graph(("p0",), [(1, [("gear", False)])], 1)
    original = [chunk(0, "AX-7 rotor. AX-7 rotor.")]
    monkeypatch.setattr("aero.retrieval._MAX_GRAPH_REFS", 3)
    Mentions(original, tmp_path, cpp)
    previous = (tmp_path / "graph.json").read_bytes()
    with pytest.raises(ValueError, match="graph references"):
        Mentions(original + [chunk(1, "bearing")], tmp_path, cpp)
    assert previous == (tmp_path / "graph.json").read_bytes()


def test_export_reuses_node_labels_within_a_snapshot(cpp):
    entities = [("pump-AX-70", True), ("sensor-Q-3", True), ("pressure", False)]
    _, nodes, edges = cpp.build_graph(("passage",), [(0, entities)], 6)
    labels = {node["id"]: node["id"] for node in nodes}
    assert len(edges) == 3
    for edge in edges:
        assert edge["source"] is labels[edge["source"]]
        assert edge["target"] is labels[edge["target"]]
        assert edge["relation"] is edges[0]["relation"]
