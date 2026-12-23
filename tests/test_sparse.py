from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from rank_bm25 import BM25Plus

from aero.retrieval import Index, tokens


def reference(scorer, query, limit):
    scores = scorer.get_scores(query)
    return [
        (int(i), scores[i], []) for i in np.argsort(-scores, kind="stable")[:limit] if scores[i] > 0
    ]


@pytest.mark.parametrize(
    "texts",
    [
        ["the"],
        ["the", "the", "", "VA-1", "P/N VA‑1", "VA-1 VA-1", "VA-1 VA-1"],
        ["repeat token"] * 500 + ["repeat"] * 50 + ["token test"] * 100,
    ],
)
def test_identical_scores_and_cutoff_ties(texts):
    baseline = BM25Plus([tokens(t) or [""] for t in texts], delta=0)
    index = Index._build_sparse(texts)
    for query in [[], ["missing"], ["repeat"], tokens("P/N VA-1 VA‑1"), ["token", "test", "token"]]:
        assert np.array_equal(index.get_scores(query), baseline.get_scores(query))
        for limit in [0, 1, 5, 100, 1000]:
            assert index.search(query, limit) == reference(baseline, query, limit)


def test_randomized_queries_match_full_scan_under_concurrent_reads():
    rng = np.random.default_rng(42)
    vocab = ["shaft", "rotor", "bearing", "failure", "valve", "FT-07/8", "VA_09", "1.25", "σ"]
    texts = [" ".join(rng.choice(vocab, size=n)) for n in rng.integers(0, 50, 160)]
    index = Index._build_sparse(texts)
    baseline = BM25Plus([tokens(t) or [""] for t in texts], delta=0)
    cases = [
        (tokens(" ".join(rng.choice(vocab + ["unseen"], size=n))), int(rng.integers(1, 50)))
        for n in rng.integers(1, 20, 120)
    ]

    def compare(case):
        query, limit = case
        assert np.array_equal(index.get_scores(query), baseline.get_scores(query))
        assert index.search(query, limit) == reference(baseline, query, limit)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(compare, cases))


def test_cached_tokens_preserve_sections_references_and_visual_bonuses():
    from aero.models import Chunk
    from aero.retrieval import _rerank, fuse, references

    chunks = [
        Chunk(
            id=str(i),
            document_id="doc",
            filename="test",
            version=1,
            section=section,
            text=text,
            asset_id=asset,
        )
        for i, (section, text, asset) in enumerate(
            [
                ("P/N AX-3", "Figure 12. Green bearing housing", "housing.png"),
                ("ROTORS", "Fig.2. Rotor and BZ‑21 bearing", "detail.png"),
                ("", "the and", None),
                ("Table 2", "The housing on AX-3", None),
            ]
        )
    ]
    texts = [c.section + " " + c.text for c in chunks]
    postings = Index._build_sparse(texts)
    sequences = {c.id: words for c, words in zip(chunks, postings.sequences, strict=True)}
    assert sequences["2"] == ()
    assert sequences["0"][-2] is sequences["1"][-1]
    ranking = {"dense": [(i, 1, []) for i in range(len(chunks))]}
    for question in ("Which bearing in figure 2?", "AX‑3 housing", "Table 2", "rotor and BZ-21"):
        terms = tokens(question)
        refs = references(question)
        before, after = fuse(chunks, ranking), fuse(chunks, ranking)
        _rerank(before, terms, True, refs)
        _rerank(after, terms, True, refs, sequences)
        assert before == after
