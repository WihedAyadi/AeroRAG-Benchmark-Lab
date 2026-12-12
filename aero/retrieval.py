"""Read-only retrieval snapshot. Qdrant point IDs are offsets into this snapshot."""

import json
import re
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, pairwise
from math import log
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Plus

from .embedding import ENGINE, encode, passage_vectors
from .models import Chunk, Evidence, QueryConfig

__all__ = ["ENGINE", "ENGINES", "Index", "fuse", "tokens"]

ENGINES = {
    "E0": (),
    "E1": ("dense",),
    "E2": ("bm25",),
    "E3": ("graph",),
    "E4": ("dense", "bm25"),
    **{mode: ("dense", "bm25", "graph") for mode in ("E5", "E6", "E7", "E8")},
}


def _wordset(words):
    return frozenset(words.split())


STOP = _wordset(
    "a an the in on for to it by of is are be was were has had have and or at as from "
    "that these those this their its can could would shall should i you your we about "
    "does did do how why which what when where who with tell me show give please"
)
VISUAL = _wordset("diagram image photo figure fig label chart picture scan scanned visual drawing")
_WORD = re.compile(r"[^\W_]+(?:[-_./][^\W_]+)*")
_DASHES = str.maketrans({d: "-" for d in "‐‑‒–—−"})


def _words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFKC", text).translate(_DASHES))


def tokens(text: str) -> list[str]:
    """Keep identifiers such as P/N, AX-07/2, VA_12 and 1.75 as individual terms."""
    return [w.casefold() for w in _words(text) if w.casefold() not in STOP]


def _code(term: str) -> bool:
    return any(c.isdigit() for c in term) and any(c.isalpha() for c in term)


class Dense:
    def __init__(self, texts, directory):
        vectors = passage_vectors(texts, directory)
        self.client = QdrantClient(":memory:")
        # DOT on unit vectors equals cosine. Qdrant Local's cosine implementation
        # normalizes rows in place, which we avoid for concurrent readers.
        self.client.create_collection(
            "chunks",
            vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.DOT),
        )
        self.client.upload_collection("chunks", vectors=vectors, ids=range(len(texts)), wait=True)

    def search(self, question, limit):
        vector = encode([question])[0]
        if not vector.any():
            return []
        response = self.client.query_points("chunks", query=vector, limit=limit, with_payload=False)
        return [(int(hit.id), hit.score, []) for hit in response.points]


_MAX_GRAPH_REFS = 1_000_000


class Mentions:
    """An edge records co-occurrence only. Never infer causal or part-of links."""

    def __init__(self, chunks, directory):
        self.graph = g = nx.Graph()
        self.positions = {c.id: i for i, c in enumerate(chunks)}
        g.graph["sources"] = {c.id: [c.document_id, c.version, c.page] for c in chunks}
        references = 0
        for chunk in chunks:
            for clause in re.split(r"[;!?\n]|\.\s", chunk.section + "\n" + chunk.text):
                entities = {}
                for word in _words(clause):
                    key = word.casefold()
                    named = _code(key) or (word.isupper() and len(word) >= 2)
                    if key in STOP or not (named or len(key) >= 4 and key.isalpha()):
                        continue
                    if key not in g:
                        g.add_node(key, named=False, mentions=[])
                    node = g.nodes[key]
                    node["named"] |= named
                    if not node["mentions"] or node["mentions"][-1] != chunk.id:
                        node["mentions"].append(chunk.id)
                        references += 1
                    entities[key] = entities.get(key, False) or named
                # Bound fan-out on OCR pages or paragraphs with missing punctuation.
                for a, b in combinations(list(entities)[:24], 2):
                    if not (entities[a] or entities[b]):
                        continue
                    if not g.has_edge(a, b):
                        g.add_edge(a, b, relation="co_occurs", sources=[])
                    refs = g[a][b]["sources"]
                    if not refs or refs[-1] != chunk.id:
                        refs.append(chunk.id)
                        references += 1
                # Many unique all-uppercase tokens otherwise expand a small upload
                # into millions of Python objects and then a large JSON string.
                if references > _MAX_GRAPH_REFS:
                    raise ValueError("Corpus exceeds one million graph references")
        for _, node in g.nodes(data=True):
            node["idf"] = log((1 + len(chunks)) / len(node["mentions"]))
        directory.mkdir(parents=True, exist_ok=True)
        temp = directory / "graph.json.tmp"
        temp.write_text(json.dumps(nx.node_link_data(g, edges="edges")), encoding="utf-8")
        temp.replace(directory / "graph.json")

    def search(self, terms, limit):
        scores = defaultdict(float)
        paths = defaultdict(list)
        for term in dict.fromkeys(terms):
            if term not in self.graph:
                continue
            node = self.graph.nodes[term]
            weight = node["idf"] * (2 if node["named"] else 1)
            direct = set(node["mentions"])
            for cid in node["mentions"]:
                scores[cid] += weight
                paths[cid].append(f"{term} → mentioned in {cid}")
            # Follow one named neighbor per path. Discount and count a seed
            # only once per destination, even when multiple bridges lead there.
            neighbors = [v for v in self.graph[term] if self.graph.nodes[v]["named"]]
            for linked in sorted(neighbors, key=lambda v: -self.graph.nodes[v]["idf"])[:12]:
                via = self.graph[term][linked]["sources"][0]
                for dest in self.graph.nodes[linked]["mentions"][:32]:
                    if dest not in direct:
                        direct.add(dest)
                        scores[dest] += weight * 0.25
                        paths[dest].append(f"{term} ↔ {linked} (co-occurs in {via}) → {dest}")
        best = sorted(scores, key=lambda cid: (-scores[cid], self.positions[cid]))
        return [(self.positions[cid], scores[cid], paths[cid][:6]) for cid in best[:limit]]


def fuse(chunks: list[Chunk], rankings: dict, k: int = 60) -> list[Evidence]:
    """Each engine contributes at most once to a chunk, regardless of raw scale."""
    by_id = {}
    for engine, hits in rankings.items():
        for rank, (index, score, paths) in enumerate(hits, start=1):
            chunk = chunks[index]
            if chunk.id not in by_id:
                by_id[chunk.id] = Evidence(chunk=chunk)
            evidence = by_id[chunk.id]
            if engine in evidence.ranks:
                continue
            evidence.ranks[engine] = rank
            evidence.scores[engine] = float(score)
            evidence.fused += 1 / (k + rank)
            evidence.paths.extend(paths)
    return sorted(by_id.values(), key=lambda e: -e.fused)


_REFERENCE = re.compile(r"\b(table|fig(?:ure)?)\.?\s*(\d+[a-z]?)\b", re.IGNORECASE)


def references(text):
    """Keep a numbered reference together, including PDF variants such as Fig.12."""
    return {
        ("table" if kind.lower() == "table" else "figure", number.lower())
        for kind, number in _REFERENCE.findall(text)
    }


def _rerank(hits, terms, visual, refs=()):
    """Deterministic lexical reranker, not a learned cross-encoder."""
    weights = {t: (3 if _code(t) else 1) for t in terms}
    pairs = set(pairwise(terms))
    for hit in hits:
        words = tokens(hit.chunk.section + " " + hit.chunk.text)
        present = set(words)
        matched = refs.intersection(references(hit.chunk.text)) if refs else set()
        for kind, number in matched:
            present.update((kind, number))
            if kind == "figure":
                present.add("fig")
        coverage = sum(weights[t] for t in present & weights.keys()) / max(1, sum(weights.values()))
        adjacency = len(pairs.intersection(pairwise(words))) / max(1, len(pairs))
        bonus = 0.5 if visual and hit.chunk.asset_id and coverage else 0
        if matched:
            bonus += 0.5
        hit.rerank = coverage + 0.2 * adjacency + 4 * hit.fused + bonus
    hits.sort(key=lambda e: -e.rerank)


def _timed(fn, *args):
    start = perf_counter()
    result = fn(*args)
    return result, (perf_counter() - start) * 1000


class Index:
    def __init__(self, chunks: list[Chunk], directory: Path):
        self.chunks = list(chunks)
        self.timings = {}
        self.graph, self.timings["graph_update_ms"] = _timed(Mentions, chunks, directory)
        self.pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="retrieval")
        if not chunks:
            return
        texts = [f"{c.section} {c.text}" for c in chunks]
        self.dense, self.timings["embeddings_ms"] = _timed(Dense, texts, directory)
        self.sparse, self.timings["bm25_update_ms"] = _timed(self._build_sparse, texts)

    @staticmethod
    def _build_sparse(texts):
        # Positive IDF even for corpora of one or two chunks. No unmatched-term offset.
        return BM25Plus([tokens(t) or [""] for t in texts], delta=0)

    def _bm25(self, terms, limit):
        scores = self.sparse.get_scores(terms)
        return [
            (int(i), scores[i], [])
            for i in np.argsort(-scores, kind="stable")[:limit]
            if scores[i] > 0
        ]

    def search(self, config: QueryConfig) -> tuple[list[Evidence], dict[str, float]]:
        terms = tokens(config.question)
        engines = ENGINES[config.mode]
        if not engines or not self.chunks or not terms:
            return [], {}
        k = config.candidate_k
        jobs = {
            "dense": (self.dense.search, config.question, k),
            "bm25": (self._bm25, terms, k),
            "graph": (self.graph.search, terms, k),
        }
        tasks = {name: self.pool.submit(_timed, *jobs[name]) for name in engines}
        rankings, timings = {}, {}
        for name, task in tasks.items():
            rankings[name], timings[name + "_ms"] = task.result()
        hits, timings["fusion_ms"] = _timed(fuse, self.chunks, rankings)
        if config.mode in ("E6", "E7", "E8"):
            visual = config.mode == "E8" and not VISUAL.isdisjoint(terms)
            refs = references(config.question) if config.mode in ("E7", "E8") else set()
            _, timings["rerank_ms"] = _timed(_rerank, hits, terms, visual, refs)
        return hits[: config.top_k], timings

    def close(self):
        self.pool.shutdown()
        if self.chunks:
            self.dense.client.close()
