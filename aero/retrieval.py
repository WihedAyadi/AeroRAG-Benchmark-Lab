"""Read-only retrieval snapshot. Qdrant point IDs are offsets into this snapshot."""

import json
import re
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import combinations, pairwise
from math import log
from pathlib import Path
from time import perf_counter

import networkx as nx
from qdrant_client import QdrantClient, models

from .embedding import ENGINE, encode, passage_vectors
from .models import Chunk, Evidence, QueryConfig
from .native import NativeLexical, load_backend
from .sparse import BM25Index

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


def _clauses(chunks):
    """Share Unicode normalization, entity selection and clause order across backends."""

    # Repeated words occur throughout technical manuals. Keep this cache local
    # to the build so deleting a library also discards its vocabulary.
    @lru_cache(maxsize=8192)
    def classify(word):
        key = word.casefold()
        named = _code(key) or (word.isupper() and len(word) >= 2)
        if key not in STOP and (named or len(key) >= 4 and key.isalpha()):
            return key, named

    for row, chunk in enumerate(chunks):
        for clause in re.split(r"[;!?\n]|\.\s", chunk.section + "\n" + chunk.text):
            entities = {}
            for word in _words(clause):
                if entity := classify(word):
                    key, named = entity
                    entities[key] = entities.get(key, False) or named
            if entities:
                yield row, entities


def _reference_graph(chunks, sources):
    g = nx.Graph()
    g.graph["sources"] = sources
    references = 0
    for row, entities in _clauses(chunks):
        cid = chunks[row].id
        for key, named in entities.items():
            if key not in g:
                g.add_node(key, named=False, mentions=[])
            node = g.nodes[key]
            node["named"] |= named
            if not node["mentions"] or node["mentions"][-1] != cid:
                node["mentions"].append(cid)
                references += 1
        # Bound fan-out on OCR pages or paragraphs with missing punctuation.
        for a, b in combinations(list(entities)[:24], 2):
            if not (entities[a] or entities[b]):
                continue
            if not g.has_edge(a, b):
                g.add_edge(a, b, relation="co_occurs", sources=[])
            refs = g[a][b]["sources"]
            if not refs or refs[-1] != cid:
                refs.append(cid)
                references += 1
        if references > _MAX_GRAPH_REFS:
            raise ValueError("Corpus exceeds one million graph references")
    for _, node in g.nodes(data=True):
        node["idf"] = log((1 + len(chunks)) / len(node["mentions"]))
    return g


class Mentions:
    """An edge records co-occurrence only. Never infer causal or part-of links."""

    def __init__(self, chunks, directory, native=None):
        self.positions = {c.id: i for i, c in enumerate(chunks)}
        sources = {c.id: [c.document_id, c.version, c.page] for c in chunks}
        self.compiled = native is not None
        if self.compiled:
            clauses = ((row, list(terms.items())) for row, terms in _clauses(chunks))
            self.graph, nodes, edges = native.build_graph(tuple(sources), clauses, _MAX_GRAPH_REFS)
            data = {
                "directed": False,
                "multigraph": False,
                "graph": {"sources": sources},
                "nodes": nodes,
                "edges": edges,
            }
        else:
            self.graph = _reference_graph(chunks, sources)
            data = nx.node_link_data(self.graph, edges="edges")
        directory.mkdir(parents=True, exist_ok=True)
        temp = directory / "graph.json.tmp"
        temp.write_text(json.dumps(data), encoding="utf-8")
        temp.replace(directory / "graph.json")

    def search(self, terms, limit):
        if self.compiled:
            return self.graph.search(terms, limit)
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


def count_span(question, text, size):
    """Find one short sentence with both the requested subject and a number."""
    count = re.search(r"\bhow many\b(.+?)(?:[,?]|$)", question, re.IGNORECASE)
    if not count or references(question):
        return None
    fields = set(tokens(count[1]))
    # Keep coordinated subjects together, e.g. "how many towns and roads were ...".
    subject = re.split(
        r"\b(?:were|are|did|does|have|has|in|for)\b", count[1], maxsplit=1, flags=re.IGNORECASE
    )[0]
    required = (
        set(tokens(subject))
        if re.search(r"\band\b", subject, re.IGNORECASE)
        else set(tokens(subject)[:1])
    )
    # A nearby number from a different stage can have the same overlap.
    stages = {
        word
        for word in fields
        if re.fullmatch(
            r"first|second|third|fourth|fifth|last|initial|final|\d+(?:st|nd|rd|th)", word
        )
    }
    required.update(stages)
    best_overlap, anchor = 1, None
    for match in re.finditer(r"\S.*?(?:[.!?](?=\s|$)|(?=\n)|$)", text):
        sentence = match.group().strip()
        if len(sentence) > size or not re.search(r"\b\d+\b", sentence):
            continue
        shared = fields.intersection(tokens(sentence))
        if required <= shared and len(shared) > best_overlap:
            best_overlap = len(shared)
            anchor = (match.start(), match.start() + len(sentence))
    return anchor


def _count_hit(question, hits):
    """Require the leading source or an explicit name in the count sentence."""
    if not hits or not re.match(r"how many\b", question, re.IGNORECASE) or references(question):
        return None
    first = hits[0].chunk
    named = {w.casefold() for w in _words(question) if w.isupper() and len(w) >= 4}
    for hit in hits:
        c = hit.chunk
        if c.modality != "text":
            continue
        same_source = (c.document_id, c.version) == (first.document_id, first.version)
        if not same_source and not named:
            continue
        span = count_span(question, c.text, 500)
        if span and (same_source or named <= set(tokens(c.text[slice(*span)]))):
            return hit
    return None


def _part_hit(part, hits):
    # A title or abstract can outrank the passage with an exact method name.
    named = {word.casefold() for word in _words(part) if word.isupper() and len(word) >= 4}
    count = _count_hit(part, hits)
    if count:
        return count
    terms = set(tokens(part))
    for hit in hits:
        matched = terms.intersection(tokens(hit.chunk.text))
        if len(matched) >= 2 and (not named or named & matched):
            return hit
    return None


def _aliases(hit, refs):
    """A matched Fig.2 also covers the separate query terms figure, fig and 2."""
    extra = set()
    for kind, number in refs.intersection(references(hit.chunk.text)):
        extra.update((kind, number))
        if kind == "figure":
            extra.add("fig")
    return list(extra)


def _overlap(hits, weights, pairs, aliases, sequences):
    for i, hit in enumerate(hits):
        words = (
            sequences[hit.chunk.id]
            if sequences is not None
            else tokens(hit.chunk.section + " " + hit.chunk.text)
        )
        present = set(words)
        if aliases:
            present.update(aliases[i])
        yield (
            sum(weights[t] for t in present & weights.keys()),
            len(pairs.intersection(pairwise(words))),
        )


def _rerank(hits, terms, visual, refs=(), sequences=None, native=None):
    """Score the same coverage, adjacency and visual bonuses on either backend."""
    weights = {t: (3 if _code(t) else 1) for t in terms}
    pairs = set(pairwise(terms))
    aliases = [_aliases(hit, refs) for hit in hits] if refs else []
    counts = (
        native.overlap(hits, weights, pairs, aliases)
        if native is not None
        else _overlap(hits, weights, pairs, aliases, sequences)
    )
    total_weight, total_pairs = max(1, sum(weights.values())), max(1, len(pairs))
    for i, (hit, (covered, adjacent)) in enumerate(zip(hits, counts, strict=True)):
        coverage = covered / total_weight
        adjacency = adjacent / total_pairs
        bonus = 0.5 if visual and hit.chunk.asset_id and coverage else 0
        if aliases and aliases[i]:
            bonus += 0.5
        hit.rerank = coverage + 0.2 * adjacency + 4 * hit.fused + bonus
    hits.sort(key=lambda e: -e.rerank)


def _timed(fn, *args):
    start = perf_counter()
    result = fn(*args)
    return result, (perf_counter() - start) * 1000


class Index:
    def __init__(self, chunks: list[Chunk], directory: Path, *, backend=None):
        native = load_backend(backend)
        self.backend = "cpp" if native is not None else "python"
        self.chunks = list(chunks)
        self.timings = {}
        self.graph, self.timings["graph_update_ms"] = _timed(Mentions, chunks, directory, native)
        self.pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="retrieval")
        if not chunks:
            return
        texts = [f"{c.section} {c.text}" for c in chunks]
        self.dense, self.timings["embeddings_ms"] = _timed(Dense, texts, directory)
        if native is None:
            self.sparse, self.timings["bm25_update_ms"] = _timed(self._build_sparse, texts)
            self.sequences = dict(zip((c.id for c in chunks), self.sparse.sequences, strict=True))
            self.native_lexical = None
        else:
            self.sparse, self.timings["bm25_update_ms"] = _timed(
                NativeLexical, native, (tokens(t) for t in texts), self.graph.positions
            )
            self.sequences = None
            self.native_lexical = self.sparse

    @staticmethod
    def _build_sparse(texts):
        # Positive IDF even for corpora of one or two chunks. No unmatched-term offset.
        return BM25Index(tokens(t) for t in texts)

    def search(self, config: QueryConfig) -> tuple[list[Evidence], dict[str, float]]:
        hits, timings = self._rank(config)
        limit = config.top_k
        if not hits or config.mode not in ("E7", "E8") or references(config.question):
            return hits[:limit], timings

        parts = re.split(
            r",?\s+and\s+(?=(?:which|what|where|who|how many)\b)",
            config.question,
            flags=re.IGNORECASE,
        )
        leading = []
        if len(parts) == 2 and limit >= 2 and all(len(set(tokens(p))) >= 2 for p in parts):
            # Two bounded, independent searches prevent the longer clause
            # from consuming every result slot. Keep full-query hits as fallbacks.
            start = perf_counter()
            for part in parts:
                ranked, _ = self._rank(config.model_copy(update={"question": part}))
                choice = _part_hit(part, ranked)
                if choice:
                    leading.append(choice.model_copy(update={"subquestion": part}))
            timings["subqueries_ms"] = (perf_counter() - start) * 1000
            if len({h.chunk.document_id for h in leading}) != 2:
                leading = []
        elif len(parts) == 1 and (count := _count_hit(config.question, hits)):
            leading = [count]
        selected = {hit.chunk.id for hit in leading}
        return (leading + [h for h in hits if h.chunk.id not in selected])[:limit], timings

    def _rank(self, config):
        terms = tokens(config.question)
        engines = ENGINES[config.mode]
        if not engines or not self.chunks or not terms:
            return [], {}
        k = config.candidate_k
        jobs = {
            "dense": (self.dense.search, config.question, k),
            "bm25": (self.sparse.search, terms, k),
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
            _, timings["rerank_ms"] = _timed(
                _rerank, hits, terms, visual, refs, self.sequences, self.native_lexical
            )
        return hits, timings

    def close(self):
        self.pool.shutdown()
        if self.chunks:
            self.dense.client.close()
