"""Optional compiled retrieval. Python owns text normalization and output policy."""

import os


def load_backend(preference=None):
    """Choose once per snapshot. Only an absent optional package is a fallback."""
    mode = preference if preference is not None else os.getenv("AERO_RETRIEVAL_BACKEND", "auto")
    if mode == "python":
        return None
    if mode not in {"auto", "cpp"}:
        raise ValueError("AERO_RETRIEVAL_BACKEND must be auto, python or cpp")
    try:
        import aerorag_native
    except ModuleNotFoundError as exc:
        if exc.name != "aerorag_native":
            raise
        if mode == "auto":
            return None
        raise RuntimeError("C++ retrieval requires uv sync --locked --extra native") from exc
    if getattr(aerorag_native, "API_VERSION", None) != 1:
        raise RuntimeError("Incompatible aerorag-native package. Rebuild the native extension.")
    return aerorag_native


class NativeLexical:
    def __init__(self, module, documents, positions):
        self.index = module.LexicalIndex(documents)
        self.positions = positions

    def search(self, terms, limit):
        return self.index.search(terms, limit)

    def get_scores(self, terms):
        return self.index.get_scores(terms)

    def overlap(self, hits, weights, pairs, aliases):
        rows = [self.positions[hit.chunk.id] for hit in hits]
        return self.index.overlap(rows, list(weights.items()), list(pairs), aliases)


def compile_mentions(module, graph, positions):
    """Copy the query-relevant graph fields, preserving adjacency insertion order."""
    ids = {term: i for i, term in enumerate(graph)}
    records = []
    for term, node in graph.nodes(data=True):
        links = [
            (ids[neighbor], positions[edge["sources"][0]])
            for neighbor, edge in graph[term].items()
            if graph.nodes[neighbor]["named"]
        ]
        mentions = [positions[cid] for cid in node["mentions"]]
        records.append((node["idf"], node["named"], mentions, links))
    return module.MentionIndex(list(positions), list(ids), records)
