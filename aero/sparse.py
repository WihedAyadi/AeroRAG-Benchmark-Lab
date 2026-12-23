"""Compile zero-delta BM25Plus into an inverted index for a read-only snapshot."""

import numpy as np
from rank_bm25 import BM25Plus
from scipy.sparse import csr_matrix


class BM25Index:
    def __init__(self, documents):
        # Keep the library's length statistics, IDF, k1 and b. With delta zero,
        # terms absent from a document contribute exactly zero to its score.
        # Reranking also needs the original order and adjacent terms. Share
        # strings within this snapshot so repeated words need only references.
        self.sequences = []

        def remember():
            vocabulary = {}
            for words in documents:
                sequence = tuple(vocabulary.setdefault(word, word) for word in words)
                self.sequences.append(sequence)
                yield sequence or ("",)

        bm = BM25Plus(remember(), delta=0)
        self.size = bm.corpus_size
        self.columns = {term: i for i, term in enumerate(bm.idf)}
        lengths = np.fromiter(map(len, bm.doc_freqs), dtype=np.int64)
        offsets = np.concatenate(([0], lengths.cumsum()))
        columns = np.fromiter(
            (self.columns[t] for doc in bm.doc_freqs for t in doc), dtype=np.int32
        )
        counts = np.fromiter(
            (count for doc in bm.doc_freqs for count in doc.values()), dtype=np.int32
        )
        postings = csr_matrix(
            (counts, columns, offsets), shape=(self.size, len(self.columns))
        ).tocsc()
        self.offsets = postings.indptr
        self.documents = postings.indices
        freq = postings.data
        idf = np.fromiter(bm.idf.values(), dtype=float)
        norm = bm.k1 * (1 - bm.b + bm.b * np.array(bm.doc_len) / bm.avgdl)
        # Keep the reference operation order for floating-point ties.
        self.weights = np.repeat(idf, np.diff(self.offsets)) * (
            (freq * (bm.k1 + 1)) / (norm[self.documents] + freq)
        )

    def get_scores(self, terms):
        # Scratch space belongs to this query. Repeated terms still contribute
        # in their original order, exactly as in BM25Plus.get_scores.
        scores = np.zeros(self.size)
        for term in terms:
            column = self.columns.get(term)
            if column is None:
                continue
            lo, hi = self.offsets[column : column + 2]
            scores[self.documents[lo:hi]] += self.weights[lo:hi]
        return scores

    def search(self, terms, limit):
        if limit <= 0:
            return []
        scores = self.get_scores(terms)
        matches = np.flatnonzero(scores)
        if len(matches) > limit:
            # Partition on score only. Keep the earliest document offsets when
            # equal scores straddle the cutoff, just as a full stable sort does.
            values = scores[matches]
            cutoff = np.partition(values, -limit)[-limit]
            higher = matches[values > cutoff]
            tied = matches[values == cutoff][: limit - len(higher)]
            matches = np.concatenate((higher, tied))
        order = np.argsort(-scores[matches], kind="stable")
        return [(int(i), scores[i], []) for i in matches[order]]
