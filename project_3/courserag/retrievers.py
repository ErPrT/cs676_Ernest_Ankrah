"""
retrievers.py — four ways to rank chunks for a query, behind one interface.

    r = make_retriever("bm25", chunks)
    r.search("why is accuracy misleading", k=5)  ->  [(chunk_index, score), ...]

Implemented here rather than imported where the algorithm is the point: BM25 is
written out (about twenty lines) so the report can say exactly what it does.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from .corpus import Chunk

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_STOP = set(ENGLISH_STOP_WORDS)


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokens with a light plural strip, stopwords removed."""
    out = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in _STOP:
            continue
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]                      # "metrics" -> "metric"; crude but consistent for query and index
        out.append(tok)
    return out


class Retriever:
    """Interface: subclasses implement `scores(query) -> np.ndarray` over all chunks."""

    name = "base"

    def scores(self, query: str) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def search(self, query: str, k: int = 5) -> List[Tuple[int, float]]:
        s = self.scores(query)
        if not len(s):
            return []
        k = min(k, len(s))
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top], kind="stable")]
        return [(int(i), float(s[i])) for i in top]

    def ranking(self, query: str) -> np.ndarray:
        """Full ranking (best first); stable so ties are broken by chunk order, not randomly."""
        return np.argsort(-self.scores(query), kind="stable")


class TfidfRetriever(Retriever):
    name = "tfidf"

    def __init__(self, chunks: Sequence[Chunk], ngram: Tuple[int, int] = (1, 1)) -> None:
        self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                   sublinear_tf=True, ngram_range=ngram)
        self.matrix = self.vec.fit_transform([c.text for c in chunks])

    def scores(self, query: str) -> np.ndarray:
        q = self.vec.transform([query])
        return np.asarray((self.matrix @ q.T).todense()).ravel()


class BM25Retriever(Retriever):
    """Okapi BM25 with the usual k1/b and the non-negative idf variant."""

    name = "bm25"

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg_len = float(self.lengths.mean()) if len(self.lengths) else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf: Dict[str, float] = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        # inverted index: term -> [(doc, tf)], so a query only touches documents that contain a query term
        self.postings: Dict[str, List[Tuple[int, int]]] = {}
        for i, d in enumerate(self.docs):
            for t, tf in d.items():
                self.postings.setdefault(t, []).append((i, tf))

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.docs))
        for t in set(tokenize(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in self.postings[t]:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                s[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return s


class LsaRetriever(Retriever):
    """TF-IDF followed by truncated SVD (latent semantic analysis): retrieval in a dense low-rank space."""

    name = "lsa"

    def __init__(self, chunks: Sequence[Chunk], dims: int = 100, seed: int = 676) -> None:
        self.tfidf = TfidfRetriever(chunks)
        dims = max(2, min(dims, self.tfidf.matrix.shape[0] - 1, self.tfidf.matrix.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=dims, random_state=seed)
        z = self.svd.fit_transform(self.tfidf.matrix)
        self.z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)

    def scores(self, query: str) -> np.ndarray:
        q = self.svd.transform(self.tfidf.vec.transform([query]))
        n = np.linalg.norm(q)
        return self.z @ (q.ravel() / n) if n > 0 else np.zeros(len(self.z))


class HybridRetriever(Retriever):
    """Reciprocal-rank fusion of two retrievers: score(d) = sum 1/(60 + rank_r(d))."""

    name = "hybrid"

    def __init__(self, parts: Sequence[Retriever], rrf_k: int = 60) -> None:
        self.parts, self.rrf_k = list(parts), rrf_k

    def scores(self, query: str) -> np.ndarray:
        total = np.zeros(len(self.parts[0].scores(query)))
        for p in self.parts:
            order = p.ranking(query)
            ranks = np.empty(len(order))
            ranks[order] = np.arange(1, len(order) + 1)
            total += 1.0 / (self.rrf_k + ranks)
        return total


class RandomRetriever(Retriever):
    """Sanity floor: any real method must beat this."""

    name = "random"

    def __init__(self, chunks: Sequence[Chunk], seed: int = 676) -> None:
        self.n, self.rng = len(chunks), np.random.default_rng(seed)

    def scores(self, query: str) -> np.ndarray:
        return self.rng.random(self.n)


def make_retriever(name: str, chunks: Sequence[Chunk]) -> Retriever:
    """Factory used by the CLI and the experiments."""
    if name == "tfidf":
        return TfidfRetriever(chunks)
    if name == "bm25":
        return BM25Retriever(chunks)
    if name == "lsa":
        return LsaRetriever(chunks)
    if name == "hybrid":
        return HybridRetriever([BM25Retriever(chunks), LsaRetriever(chunks)])
    if name == "random":
        return RandomRetriever(chunks)
    raise ValueError(f"unknown retriever {name!r}; choose from tfidf, bm25, lsa, hybrid, random")


RETRIEVERS = ["random", "tfidf", "bm25", "lsa", "hybrid"]
