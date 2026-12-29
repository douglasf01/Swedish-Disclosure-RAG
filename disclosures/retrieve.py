"""Hybrid retrieval over one index, with a hard point-in-time filter, and a list of the
newest documents for questions about the latest ones.

`as_of` is applied before ranking: a passage published after that moment cannot be returned,
whatever the query says. Evaluation and the live service use the same code path, and the
press and reports corpora use the same class with different indexes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from .index import Chunk, Embedder, Index, Reranker, tokenize

RRF_K = 60
RERANK_POOL = 30  # candidates of the first ranking that the reranker reads


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Filters:
    as_of: str | None = None  # ISO 8601 UTC, only releases published at or before this
    since: str | None = None
    company: str | None = None  # case-insensitive substring of the company name
    category: str | None = None  # case-insensitive substring of the exchange category
    event: str | None = None


def _iso(value: str, end_of_day: bool = False) -> str:
    """Accept 'YYYY-MM-DD' as well as full timestamps. ISO strings then compare correctly."""
    if len(value) == 10:
        return value + ("T23:59:59Z" if end_of_day else "T00:00:00Z")
    return value


class Keywords:
    """BM25 scores of every passage for a query, from a list per word of the passages it is in.

    rank_bm25 works out the statistics, and its formula is the one used here. Its own
    scoring looks every query word up in every passage, in Python, which took most of the
    time of a search and all of one core under load. Here only the passages that hold the
    word are touched. The scores are the same.
    """

    def __init__(self, passages: list[list[str]]) -> None:
        bm25 = BM25Okapi(passages)
        self.idf: dict[str, float] = bm25.idf
        self.boost = bm25.k1 + 1
        lengths = np.asarray(bm25.doc_len, dtype=np.float64)
        self.length = bm25.k1 * (1 - bm25.b + bm25.b * lengths / bm25.avgdl)
        number: dict[str, int] = {}
        words, where, counts = [], [], []
        for i, frequencies in enumerate(bm25.doc_freqs):
            for word, count in frequencies.items():
                words.append(number.setdefault(word, len(number)))
                where.append(i)
                counts.append(count)
        order = np.argsort(np.asarray(words, dtype=np.int64), kind="stable")
        self.number = number
        self.where = np.asarray(where, dtype=np.int32)[order]
        self.counts = np.asarray(counts, dtype=np.float64)[order]
        # Word n has its passages at start[n]:start[n + 1].
        self.start = np.searchsorted(
            np.asarray(words, dtype=np.int64)[order], np.arange(len(number) + 1)
        )

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.length))
        for word in query:
            n = self.number.get(word)
            if n is None:
                continue
            a, b = self.start[n], self.start[n + 1]
            where, counts = self.where[a:b], self.counts[a:b]
            out[where] += self.idf[word] * counts * self.boost / (counts + self.length[where])
        return out


class Retriever:
    def __init__(
        self,
        index: Index,
        embedder: Embedder,
        mode: str = "hybrid",
        reranker: Reranker | None = None,
    ) -> None:
        self.index = index
        self.embedder = embedder
        self.mode = mode  # used when a search names none
        self.reranker = reranker
        self.keywords = Keywords([tokenize(c.embed_text) for c in index.chunks] or [["empty"]])
        self.published = np.array([c.published for c in index.chunks])
        self.company = np.array([c.company.lower() for c in index.chunks])
        self.category = np.array([c.category.lower() for c in index.chunks])
        self.event = np.array([c.event or "" for c in index.chunks])
        # The opening passage of every document, newest document first. A report PDF is a
        # document of its own, so a release with two PDFs has two entries in the reports index.
        first: dict[tuple[int, str], int] = {}
        for i, c in enumerate(index.chunks):
            first.setdefault((c.release_id, c.url), i)
        by_date = sorted(first.values(), key=lambda i: index.chunks[i].published, reverse=True)
        self.openings = np.array(by_date, dtype=np.int64)

    def mask(self, f: Filters) -> np.ndarray:
        keep = np.ones(len(self.index.chunks), dtype=bool)
        if f.as_of:
            keep &= self.published <= _iso(f.as_of, end_of_day=True)
        if f.since:
            keep &= self.published >= _iso(f.since)
        if f.company:
            keep &= np.char.find(self.company, f.company.lower()) >= 0
        if f.category:
            keep &= np.char.find(self.category, f.category.lower()) >= 0
        if f.event:
            keep &= self.event == f.event
        return keep

    def search(
        self,
        query: str,
        k: int = 8,
        filters: Filters | None = None,
        mode: str | None = None,
        per_release: int = 2,
    ) -> list[Hit]:
        """Top `k` passages, at most `per_release` from the same release.

        `mode` is "bm25", "dense" or "hybrid". With "+rerank" appended, the best
        RERANK_POOL passages of that ranking are reordered by the cross-encoder, which reads
        the query and each passage together.
        """
        mode, _, rerank = (mode or self.mode).partition("+")
        if rerank and (rerank != "rerank" or self.reranker is None):
            raise ValueError(f"mode {mode}+{rerank} needs a reranker")
        keep = self.mask(filters or Filters())
        if not keep.any():
            return []
        rankings = []
        if mode in ("bm25", "hybrid"):
            scores = self.keywords.scores(tokenize(query)).astype(np.float32)
            rankings.append(np.where(keep & (scores > 0), scores, -np.inf))
        if mode in ("dense", "hybrid"):
            scores = self.index.vectors @ self.embedder.embed([query], query=True)[0]
            rankings.append(np.where(keep, scores, -np.inf))
        if not rankings:
            raise ValueError(f"unknown mode {mode!r}")

        if len(rankings) == 1:
            fused = rankings[0]
        else:
            # Reciprocal rank fusion: combines the two rankings without tuning score scales.
            fused = np.zeros(len(keep), dtype=np.float32)
            for scores in rankings:
                order = np.argsort(-scores)
                valid = np.isfinite(scores[order])
                ranks = np.arange(1, len(order) + 1)
                fused[order[valid]] += 1.0 / (RRF_K + ranks[valid])
            fused = np.where(fused > 0, fused, -np.inf)

        order = np.argsort(-fused)
        if rerank:
            pool = [i for i in order[:RERANK_POOL] if np.isfinite(fused[i])]
            texts = [self.index.chunks[i].embed_text for i in pool]
            fused = np.full(len(keep), -np.inf, dtype=np.float32)
            fused[pool] = self.reranker.score(query, texts)
            order = np.argsort(-fused)

        hits: list[Hit] = []
        taken: dict[int, int] = {}
        for i in order:
            if not np.isfinite(fused[i]) or len(hits) == k:
                break
            chunk = self.index.chunks[i]
            if taken.get(chunk.release_id, 0) < per_release:
                taken[chunk.release_id] = taken.get(chunk.release_id, 0) + 1
                hits.append(Hit(chunk, float(fused[i])))
        return hits

    def latest(self, k: int = 10, filters: Filters | None = None) -> list[Chunk]:
        """The opening passage of each of the `k` newest documents that pass `filters`,
        newest first. `search` ranks by relevance, so it cannot answer "what is the latest"."""
        keep = self.mask(filters or Filters())
        return [self.index.chunks[i] for i in self.openings[keep[self.openings]][:k]]

    def newest(self) -> str | None:
        """Publication time of the newest passage in the index."""
        return max((c.published for c in self.index.chunks), default=None)

    def companies(self, prefix: str = "", as_of: str | None = None, limit: int = 30) -> list[str]:
        keep = self.mask(Filters(as_of=as_of, company=prefix or None))
        names = sorted({c.company for c, ok in zip(self.index.chunks, keep) if ok})
        return names[:limit]
