"""Vector store: where the passages are searched.

With VECTOR_STORE=files each index is two files that the service loads into memory, and
`disclosures.retrieve.Retriever` searches them there. With VECTOR_STORE=qdrant the same
passages live in a Qdrant vector database, one collection per corpus, and
`QdrantRetriever` here searches them with the same interface and the same steps:

    files                                  Qdrant
    mask of passages up to the date        the date as a filter inside the query
    BM25 over every passage                a sparse vector per passage, IDF applied by Qdrant
    dot product with every vector          the "dense" vector, searched through its index
    reciprocal rank fusion, k = 60         the same fusion, done by Qdrant
    at most two passages per release       the same rule, applied to what Qdrant returns

Qdrant can also group results by release itself. With a fused query that ranked clearly
worse on the retrieval questions (hit@1 0.43 against 0.78 on the reports), so it is not used.

The index files stay the record of what is indexed. `sync` makes a collection hold
exactly the passages of an index, sending only what is new or changed, so the daily job
adds a day's passages without the service loading anything again.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
import zlib
from collections import Counter
from dataclasses import asdict, fields
from functools import lru_cache

from ..config import Settings
from ..index import Chunk, Embedder, Index, Reranker, tokenize
from ..retrieve import RERANK_POOL, RRF_K, Filters, Hit, iso

DENSE = "dense"
SPARSE = "bm25"
DEPTH = 200  # passages of each ranking that enter the fusion
POOL = 50  # ranked passages fetched, of which at most `per_release` per release are kept
BATCH = 256  # passages sent in one request
PAGE = 10_000  # point ids read in one request
VALUES_TTL = 300  # seconds the list of company names and categories is kept
NAMESPACE = uuid.UUID("5f0a3c1e-8d2b-4c7a-9e61-2b7d4f1a6c03")

# BM25 as in `rank_bm25`. A passage's length is compared with a fixed average, measured on
# both corpora, so its vector never has to be recomputed when the corpus grows.
K1 = 1.5
B = 0.75
AVG_TOKENS = 86

CHUNK_FIELDS = tuple(f.name for f in fields(Chunk))


def token_id(token: str) -> int:
    """A word as a dimension of the sparse vector."""
    return zlib.crc32(token.encode("utf-8"))


def passage_vector(text: str) -> tuple[list[int], list[float]]:
    """The keyword side of a passage: one weight per word, by how often it occurs and how
    long the passage is. Qdrant multiplies in how rare the word is across the collection."""
    tokens = tokenize(text)
    weights: dict[int, float] = {}
    for token, tf in Counter(tokens).items():
        weight = tf * (K1 + 1) / (tf + K1 * (1 - B + B * len(tokens) / AVG_TOKENS))
        weights[token_id(token)] = weights.get(token_id(token), 0.0) + weight
    return list(weights), list(weights.values())


def query_vector(text: str) -> tuple[list[int], list[float]]:
    ids = list(dict.fromkeys(token_id(t) for t in tokenize(text)))
    return ids, [1.0] * len(ids)


def point_id(chunk: Chunk) -> str:
    """Qdrant wants a number or a UUID as id, so the passage id is turned into one."""
    return str(uuid.uuid5(NAMESPACE, chunk.id))


def openings(chunks: list[Chunk]) -> set[str]:
    """The ids of the first passage of every document."""
    first: dict[tuple[int, str], str] = {}
    for chunk in chunks:
        first.setdefault((chunk.release_id, chunk.url), chunk.id)
    return set(first.values())


def digest(payload: dict) -> str:
    """Fingerprint of a passage as stored, to tell whether it must be sent again."""
    body = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(body.encode("utf-8")).hexdigest()[:16]


class QdrantRetriever:
    """Search over one corpus in Qdrant. Same methods as `disclosures.retrieve.Retriever`."""

    version = ""  # the collection is always current, so there is no file version to report

    def __init__(
        self,
        client,
        collection: str,
        embedder: Embedder,
        mode: str = "hybrid",
        reranker: Reranker | None = None,
    ) -> None:
        from qdrant_client import models

        self.q = models
        self.client = client
        self.collection = collection
        self.embedder = embedder
        self.mode = mode
        self.reranker = reranker
        self._values: dict[str, tuple[float, list[str]]] = {}

    # --- keeping the collection in step with an index ----------------------------------

    def exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def create(self, size: int) -> None:
        q = self.q
        self.client.create_collection(
            self.collection,
            # The vectors are unit length, so the dot product is the cosine.
            vectors_config={DENSE: q.VectorParams(size=size, distance=q.Distance.DOT)},
            sparse_vectors_config={SPARSE: q.SparseVectorParams(modifier=q.Modifier.IDF)},
        )
        indexed = {
            "published": q.PayloadSchemaType.DATETIME,
            "company": q.PayloadSchemaType.KEYWORD,
            "category": q.PayloadSchemaType.KEYWORD,
            "event": q.PayloadSchemaType.KEYWORD,
            "release_id": q.PayloadSchemaType.INTEGER,
            "opening": q.PayloadSchemaType.BOOL,
        }
        for field, schema in indexed.items():
            self.client.create_payload_index(self.collection, field, field_schema=schema)

    def stored(self) -> dict[str, str]:
        """The fingerprint of every passage in the collection, by point id."""
        found, offset = {}, None
        while True:
            points, offset = self.client.scroll(
                self.collection,
                limit=PAGE,
                offset=offset,
                with_payload=["digest"],
                with_vectors=False,
            )
            found.update({str(p.id): (p.payload or {}).get("digest", "") for p in points})
            if offset is None:
                return found

    def sync(self, index: Index) -> dict[str, int]:
        """Make the collection hold exactly the passages of `index`.

        Only passages that are new or changed are sent, and those the index no longer
        holds are deleted. Returns how many of each.
        """
        q = self.q
        if not self.exists():
            self.create(index.vectors.shape[1])
        stored = self.stored()
        first = openings(index.chunks)
        new, wanted = [], set()
        for i, chunk in enumerate(index.chunks):
            payload = asdict(chunk) | {"opening": chunk.id in first}
            payload["digest"] = digest(payload)
            pid = point_id(chunk)
            wanted.add(pid)
            if stored.get(pid) != payload["digest"]:
                new.append((pid, i, payload))
        for start in range(0, len(new), BATCH):
            points = []
            for pid, i, payload in new[start : start + BATCH]:
                ids, weights = passage_vector(index.chunks[i].embed_text)
                vector = {
                    DENSE: index.vectors[i].tolist(),
                    SPARSE: q.SparseVector(indices=ids, values=weights),
                }
                points.append(q.PointStruct(id=pid, vector=vector, payload=payload))
            self.client.upsert(self.collection, points, wait=True)
        gone = [pid for pid in stored if pid not in wanted]
        for start in range(0, len(gone), PAGE):
            selector = q.PointIdsList(points=gone[start : start + PAGE])
            self.client.delete(self.collection, points_selector=selector, wait=True)
        return {"sent": len(new), "deleted": len(gone), "passages": len(index.chunks)}

    # --- searching -----------------------------------------------------------------------

    def values(self, field: str) -> list[str]:
        """Every value of a field in the collection, such as the company names."""
        kept = self._values.get(field)
        if kept and time.monotonic() - kept[0] < VALUES_TTL:
            return kept[1]
        hits = self.client.facet(self.collection, field, limit=100_000, exact=True).hits
        found = [str(h.value) for h in hits]
        self._values[field] = (time.monotonic(), found)
        return found

    def condition(self, f: Filters):
        """`f` as a Qdrant filter, or None when nothing can match it.

        A company or a category is given as part of a name, in any case. Qdrant matches
        whole values, so the part is first turned into the names that hold it.
        """
        q = self.q
        must = []
        if f.as_of or f.since:
            window = q.DatetimeRange(
                lte=iso(f.as_of, end_of_day=True) if f.as_of else None,
                gte=iso(f.since) if f.since else None,
            )
            must.append(q.FieldCondition(key="published", range=window))
        for field, part in (("company", f.company), ("category", f.category)):
            if part:
                names = [v for v in self.values(field) if part.lower() in v.lower()]
                if not names:
                    return None
                must.append(q.FieldCondition(key=field, match=q.MatchAny(any=names)))
        if f.event:
            must.append(q.FieldCondition(key="event", match=q.MatchValue(value=f.event)))
        return q.Filter(must=must)

    def search(
        self,
        query: str,
        k: int = 8,
        filters: Filters | None = None,
        mode: str | None = None,
        per_release: int = 2,
    ) -> list[Hit]:
        """Top `k` passages, at most `per_release` from the same release.

        `mode` is "bm25", "dense" or "hybrid", with "+rerank" as in the file retriever.
        """
        q = self.q
        mode, _, rerank = (mode or self.mode).partition("+")
        if rerank and (rerank != "rerank" or self.reranker is None):
            raise ValueError(f"mode {mode}+{rerank} needs a reranker")
        if mode not in ("bm25", "dense", "hybrid"):
            raise ValueError(f"unknown mode {mode!r}")
        within = self.condition(filters or Filters())
        if within is None:
            return []
        ids, weights = query_vector(query)
        keywords = q.SparseVector(indices=ids, values=weights)
        if mode != "dense" and not ids:
            if mode == "bm25":
                return []
            mode = "dense"  # a query without a word to match: only the embedding can rank
        if mode == "bm25":
            ranking = {"query": keywords, "using": SPARSE, "query_filter": within}
        else:
            vector = self.embedder.embed([query], query=True)[0].tolist()
            if mode == "dense":
                ranking = {"query": vector, "using": DENSE, "query_filter": within}
            else:
                ranking = {
                    "prefetch": [
                        q.Prefetch(query=vector, using=DENSE, limit=DEPTH, filter=within),
                        q.Prefetch(query=keywords, using=SPARSE, limit=DEPTH, filter=within),
                    ],
                    "query": q.RrfQuery(rrf=q.Rrf(k=RRF_K)),
                }

        if rerank:
            pool = self.client.query_points(self.collection, limit=RERANK_POOL, **ranking).points
            chunks = [_chunk(p.payload) for p in pool]
            scores = self.reranker.score(query, [c.embed_text for c in chunks])
            ranked = sorted(zip(scores, chunks), key=lambda pair: -pair[0])
            return _capped(ranked, k, per_release)
        # One release can fill the whole pool, so a short result is fetched again deeper.
        for limit in (POOL, POOL * 8):
            points = self.client.query_points(self.collection, limit=limit, **ranking).points
            hits = _capped([(p.score, _chunk(p.payload)) for p in points], k, per_release)
            if len(hits) == k or len(points) < limit:
                break
        return hits

    def latest(self, k: int = 10, filters: Filters | None = None) -> list[Chunk]:
        """The opening passage of each of the `k` newest documents that pass `filters`."""
        q = self.q
        within = self.condition(filters or Filters())
        if within is None:
            return []
        first = q.FieldCondition(key="opening", match=q.MatchValue(value=True))
        points, _ = self.client.scroll(
            self.collection,
            scroll_filter=q.Filter(must=[*within.must, first]),
            order_by=q.OrderBy(key="published", direction=q.Direction.DESC),
            limit=k,
        )
        return [_chunk(p.payload) for p in points]

    def newest(self) -> str | None:
        """Publication time of the newest passage in the collection."""
        found = self.latest(1)
        return found[0].published if found else None

    def passages(self) -> int:
        return self.client.count(self.collection, exact=True).count if self.exists() else 0

    def companies(self, prefix: str = "", as_of: str | None = None, limit: int = 30) -> list[str]:
        within = self.condition(Filters(as_of=as_of))
        hits = self.client.facet(
            self.collection, "company", facet_filter=within, limit=100_000, exact=True
        ).hits
        names = sorted(str(h.value) for h in hits if prefix.lower() in str(h.value).lower())
        return names[:limit]


def _capped(ranked: list[tuple[float, Chunk]], k: int, per_release: int) -> list[Hit]:
    """The first `k` of the ranked passages, with at most `per_release` from one release."""
    hits: list[Hit] = []
    taken: dict[int, int] = {}
    for score, chunk in ranked:
        if len(hits) == k:
            break
        if taken.get(chunk.release_id, 0) < per_release:
            taken[chunk.release_id] = taken.get(chunk.release_id, 0) + 1
            hits.append(Hit(chunk, float(score)))
    return hits


def _chunk(payload: dict) -> Chunk:
    return Chunk(**{name: payload.get(name) for name in CHUNK_FIELDS})


@lru_cache(maxsize=4)
def _client(url: str, api_key: str, path: str):
    from qdrant_client import QdrantClient

    if url:
        return QdrantClient(url=url, api_key=api_key or None, timeout=60)
    return QdrantClient(path=path)  # Qdrant's local mode: one process at a time


def qdrant_retriever(
    cfg: Settings, corpus: str, embedder: Embedder, reranker: Reranker | None = None
) -> QdrantRetriever:
    """The Qdrant search over one corpus, on the cluster in the settings."""
    client = _client(cfg.qdrant_url, cfg.qdrant_api_key, str(cfg.data_dir / "qdrant"))
    collection = f"{cfg.qdrant_prefix}-{corpus}"
    return QdrantRetriever(client, collection, embedder, cfg.search_mode, reranker)
