"""The vector database: it must search like the index files do, and stay in step with them.

The shared tests run against the index files in memory, against Qdrant's local mode, and
against a Qdrant server when TEST_QDRANT_URL names one.
"""

import os
import uuid

import pytest
from qdrant_client import QdrantClient

from disclosures.cloud.vectors import (
    AVG_TOKENS,
    QdrantRetriever,
    passage_vector,
    point_id,
    qdrant_retriever,
    query_vector,
    token_id,
)
from disclosures.config import Settings
from disclosures.index import build, chunk_release, tokenize
from disclosures.retrieve import Filters, Retriever
from disclosures.wiring import load_retrievers

from .conftest import RELEASES, HashEmbedder, release

LONG = release(5, "Epsilon AB", "Epsilon rapporterar", "2026-10-01T07:00:00Z", "rad om vd\n" * 400)


def chunks(releases):
    return [c for rel in releases for c in chunk_release(rel)]


def in_qdrant(client, releases, reranker=None):
    embedder = HashEmbedder()
    found = QdrantRetriever(client, f"test-{uuid.uuid4().hex}", embedder, reranker=reranker)
    found.sync(build(chunks(releases), embedder))
    return found


@pytest.fixture(params=["files", "qdrant", "qdrant-server"])
def make(request):
    """Builds a retriever over the given releases, in each kind of store."""
    made = []

    def build_one(releases, reranker=None):
        embedder = HashEmbedder()
        if request.param == "files":
            return Retriever(build(chunks(releases), embedder), embedder, reranker=reranker)
        if request.param == "qdrant":
            client = QdrantClient(":memory:")
        else:
            url = os.environ.get("TEST_QDRANT_URL")
            if not url:
                pytest.skip("set TEST_QDRANT_URL to test against a Qdrant server")
            client = QdrantClient(url=url, api_key=os.environ.get("TEST_QDRANT_API_KEY"))
        made.append(in_qdrant(client, releases, reranker))
        return made[-1]

    yield build_one
    for found in made:
        found.client.delete_collection(found.collection)


@pytest.fixture
def qdrant():
    return in_qdrant(QdrantClient(":memory:"), RELEASES)


# --- the same behaviour in every store ----------------------------------------------------


def test_search_finds_the_matching_release_in_every_mode(make):
    search = make(RELEASES)
    for mode in ("bm25", "dense", "hybrid"):
        hits = search.search("ny verkställande direktör", mode=mode)
        assert hits[0].chunk.release_id == 1, mode
        assert hits[0].chunk.headline == "Alfa byter vd" and hits[0].chunk.company == "Alfa AB"


def test_nothing_published_after_the_date_comes_back(make):
    search = make(RELEASES)
    for mode in ("bm25", "dense", "hybrid"):
        hits = search.search(
            "Alfa sänker prognosen", filters=Filters(as_of="2026-06-30"), mode=mode
        )
        assert hits and all(h.chunk.published <= "2026-06-30T23:59:59Z" for h in hits), mode
    assert 3 in {
        h.chunk.release_id
        for h in search.search("sänker prognosen", filters=Filters(as_of="2026-09-10"))
    }
    assert search.search("Alfa", filters=Filters(as_of="2020-01-01")) == []
    since = search.search("Alfa", filters=Filters(since="2026-09-01"))
    assert [h.chunk.release_id for h in since] == [3]


def test_filters_take_part_of_a_company_name_or_a_category(make):
    search = make(RELEASES)
    hits = search.search("avtal", filters=Filters(company="beta"))
    assert {h.chunk.company for h in hits} == {"Beta AB"}
    assert [
        h.chunk.release_id for h in search.search("Alfa", filters=Filters(category="insider"))
    ] == [3]
    assert search.search("Alfa", filters=Filters(company="finns inte")) == []


def test_at_most_two_passages_come_from_one_release(make):
    search = make([*RELEASES, LONG])
    hits = search.search("rad om vd", k=8)
    from_long = [h for h in hits if h.chunk.release_id == 5]
    assert len(from_long) == 2 and len(hits) > 2
    assert (
        len([h for h in search.search("rad om vd", per_release=3) if h.chunk.release_id == 5]) == 3
    )


def test_latest_lists_one_opening_passage_per_document_newest_first(make):
    search = make([*RELEASES, LONG])
    (newest, *rest) = search.latest()
    assert newest.id == "5-1" and [c.release_id for c in rest] == [3, 2, 1]
    assert [c.release_id for c in search.latest(k=1, filters=Filters(as_of="2026-06-30"))] == [2]
    assert [c.release_id for c in search.latest(filters=Filters(company="alfa"))] == [3, 1]
    assert search.newest() == "2026-10-01T07:00:00Z"


def test_companies_and_passages(make):
    search = make(RELEASES)
    assert search.companies() == ["Alfa AB", "Beta AB"]
    assert search.companies("bet") == ["Beta AB"]
    assert search.companies(as_of="2026-03-31") == ["Alfa AB"]
    assert search.passages() == len(chunks(RELEASES))


class LastFirst:
    """A reranker that turns the first ranking upside down."""

    def score(self, query, texts):
        return [float(i) for i in range(len(texts))]


def test_the_reranker_reorders_the_first_ranking_and_keeps_the_date_filter(make):
    search = make(RELEASES, LastFirst())
    plain = [h.chunk.id for h in search.search("Alfa byter vd", mode="hybrid")]
    reranked = [h.chunk.id for h in search.search("Alfa byter vd", mode="hybrid+rerank")]
    assert reranked == plain[::-1]
    early = search.search("Alfa", filters=Filters(as_of="2026-06-30"), mode="dense+rerank")
    assert early and all(h.chunk.published <= "2026-06-30T23:59:59Z" for h in early)
    with pytest.raises(ValueError, match="needs a reranker"):
        make(RELEASES).search("Alfa", mode="hybrid+rerank")


# --- Qdrant only --------------------------------------------------------------------------


def test_the_keyword_vector_weighs_a_word_by_count_and_passage_length():
    ids, weights = passage_vector("vd vd avgår")
    by_token = dict(zip(ids, weights))
    assert set(by_token) == {token_id("vd"), token_id("avgår")}
    assert by_token[token_id("vd")] > by_token[token_id("avgår")]
    long = dict(zip(*passage_vector("vd " + "ord " * (AVG_TOKENS * 3))))
    assert long[token_id("vd")] < by_token[token_id("avgår")]  # a long passage counts for less
    assert query_vector("VD avgår, vd") == ([token_id("vd"), token_id("avgår")], [1.0, 1.0])
    assert tokenize("VD avgår") == ["vd", "avgår"]


def test_sync_sends_only_what_is_new_or_changed_and_deletes_the_rest(qdrant):
    embedder = HashEmbedder()
    first = build(chunks(RELEASES), embedder)
    assert qdrant.sync(first) == {"sent": 0, "deleted": 0, "passages": 3}

    grown = build(chunks([*RELEASES, LONG]), embedder, first)
    sent = qdrant.sync(grown)
    assert sent["sent"] == len(chunks([LONG])) and sent["deleted"] == 0
    assert qdrant.passages() == len(grown.chunks)

    changed = release(
        2, "Beta AB", "Beta förvärvar Gamma", "2026-06-15T06:30:00Z", "Ny text om Zeta."
    )
    after = build(chunks([RELEASES[0], changed]), embedder)
    assert qdrant.sync(after) == {"sent": 1, "deleted": 1 + len(chunks([LONG])), "passages": 2}
    assert [h.chunk.text for h in qdrant.search("Zeta", mode="bm25")] == ["Ny text om Zeta."]
    assert qdrant.search("sänker prognosen", mode="bm25") == []  # release 3 is gone


def test_a_passage_keeps_its_point_id_and_all_its_fields(qdrant):
    (chunk,) = chunk_release(RELEASES[0])
    assert point_id(chunk) == point_id(chunk) and len(point_id(chunk)) == 36
    (hit,) = qdrant.search("Anna Berg", filters=Filters(company="Alfa", as_of="2026-03-01"))
    assert hit.chunk == chunk


def test_a_query_without_a_word_falls_back_to_the_embedding(qdrant):
    assert qdrant.search("?", mode="bm25") == []
    assert len(qdrant.search("?", mode="hybrid")) == 3
    with pytest.raises(ValueError, match="unknown mode"):
        qdrant.search("Alfa", mode="other")


def test_the_settings_choose_the_vector_store(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("VECTOR_STORE", "qdrant")
    monkeypatch.setenv("QDRANT_PREFIX", "demo")
    embedder = HashEmbedder()
    press = qdrant_retriever(Settings(), "press", embedder)
    assert press.collection == "demo-press" and press.passages() == 0
    press.sync(build(chunks(RELEASES), embedder))
    monkeypatch.setattr("disclosures.wiring.FastEmbedder", lambda model, cache: embedder)
    retrievers = load_retrievers(Settings())
    assert list(retrievers) == ["press"]  # the reports collection is empty, so it is left out
    assert retrievers["press"].passages() == 3 and retrievers["press"].version == ""
    monkeypatch.setenv("VECTOR_STORE", "other")
    with pytest.raises(ValueError, match="unknown VECTOR_STORE"):
        load_retrievers(Settings())
