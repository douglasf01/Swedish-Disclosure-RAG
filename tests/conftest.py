"""Shared fakes and fixtures: a deterministic embedder, a scripted chat model and a small
corpus for each of the three sources, so the tests need no network and no model."""

import hashlib

import numpy as np
import pytest
from langchain_core.messages import AIMessage

from disclosures import store
from disclosures.agents.supervisor import Assignment, Plan
from disclosures.cloud.warehouse import SqliteWarehouse
from disclosures.index import build, chunk_release, chunk_report, tokenize
from disclosures.retrieve import Retriever
from disclosures.store import PAGE_BREAK, TRADE_COLUMNS, Release, Report


class HashEmbedder:
    """Bag-of-words vectors from hashed tokens: texts sharing words get similar vectors."""

    def embed(self, texts, query=False):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in tokenize(text):
                out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % 64] += 1
        return out / np.linalg.norm(out, axis=1, keepdims=True).clip(min=1e-9)


class ScriptedModel:
    """Stands in for a chat model: replays fixed replies in order and records what it was sent.

    A reply is an AIMessage, or a Plan when the caller asked for structured output.
    """

    def __init__(self, *replies):
        self.replies = list(replies)
        self.sent = []  # one list of messages per call

    def bind_tools(self, tools):
        return self

    def with_structured_output(self, schema, include_raw=False):
        return _Structured(self)

    def invoke(self, messages):
        self.sent.append(list(messages))
        return self.replies.pop(0)


class _Structured:
    def __init__(self, model):
        self.model = model

    def invoke(self, messages):
        return {
            "raw": AIMessage("", usage_metadata=_usage(50, 5)),
            "parsed": self.model.invoke(messages),
        }


def _usage(tokens_in, tokens_out):
    return {
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "total_tokens": tokens_in + tokens_out,
    }


def tool_call(name, /, **args):
    """A model reply that calls one tool."""
    call = {"name": name, "args": args, "id": "call-1"}
    return AIMessage("", tool_calls=[call], usage_metadata=_usage(100, 10))


def search(**args):
    return tool_call("search", **args)


def final(text):
    """A model reply that ends the conversation with `text`."""
    return AIMessage(text, usage_metadata=_usage(300, 40))


def plan(**questions):
    """A supervisor reply: plan(press="...", insider="...")."""
    return Plan(assignments=[Assignment(specialist=k, question=v) for k, v in questions.items()])


def tool_result(model, call=1):
    """What the specialist sent back to the model after its `call`-th tool call, as a dict."""
    import json

    return json.loads(model.sent[call][-1].content)


def release(id, company, headline, published, text, category="Nyheter för investerare"):
    return Release(
        id, company, headline, category, "sv", published, f"https://example.test/{id}", text
    )


RELEASES = [
    release(
        1,
        "Alfa AB",
        "Alfa byter vd",
        "2026-03-01T07:00:00Z",
        "Styrelsen i Alfa har utsett Anna Berg till ny verkställande direktör.",
        "Ändring av styrelse/ledning/revisor",
    ),
    release(
        2,
        "Beta AB",
        "Beta förvärvar Gamma",
        "2026-06-15T06:30:00Z",
        "Beta har tecknat avtal om att förvärva samtliga aktier i Gamma för 400 MSEK.",
    ),
    release(
        3,
        "Alfa AB",
        "Alfa sänker prognosen",
        "2026-09-10T16:00:00Z",
        "Alfa sänker helårsprognosen för rörelseresultatet till 120 MSEK från 180 MSEK.",
        "Insiderinformation",
    ),
]

REPORTS = [
    Report(
        id="a1",
        release_id=10,
        company="Alfa AB",
        headline="Alfa delårsrapport januari-juni 2026",
        category="Halvårsrapport",
        published="2026-07-20T06:00:00Z",
        url="https://example.test/a1.pdf",
        file_name="alfa-q2.pdf",
        text=PAGE_BREAK.join(
            [
                "Alfa delårsrapport. Nettoomsättningen uppgick till 900 MSEK.",
                "Segment Norden: rörelseresultatet uppgick till 75 MSEK under kvartalet.",
            ]
        ),
    ),
]


def trade(published, issuer, person, nature, volume, price, **other):
    row = dict.fromkeys((c.name for c in TRADE_COLUMNS), "")
    flags = {c.name: 0 for c in TRADE_COLUMNS if c.kind == "flag"}
    return (
        row
        | flags
        | {
            "published": published,
            "issuer": issuer,
            "person": person,
            "notifier": person,
            "nature": nature,
            "volume": volume,
            "price": price,
            "volume_unit": "Antal",
            "currency": "SEK",
            "status": "Aktuell",
            "transaction_date": published[:10],
        }
        | other
    )


TRADES = [
    trade("2026-03-05T09:00:00Z", "Alfa AB", "Anna Berg", "Förvärv", 1000.0, 50.0),
    trade("2026-09-15T09:00:00Z", "Alfa AB", "Anna Berg", "Förvärv", 2000.0, 40.0),
    trade("2026-09-16T09:00:00Z", "Beta AB", "Bo Ek", "Avyttring", 500.0, 100.0),
]


@pytest.fixture
def retriever():
    """Retriever over the press releases."""
    embedder = HashEmbedder()
    return Retriever(build([c for r in RELEASES for c in chunk_release(r)], embedder), embedder)


@pytest.fixture
def reports_retriever():
    embedder = HashEmbedder()
    return Retriever(build([c for r in REPORTS for c in chunk_report(r)], embedder), embedder)


@pytest.fixture
def warehouse(tmp_path):
    """The SQLite warehouse over a store holding TRADES."""
    con = store.connect(tmp_path / "store.db")
    store.replace_trades(con, "2026-01-01T00:00:00Z", "2027-01-01T00:00:00Z", TRADES)
    con.close()
    return SqliteWarehouse(tmp_path / "store.db")


# --- the knowledge graph ------------------------------------------------------------------

GRAPH_RELEASES = [
    *RELEASES,
    release(
        4,
        "Beta AB",
        "Återköp av aktier i Beta under vecka 30",
        "2026-07-27T06:00:00Z",
        "Beta har återköpt 10 000 egna aktier.",
        "Förändringar i återköpta aktier",
    ),
    release(
        5,
        "Delta Group AB",
        "Delta lägger bud på Gamma",
        "2026-08-01T06:00:00Z",
        "Delta Group offentliggör ett uppköpserbjudande till aktieägarna i Gamma.",
    ),
]

GRAPH_TRADES = [
    trade("2026-03-05T09:00:00Z", "Alfa AB", "Anna Berg", "Förvärv", 1000.0, 50.0, lei="LEI-ALFA")
    | {"position": "Verkställande direktör (VD)"},
    # The same company and person, written differently.
    trade(
        "2026-09-15T09:00:00Z",
        "Alfa Aktiebolag (publ)",
        "Anna Maria Berg",
        "Förvärv",
        2000.0,
        40.0,
        lei="LEI-ALFA",
    )
    | {"position": "Verkställande direktör (VD)"},
    trade("2026-04-01T09:00:00Z", "Alfa AB", "Bo Ek", "Förvärv", 300.0, 55.0, lei="LEI-ALFA")
    | {"position": "Styrelseledamot"},
    trade("2026-09-16T09:00:00Z", "Beta AB", "Bo Ek", "Avyttring", 500.0, 100.0, lei="LEI-BETA")
    | {"position": "Styrelseordförande"},
    # A trade by a closely associated party.
    trade("2026-09-20T09:00:00Z", "Beta AB", "Bo Ek", "Förvärv", 900.0, 95.0, lei="LEI-BETA")
    | {"position": "Styrelseordförande", "notifier": "Ek Invest AB", "closely_associated": 1},
    trade("2026-05-02T09:00:00Z", "Gamma AB", "Cia Dal", "Förvärv", 10.0, 5.0, lei="LEI-GAMMA")
    | {"position": "Styrelseledamot"},
    # Filed with another company's LEI by mistake.
    trade("2026-05-03T09:00:00Z", "Gamma AB", "Cia Dal", "Förvärv", 20.0, 5.0, lei="LEI-BETA")
    | {"position": "Styrelseledamot"},
    # "Delta Group AB" in the press releases.
    trade("2026-08-20T09:00:00Z", "Delta AB", "Dan Fors", "Förvärv", 70.0, 12.0, lei="LEI-DELTA")
    | {"position": "Ekonomichef/finanschef/finansdirektör"},
]


@pytest.fixture
def graph_con(tmp_path):
    """A store holding GRAPH_RELEASES, REPORTS and GRAPH_TRADES."""
    con = store.connect(tmp_path / "graph-store.db")
    store.add_releases(con, GRAPH_RELEASES)
    for rel in GRAPH_RELEASES:
        store.set_release_text(con, rel.id, rel.text)
    report = REPORTS[0]
    store.add_reports(con, [Report(**{**report.__dict__, "release_id": 3})])
    store.set_report_text(con, report.id, report.text)
    store.replace_trades(con, "2026-01-01T00:00:00Z", "2027-01-01T00:00:00Z", GRAPH_TRADES)
    return con


@pytest.fixture
def graph(graph_con):
    from disclosures.graph import build

    return build(graph_con)
