"""HTTP service.

POST /ask      answers a question, or a follow-up when earlier turns are sent along,
               with the design the ARCHITECTURE setting names
POST /compare  answers it with both designs at the same time, one line of JSON per design
               as each finishes. This is what the web client calls
GET  /search   retrieval only, in one corpus (no model call)
GET  /health   which indexes and which graph are loaded, their versions and how fresh they are
GET  /         a one-page web client
"""

from __future__ import annotations

import json
import time
from collections import defaultdict, deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .agents import Answer, Direct, MultiAgent, Turn
from .agents.base import today
from .agents.graph import Step
from .cloud.graph import GraphStore
from .config import Settings
from .index import CORPORA
from .retrieve import Filters, Search
from .telemetry import cost_usd, log
from .wiring import build_designs, load_graph, load_retrievers

STATIC = Path(__file__).parent / "static"
FAILED = "The language model could not be reached."
DATE = r"^\d{4}-\d{2}-\d{2}$"


class EarlierTurn(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    answer: str = Field(max_length=6000)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    as_of: str | None = Field(default=None, pattern=DATE, description="Answer as of this date")
    history: list[EarlierTurn] = Field(
        default_factory=list,
        max_length=12,
        description="Earlier turns of the conversation, oldest first, for a follow-up question",
    )


def step(s: Step) -> dict:
    """The supervisor's or the judge's part in an answer, as the client draws it."""
    return {
        "ran": s.ran,
        "latency_ms": s.latency_ms,
        "tokens": {"in": s.tokens_in, "out": s.tokens_out},
    }


def shape(ans: Answer, design: str, as_of: str | None, cost: float) -> dict:
    """One design's answer and how it was made, as `/ask` and `/compare` return it."""
    # The parallel specialists finish in any order. The client draws them in team order,
    # and a specialist's follow-up task after its first.
    findings = sorted(ans.findings, key=lambda f: (f.round, ans.team.index(f.specialist)))
    steps = (ans.plan, ans.review, ans.judge)
    return {
        "design": design,
        "answer": ans.text,
        "question": ans.question,  # as answered: a follow-up is rewritten to stand alone
        "answerable": ans.answerable,
        "citations": [asdict(s) for s in ans.citations],
        "as_of": today(as_of),
        "team": ans.team,
        "supervisor": step(ans.supervisor),
        "plan": step(ans.plan),
        "review": step(ans.review),
        "specialists": [
            {
                "name": f.specialist,
                "round": f.round,
                "question": f.question,
                "answerable": f.answerable,
                # A finding without an answer is uncited text, which the judge never
                # sees either, so only its absence is shown.
                "text": f.text if f.answerable else "",
                "tool_calls": f.tool_calls,
                "cited": [s.id for s in f.sources],
                "seen": f.seen,
                "rounds": f.rounds,
                "stopped_early": f.stopped_early,
                "latency_ms": f.latency_ms,
                "tokens": {"in": f.usage.tokens_in, "out": f.usage.tokens_out},
            }
            for f in findings
        ],
        "judge": step(ans.judge),
        # Every agent replies once more than it has rounds of tool calls.
        "model_calls": sum(f.rounds + 1 for f in findings) + sum(s.ran for s in steps),
        "latency_ms": ans.latency_ms,
        "tokens": {"in": ans.tokens_in, "out": ans.tokens_out},
        "cost_usd": cost,
    }


class Limiter:
    """Spending guard for a public endpoint: a per-client rate limit and a daily total.

    Counters live in memory, so they hold per instance and start over when it restarts,
    as it does after each ingestion run that brings new indexes. The service runs at most
    one instance (see infra/), so the daily total holds between restarts.
    """

    def __init__(self, per_minute: int, per_day: int) -> None:
        self.per_minute = per_minute
        self.per_day = per_day
        self.recent: dict[str, deque[float]] = defaultdict(deque)
        self.day = ""
        self.count = 0

    def check(self, client: str) -> None:
        now = time.time()
        today = datetime.now(UTC).strftime("%Y-%m-%d")
        if today != self.day:
            self.day, self.count = today, 0
            self.recent.clear()
        if self.count >= self.per_day:
            raise HTTPException(429, "The daily question limit for this demo has been reached.")
        window = self.recent[client]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= self.per_minute:
            raise HTTPException(429, "Too many questions, try again in a minute.")
        window.append(now)
        self.count += 1


def create_app(
    assistant: MultiAgent | Direct | dict[str, MultiAgent | Direct] | None = None,
    retrievers: dict[str, Search] | None = None,
    cfg: Settings | None = None,
    graph: GraphStore | None = None,
) -> FastAPI:
    """The web service. Production loads the retrievers and builds both designs.

    Tests pass ready ones: both designs by name, or one assistant, which then stands in
    for the design that ARCHITECTURE names.
    """
    cfg = cfg or Settings()
    limiter = Limiter(cfg.per_ip_per_min, cfg.daily_cap)
    given = (
        assistant
        if assistant is None or isinstance(assistant, dict)
        else {cfg.architecture: assistant}
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.retrievers = load_retrievers(cfg) if retrievers is None else retrievers
        app.state.graph = graph if graph is not None or given is not None else load_graph(cfg)
        app.state.designs = given
        yield

    app = FastAPI(title="Swedish Disclosure RAG", lifespan=lifespan)

    def designs() -> dict[str, MultiAgent | Direct]:
        # Built on the first question, so search and health checks work without model credentials.
        if app.state.designs is None:
            app.state.designs = build_designs(cfg, app.state.retrievers, app.state.graph)
        return app.state.designs

    def caller(request: Request) -> str:
        # Cloud Run puts the caller's address first in X-Forwarded-For.
        forwarded = request.headers.get("x-forwarded-for", "")
        return forwarded.split(",")[0].strip() or (request.client.host if request.client else "?")

    def run(design: str, body: AskRequest) -> dict:
        """Answer with one design, log it, and return what the client gets."""
        history = [Turn(t.question, t.answer) for t in body.history]
        ans = designs()[design].answer(body.question, as_of=body.as_of, history=history)
        cost = cost_usd(ans.tokens_in, ans.tokens_out, cfg.price_in, cfg.price_out)
        log(
            "ask",
            design=design,
            latency_ms=ans.latency_ms,
            tokens_in=ans.tokens_in,
            tokens_out=ans.tokens_out,
            cost_usd=cost,
            answerable=ans.answerable,
            citations=len(ans.citations),
            specialists=[f.specialist for f in ans.findings],
            tool_calls=sum(len(f.tool_calls) for f in ans.findings),
            stopped_early=any(f.stopped_early for f in ans.findings),
            as_of=body.as_of,
            earlier_turns=len(body.history),
            model=cfg.llm_model,
        )
        return shape(ans, design, body.as_of, cost)

    @app.get("/health")
    def health() -> dict:
        # The ingestion job compares the versions with the indexes it just published.
        corpora = {
            name: {"passages": r.passages(), "newest": r.newest(), "version": r.version}
            for name, r in app.state.retrievers.items()
        }
        # The sources the assistant can read, in the order of the SPECIALISTS setting.
        names = [name.strip() for name in cfg.specialists.split(",")]
        ready = {*corpora, "insider"} | ({"graph"} if app.state.graph is not None else set())
        status = {
            "status": "ok",
            "corpora": corpora,
            "specialists": [name for name in names if name in ready],
        }
        if app.state.graph is not None:
            version = getattr(app.state.graph, "version", "")
            status["graph"] = app.state.graph.counts() | {"version": version}
        return status

    @app.get("/search")
    def search(
        q: str,
        corpus: str = "press",
        as_of: str | None = None,
        company: str | None = None,
        k: int = 8,
    ) -> dict:
        if corpus not in app.state.retrievers:
            raise HTTPException(404, f"No index for {corpus!r}. Choose from {list(CORPORA)}.")
        hits = app.state.retrievers[corpus].search(
            q, k=min(k, 20), filters=Filters(as_of=as_of, company=company)
        )
        return {"hits": [asdict(h.chunk) | {"score": round(h.score, 4)} for h in hits]}

    @app.post("/ask")
    def ask(body: AskRequest, request: Request) -> dict:
        limiter.check(caller(request))
        try:
            return run(cfg.architecture, body)
        except Exception as err:  # model or network failure: log it, return a clean error
            log("ask_failed", severity="ERROR", design=cfg.architecture, error=repr(err)[:500])
            raise HTTPException(502, FAILED) from err

    @app.post("/compare")
    def compare(body: AskRequest, request: Request) -> StreamingResponse:
        """The same question to both designs at once. Counts as one question.

        The reply is one line of JSON per design, sent when that design has finished, so
        the client can show the faster one while the other still works. A design that
        fails sends a line with "error" in place of its answer.
        """
        limiter.check(caller(request))
        ready = designs()

        def one(design: str) -> dict:
            try:
                return run(design, body)
            except Exception as err:  # noqa: BLE001  the other design may still answer
                log("ask_failed", severity="ERROR", design=design, error=repr(err)[:500])
                return {"design": design, "error": FAILED}

        def lines() -> Iterator[str]:
            with ThreadPoolExecutor(len(ready)) as pool:
                for done in as_completed([pool.submit(one, name) for name in ready]):
                    yield json.dumps(done.result(), ensure_ascii=False) + "\n"

        # Without this header a proxy may hold the first line back until the second is ready.
        headers = {"cache-control": "no-store", "x-accel-buffering": "no"}
        return StreamingResponse(lines(), media_type="application/x-ndjson", headers=headers)

    @app.get("/")
    def home() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app
