"""Load test of the web service, with a stand-in for the language model.

The language model sets how many questions a day can be answered, long before the service
does, so a load test against the real model measures the model's capacity and not the
service. Here the model is replaced by a stand-in that waits as long as a real call takes
and then replies the way a model would: it calls every search tool with the question,
queries the trade table, and answers with the first source it was given. Everything else
is the real service: the request handling, the embedding of the query, the search in both
indexes, the trade table and the citation check.

Start the service on one core and 4 GB, the size it has on Cloud Run:

    STAND_IN_SECONDS=1.8 ARCHITECTURE=single systemd-run --user --scope \\
        -p CPUQuota=100% -p MemoryMax=4G \\
        uv run uvicorn evals.load:service --factory --port 8081

Then send it dev questions from a number of users, each asking again as soon as it has
its answer:

    uv run python -m evals.load --pattern ramp      # 1, 2, 4, 8, 16, 32 users, a minute each
    uv run python -m evals.load --pattern spike     # 2 users, then 32, then 2 again
    uv run python -m evals.load --pattern steady --users 8 --seconds 3600

Costs no tokens. Writes results/load-<name>.json. What the local run does not show: the
queue Cloud Run puts in front of the service (8 requests at a time per instance) and
BigQuery in place of the local trade table. scripts/load-test.sh runs the same patterns
on Cloud Run: it deploys this service as two test services that require login, one per
design, and deletes them afterwards. Neither run says anything about the model's limits.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import replace
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from disclosures import wiring
from disclosures.agents.supervisor import Assignment, Plan
from disclosures.app import create_app
from disclosures.cloud.warehouse import VIEW
from disclosures.config import Settings
from disclosures.telemetry import log

PATTERNS = {
    "ramp": [(users, None) for users in (1, 2, 4, 8, 16, 32)],
    "spike": [(2, 30), (32, 30), (2, 30)],
}


class StandIn:
    """Replies as a chat model would, after `seconds`, without knowing anything."""

    def __init__(self, seconds: float, tools: list[dict] | None = None, plans: bool = False):
        self.seconds, self.tools, self.plans = seconds, tools or [], plans

    def bind_tools(self, tools: list[dict]) -> StandIn:
        return StandIn(self.seconds, tools=tools)

    def with_structured_output(self, schema, include_raw: bool = False) -> StandIn:
        return StandIn(self.seconds, plans=True)

    def invoke(self, messages: list):
        time.sleep(self.seconds)  # a network wait: the core is free for other requests
        usage = {"input_tokens": 3000, "output_tokens": 100, "total_tokens": 3100}
        asked = next(str(m.content) for m in messages if isinstance(m, HumanMessage))
        if self.plans:
            # The supervisor: every specialist in the first round, nobody in the second.
            system = str(messages[0].content)
            first = "have answered a first round" not in system
            names = re.findall(r"^- (\w+): ", system, flags=re.MULTILINE) if first else []
            plan = Plan(assignments=[Assignment(specialist=n, question=asked) for n in names])
            return {"raw": AIMessage("", usage_metadata=usage), "parsed": plan}
        results = [str(m.content) for m in messages if isinstance(m, ToolMessage)]
        if self.tools and not results:
            calls = []
            for definition in self.tools:
                name = definition["function"]["name"]
                if name.endswith("search"):
                    calls.append({"name": name, "args": {"query": asked}, "id": name})
                elif name.endswith("query_trades"):
                    sql = f"SELECT COUNT(*) AS trades FROM {VIEW}"
                    calls.append({"name": name, "args": {"sql": sql}, "id": name})
            return AIMessage("", tool_calls=calls, usage_metadata=usage)
        # The last call of a specialist, or the judge combining findings: cite one source.
        ids = re.findall(r"\b([PRI]\d+)\b", " ".join(results) or asked)
        return AIMessage(f"A stand-in answer [{ids[0] if ids else 'P1'}].", usage_metadata=usage)


def service():
    """The web service with the stand-in as its model and the demo's question limits lifted.

    It also logs what a load test needs to tell where a request waited: how long each
    request spent inside the service and how many were inside with it ("served"), and how
    late the event loop ran ("loop_lag", every ten seconds). A request that the user
    waited longer for than "served" says was held back before it reached the service.
    """
    seconds = float(os.environ.get("STAND_IN_SECONDS", "1.8"))
    wiring.chat_model = lambda cfg: StandIn(seconds)
    app = create_app(cfg=replace(Settings(), per_ip_per_min=10**9, daily_cap=10**9))
    inside = 0
    watching = False

    async def watch() -> None:
        worst = 0.0
        ticks = 0
        while True:
            before = time.monotonic()
            await asyncio.sleep(0.1)
            worst = max(worst, time.monotonic() - before - 0.1)
            ticks += 1
            if ticks % 100 == 0:
                log("loop_lag", worst_ms=int(worst * 1000), inside=inside)
                worst = 0.0

    @app.middleware("http")
    async def timed(request, call_next):
        nonlocal inside, watching
        if not watching:
            watching = True
            app.state.watch = asyncio.create_task(watch())
        started = time.monotonic()
        inside += 1
        try:
            response = await call_next(request)
        finally:
            inside -= 1
        if request.url.path == "/ask":
            ms = int((time.monotonic() - started) * 1000)
            log("served", total_ms=ms, inside=inside + 1, status=response.status_code)
        return response

    return app


def percentile(values: list[float], share: float) -> float | None:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * share))] if ordered else None


def phase(url: str, questions: list, users: int, seconds: float, token: str = "") -> dict:
    """`users` users asking for `seconds`, each again as soon as it has its answer."""
    done: list[tuple[int, float]] = []  # status and seconds of each request
    lock = threading.Lock()
    stop = time.monotonic() + seconds
    headers = {"content-type": "application/json"}
    if token:  # a service that requires login
        headers["authorization"] = f"Bearer {token}"

    def user(number: int) -> None:
        i = number
        while time.monotonic() < stop:
            q = questions[i % len(questions)]
            i += users
            body = json.dumps({"question": q.question, "as_of": q.as_of}).encode()
            request = urllib.request.Request(f"{url}/ask", data=body, headers=headers)
            started = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    response.read()
                    status = response.status
            except urllib.error.HTTPError as err:
                status = err.code
            except OSError:  # refused, reset or timed out
                status = 0
            with lock:
                done.append((status, time.monotonic() - started))

    threads = [threading.Thread(target=user, args=(n,)) for n in range(users)]
    started = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    took = time.monotonic() - started
    return summary(users, took, done)


def summary(users: int, took: float, done: list[tuple[int, float]]) -> dict:
    """Counts and times of one phase. The times are of the answered requests only."""
    times = [seconds for status, seconds in done if status == 200]
    p50, p95 = percentile(times, 0.5), percentile(times, 0.95)
    return {
        "users": users,
        "seconds": round(took, 1),
        "requests": len(done),
        "failed": len(done) - len(times),
        # By HTTP status, 0 for a request that got no reply. 429 is Cloud Run turning a
        # request away because its queue is full.
        "statuses": {str(k): v for k, v in sorted(Counter(s for s, _ in done).items())},
        "answers_per_second": round(len(times) / took, 2) if took else 0.0,
        "p50_s": round(p50, 2) if p50 is not None else None,
        "p95_s": round(p95, 2) if p95 is not None else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--url", default="http://127.0.0.1:8081")
    ap.add_argument("--pattern", choices=[*PATTERNS, "steady"], default="ramp")
    ap.add_argument("--users", type=int, default=8, help="for steady")
    ap.add_argument("--seconds", type=float, default=60, help="per step of ramp, or for steady")
    ap.add_argument("--name", default="", help="for the result file: load-<name>.json")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    token = os.environ.get("LOAD_TOKEN", "")  # an identity token, for a service with login

    from .common import load  # here, so that the service itself needs only this file

    questions = [q for q in load("dev") if q.required]
    steps = PATTERNS.get(args.pattern, [(args.users, args.seconds)])
    phases = []
    for users, seconds in steps:
        result = phase(args.url, questions, users, seconds or args.seconds, token)
        print(json.dumps(result), flush=True)
        phases.append(result)
    name = args.name or args.pattern
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"load-{name}.json").write_text(
        json.dumps({"pattern": args.pattern, "phases": phases}, indent=2)
    )


if __name__ == "__main__":
    main()
