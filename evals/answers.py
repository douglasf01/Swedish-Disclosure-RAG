"""End-to-end evaluation of the assistant. Calls the language model, so it costs tokens.

Reported:

    right               share of questions handled rightly: the judge model grades the answer
                        "correct" against the reference answer, or an unanswerable question
                        is refused. Counted over the questions with a reference answer and the
                        unanswerable ones, with a 95 % interval
    partial             share of those where the judge found part of the reference answer
    faithful            share of answers whose every claim the judge found in the cited sources
    answered            share of answerable questions that got an answer (not a refusal)
    refused             share of unanswerable questions that were correctly refused
    routed              share of questions where every expected specialist was consulted
    cited_gold          share of questions with a gold release whose answer cites one
    citation_precision  share of cited documents, on those questions, that are gold
    contains            share of questions with expected strings whose answer has them all
    leaks               cited documents published after the question's date, plus answers
                        that state a fact from after that date (must be 0)

The first three need the judge (see evals/judge.py) and are left out with `--no-judge`.

`--architecture` chooses the design, so that both are measured on the same questions, and
`--specialists` chooses who may be consulted:

    uv run python -m evals.answers                            # multi: supervisor, specialists, judge
    uv run python -m evals.answers --architecture single      # one agent with every tool
    uv run python -m evals.answers --search-mode hybrid+rerank
    uv run python -m evals.answers --specialists press        # one specialist alone
    uv run python -m evals.answers --kinds routing-trap no-answer

With JUDGE_PROVIDER=manual nothing calls a judge model: what the rules cannot settle is marked
"pending" and graded by hand with evals/pending.py. `uv run python -m evals.compare` then puts
the runs side by side.

Every answer is written to `<result file>.part` as soon as it is finished, so a run that is
stopped, or that the model's quota stops, loses nothing. `--resume` picks it up from there:

    uv run python -m evals.answers --architecture single --resume

On a machine with a Claude API key (ANTHROPIC_API_KEY or CLAUDE_API, in the environment or in
`.env`) the questions are answered by Claude and the results go to a folder named after the
model, so that development does not use up the quota the live service answers with. The
service's own model answers when asked for by name, and its results go to results/:

    LLM_PROVIDER=google uv run python -m evals.answers --architecture single

As a gate before a deploy, on a fixed sample of the dev questions:

    uv run python -m evals.answers --sample 40 --min-right 0.75
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from disclosures.agents import Answer, Source
from disclosures.config import Settings
from disclosures.telemetry import cost_usd
from disclosures.wiring import ARCHITECTURES, build_assistant, load_retrievers

from .common import (
    QUESTIONS,
    SPLITS,
    Question,
    dev_settings,
    load,
    mentions,
    patient,
    results_dir,
)
from .facts import check_all
from .judge import Judge

SOURCES = ("press", "reports", "insider")


def used_sources(a: Answer) -> list[str]:
    """The data sources an answer actually queried, whatever the design.

    The multi-agent design's specialists are named after their source. The single agent's
    tools carry the source as a prefix (press_search). A tool call that failed does not count.
    """
    used = set()
    for f in a.findings:
        for call in f.tool_calls:
            if str(call.get("result", "")).startswith("error"):
                continue
            prefix = call["name"].split("_")[0]
            used.add(prefix if prefix in SOURCES else f.specialist)
    return sorted(u for u in used if u in SOURCES)


def routed(q: Question, used: list[str]) -> bool | None:
    """Whether the sources used cover one of the question's routes. None when it has none."""
    if not q.routes:
        return None
    return any(set(route) <= set(used) for route in q.routes)


def trace(a: Answer) -> list[dict]:
    """Every finding with the question its agent was given, so routing and rewrites can be read."""
    return [
        {
            "agent": f.specialist,
            "question": f.question,
            "answerable": f.answerable,
            "text": f.text,
            "rounds": f.rounds,
            "stopped_early": f.stopped_early,
            "tool_calls": f.tool_calls,
        }
        for f in a.findings
    ]


def record(q: Question, a: Answer, cfg: Settings) -> dict:
    """One question and what the assistant did with it, as a line of the results file."""
    documents = [s for s in a.citations if s.release_id is not None]
    return {
        **asdict(q),
        "should_answer": q.answerable,
        "answer": a.text,
        "answerable": a.answerable,
        "consulted": [f.specialist for f in a.findings],
        "cited": [s.release_id for s in documents],
        "cited_ids": [s.id for s in a.citations],
        "cited_published": [s.published for s in documents],
        "sources": [{"id": s.id, "header": header(s), "text": s.text} for s in a.citations],
        "leaks": sum(s.published[:10] > q.as_of for s in documents)
        + sum(mentions(a.text, text) for text in q.forbidden),
        "has_expected": all(mentions(a.text, text) for text in q.contains),
        "tool_calls": [call for f in a.findings for call in f.tool_calls],
        "used": (used := used_sources(a)),
        "routed": routed(q, used),
        "facts": check_all(a.text, q.required) if a.answerable else [False] * len(q.required),
        "trace": trace(a),
        "latency_ms": a.latency_ms,
        "tokens_in": a.tokens_in,
        "tokens_out": a.tokens_out,
        "cost_usd": cost_usd(a.tokens_in, a.tokens_out, cfg.price_in, cfg.price_out),
    }


def header(s: Source) -> str:
    """What a reader of the citation list sees about a source besides its text."""
    page = f"page {s.page}" if s.page else ""
    return ", ".join(filter(None, [s.company, s.title, s.published[:10], page]))


def interval(hits: int, n: int) -> list[float] | None:
    """Wilson 95 % interval for a share: honest also when n is small or the share is near 1."""
    if not n:
        return None
    z = 1.96
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def summarise(records: list[dict]) -> dict:
    def share(part: list, whole: list) -> float | None:
        return round(len(part) / len(whole), 3) if whole else None

    def has_answer(r: dict) -> bool:
        return bool(r["gold"] or r["contains"] or r.get("expected") or r.get("required"))

    can = [r for r in records if has_answer(r)]
    cannot = [r for r in records if not has_answer(r)]
    with_gold = [r for r in records if r["gold"]]
    with_text = [r for r in records if r["contains"]]
    cited = [(c, r["gold"]) for r in with_gold for c in r["cited"]]
    summary = {
        "questions": len(records),
        "answered": share([r for r in can if r["answerable"]], can),
        "refused": share([r for r in cannot if not r["answerable"]], cannot),
        "routed": share([r for r in can if set(r["specialists"]) <= set(r["consulted"])], can),
        "cited_gold": share([r for r in with_gold if set(r["cited"]) & set(r["gold"])], with_gold),
        "citation_precision": share([c for c, gold in cited if c in gold], cited),
        "contains": share(
            [r for r in with_text if r["answerable"] and r["has_expected"]], with_text
        ),
        "leaks": sum(r["leaks"] for r in records),
        "routed_right": share(
            [r for r in records if r.get("routed")],
            [r for r in records if r.get("routed") is not None],
        ),
        "mean_latency_ms": round(sum(r["latency_ms"] for r in records) / len(records)),
        "median_latency_ms": sorted(r["latency_ms"] for r in records)[len(records) // 2],
        "mean_tool_calls": round(sum(len(r["tool_calls"]) for r in records) / len(records), 2),
        "total_cost_usd": round(sum(r["cost_usd"] for r in records), 4),
    }
    graded = [r for r in records if r.get("verdict") in ("correct", "partial", "wrong")]
    if any(r.get("verdict") == "pending" for r in records):
        summary["pending"] = sum(r.get("verdict") == "pending" for r in records)
    if graded:
        right = [r for r in graded if r["verdict"] == "correct"]
        checked = [r for r in records if "supported" in r]
        kinds = sorted({r.get("category") or r.get("kind") or "hand" for r in graded})
        summary |= {
            "graded": len(graded),
            "right": share(right, graded),
            "right_interval": interval(len(right), len(graded)),
            "partial": share([r for r in graded if r["verdict"] == "partial"], graded),
            "faithful": share([r for r in checked if r["supported"] == "all"], checked),
            "right_by_kind": {
                kind: [
                    sum(
                        r["verdict"] == "correct"
                        for r in graded
                        if (r.get("category") or r.get("kind") or "hand") == kind
                    ),
                    sum((r.get("category") or r.get("kind") or "hand") == kind for r in graded),
                ]
                for kind in kinds
            },
        }
    return summary


def saved(*paths: Path) -> dict[str, dict]:
    """The answers already on file by question, later files first in line.

    Failed questions are left out so that they are asked again. So is a last line cut short,
    which is what a run stopped in the middle of writing leaves behind.
    """
    kept: dict[str, dict] = {}
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in r:
                kept[r["id"]] = r
    return kept


class Journal:
    """Writes every finished answer to a file at once, so a stopped run loses nothing.

    The run's own result file is written when the last question is done. Until then the
    answers are here, one line each, and `--resume` reads them back.
    """

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        if path.exists() and not path.read_text(encoding="utf-8").endswith("\n"):
            # A line cut short must not swallow the answer written after it.
            with path.open("a", encoding="utf-8") as f:
                f.write("\n")

    def add(self, r: dict) -> dict:
        if "error" not in r:
            with self.lock, self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return r

    def after(self, call):
        """`call`, with its answer written down in the same thread that made it."""
        return lambda q: self.add(call(q))


def label(cfg: Settings, team: str) -> str:
    """The name of a run, as its results file carries it: 'multi', 'single', 'multi-press', ..."""
    name = cfg.architecture
    if team != "press+reports+insider":
        name += f"-{team}"
    if cfg.search_mode != "hybrid":
        name += f"-{cfg.search_mode}"
    return name


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--split", default="dev", choices=SPLITS)
    ap.add_argument("--architecture", choices=ARCHITECTURES, help="default: ARCHITECTURE")
    ap.add_argument("--specialists", help="comma-separated, default is the SPECIALISTS setting")
    ap.add_argument("--search-mode", help="bm25, dense or hybrid, with +rerank if wanted")
    ap.add_argument("--questions", type=Path, default=QUESTIONS, help="the question file")
    ap.add_argument("--only", nargs="+", help="ids of the questions to run")
    ap.add_argument("--kinds", nargs="+", help="only questions of these kinds, e.g. press trap")
    ap.add_argument("--sample", type=int, help="run this many questions, the same ones each time")
    ap.add_argument("--workers", type=int, default=4, help="questions answered at the same time")
    ap.add_argument(
        "--regrade",
        action="store_true",
        help="answer nothing: grade again the answers on file whose reference answer has "
        "changed in the question file, and drop the questions that have left it",
    )
    ap.add_argument("--no-judge", action="store_true", help="skip the judge model's grades")
    ap.add_argument("--min-right", type=float, help="fail unless the share right reaches this")
    ap.add_argument("--out", type=Path, help="results folder, by default the model's own")
    ap.add_argument("--repeat", type=int, default=1, help="answer every question this many times")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="keep the answers already on file and answer only the missing or failed questions",
    )
    args = ap.parse_args()

    cfg = dev_settings()
    args.out = args.out or results_dir(cfg)
    if args.specialists:
        cfg = replace(cfg, specialists=args.specialists)
    if args.architecture:
        cfg = replace(cfg, architecture=args.architecture)
    if args.search_mode:
        cfg = replace(cfg, search_mode=args.search_mode)
    assistant = build_assistant(cfg, load_retrievers(cfg))
    judge = None if args.no_judge else Judge(cfg)
    name = label(cfg, "+".join(assistant.specialists))

    questions = [q for q in load(args.split, args.questions) if not args.only or q.id in args.only]
    if args.kinds:
        questions = [q for q in questions if q.kind in args.kinds]
    if args.sample:
        questions = random.Random(0).sample(questions, min(args.sample, len(questions)))

    def run(q: Question) -> dict:
        try:
            r = record(q, patient(assistant.answer, q.question, q.as_of), cfg)
            if judge:
                r |= judge.grade(r)
        except Exception as err:  # noqa: BLE001
            # One failed question must not lose the run. `--resume` answers it again.
            print(f"{q.id}: ERROR {type(err).__name__}: {str(err)[:200]}", flush=True)
            return {"id": q.id, "error": f"{type(err).__name__}: {str(err)[:500]}"}
        outcome = "answered" if r["answerable"] else "refused"
        print(f"{q.id}: {outcome} {r.get('verdict', '')} citing {r['cited_ids']}", flush=True)
        return r

    def regrade(old: dict) -> dict:
        q = current[old["id"]]
        # The checks that need no model are redone from the question as it now stands.
        old = old | {
            "forbidden": q.forbidden,
            "contains": q.contains,
            "leaks": sum(day[:10] > q.as_of for day in old.get("cited_published", []))
            + sum(mentions(old["answer"], text) for text in q.forbidden),
            "has_expected": all(mentions(old["answer"], text) for text in q.contains),
        }
        same = old.get("required") == q.required and old["should_answer"] == q.answerable
        old = old | {
            "should_answer": q.answerable,
            "required": q.required,
            "routes": q.routes,
            "routed": routed(q, old.get("used", [])),
            "facts": check_all(old["answer"], q.required)
            if old["answerable"]
            else [False] * len(q.required),
        }
        if q.required or not q.answerable:
            # A grade by hand stands while the question it was given stays the same.
            if same and old.get("graded_by") == "hand":
                return old
            return old | judge.grade(old)
        if old["expected"] == q.expected and "verdict" in old:
            return old
        return old | {"expected": q.expected} | judge.grade(old | {"expected": q.expected})

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"answering with {cfg.llm_model}, results in {args.out}", flush=True)
    for k in range(1, args.repeat + 1):
        # Repeated runs measure how much the answers vary. Each gets its own file.
        stem = f"answers-{args.split}-{name}" + (f"-r{k}" if args.repeat > 1 else "")
        started = time.monotonic()
        with ThreadPoolExecutor(args.workers) as pool:
            if args.regrade:
                current = {q.id: q for q in questions}
                with (args.out / f"{stem}.jsonl").open(encoding="utf-8") as f:
                    old = [r for r in map(json.loads, f) if r["id"] in current]
                records = list(pool.map(regrade, old))
            else:
                path = args.out / f"{stem}.jsonl"
                part = args.out / f"{stem}.jsonl.part"
                if not args.resume:
                    part.unlink(missing_ok=True)
                kept = saved(path, part) if args.resume else {}
                journal = Journal(part)
                todo = [q for q in questions if q.id not in kept]
                fresh = {r["id"]: r for r in pool.map(journal.after(run), todo)}
                records = [kept.get(q.id) or fresh[q.id] for q in questions]
        failed = [r for r in records if "error" in r]
        if failed:
            print(f"{len(failed)} questions failed. Run again with --resume", flush=True)

        summary = {
            "split": args.split,
            "model": cfg.llm_model,
            "judge": judge.name if judge else None,
            "run": name,
            "minutes": round((time.monotonic() - started) / 60, 1),
            "failed": len(failed),
            **summarise([r for r in records if "error" not in r]),
        }
        with (args.out / f"{stem}.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (args.out / f"{stem}.json").write_text(json.dumps(summary, indent=2))
        (args.out / f"{stem}.jsonl.part").unlink(missing_ok=True)
        print(json.dumps(summary, indent=2))

    if args.min_right is not None and summary["leaks"]:
        sys.exit("point-in-time leak: an answer used something from after the question's date")
    if args.min_right is not None and (summary.get("right") or 0) < args.min_right:
        sys.exit(f"share right {summary.get('right')} is below the threshold {args.min_right}")


if __name__ == "__main__":
    main()
