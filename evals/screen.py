"""A second look at the answers the rules graded correct.

The rules in evals/facts.py look for each required figure, date or name anywhere in the
answer. An answer that mentions the figure and settles on another one passes them: one
that gives two totals, or one that lists a series of values with the right one among them.
A model that writes its working into the answer does that often.

Here a judge model reads every answer that was graded correct against required facts,
without the rules' findings. What it does not call correct is set back to "pending", with
the judge's reason in `flag`, and is then graded by hand like any other pending answer
(evals/pending.py). The judge only raises the question. It sets no verdict.

    uv run python -m evals.screen                       # the evaluation model's own folder
    uv run python -m evals.screen --dir results/claude-haiku-5-5/repeat
    uv run python -m evals.pending export --dir results/claude-haiku-5-5 --out pending.jsonl

An answer is screened once: its line keeps the judge's name in `screened`. Costs one model
call per answer. How well the judge finds such answers is measured in evals/judge_check.py.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .common import DEV_MODEL, dev_settings, results_dir
from .judge import Judge
from .pending import records, save

# The model that screens, per provider of the answers. A small model is enough to see two
# figures for one thing, and it reads every answer the rules passed, so it has to be cheap.
SCREENS = {"anthropic": DEV_MODEL, "anthropic-vertex": DEV_MODEL}


def due(r: dict) -> bool:
    """Whether an answer is to be screened: graded correct against required facts, not yet seen."""
    return bool(
        "error" not in r
        and r.get("verdict") == "correct"
        and r.get("required")
        and r["should_answer"]
        and r["answerable"]
        and not r.get("screened")
    )


def look(r: dict, judge: Judge) -> None:
    """Screen one answer in place. A doubt sets it to pending, for grading by hand."""
    reply = judge.grade(r | {"facts": None})
    r["screened"] = judge.name
    if reply["verdict"] != "correct":
        r |= {
            "verdict": "pending",
            "graded_by": "pending",
            "reason": "",
            "flag": reply.get("reason", ""),
        }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dir", type=Path, help="results folder, by default the model's own")
    ap.add_argument("--model", help="the judge model that screens")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cfg = dev_settings()
    args.dir = args.dir or results_dir(cfg)
    judge = Judge(cfg, faithfulness=False, model=args.model or SCREENS.get(cfg.llm_provider))
    if judge.manual:
        raise SystemExit("the screen needs a judge model: unset JUDGE_PROVIDER=manual")
    for path in sorted(args.dir.glob("answers-*.jsonl")):
        rows = records(path)
        todo = [r for r in rows if due(r)]
        if not todo:
            continue
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(lambda r: look(r, judge), todo))
        save(path, rows)
        doubted = sum(r["verdict"] == "pending" for r in todo)
        print(f"{path.name}: {len(todo)} screened, {doubted} set to pending", flush=True)


if __name__ == "__main__":
    main()
