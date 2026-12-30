"""How far the judge model can be trusted: its grades against grades that are known.

The simulated-user tests produce more answers than anyone can grade by hand, so a judge
model grades them. This measures that judge first, on saved answers whose grade is known:

    hand      the answers that were graded by hand, since the rules could not settle them
              or the second look doubted them: a yes or no, a half-right answer, a refusal
              that says what is missing, two figures for one thing
    planted   answers the rules graded correct, copied with one figure raised by a tenth
              (from the audit, results/audit/keys.json). Every one is wrong
    control   the same answers untouched. Every one is correct
    rules     a sample of other answers the rules graded correct

The rules' findings are hidden, so the grade is the model's alone, which is how the
simulated-user tests use it.

    uv run python -m evals.judge_check                # costs tokens: one call per answer
    uv run python -m evals.judge_check --sample 300   # a larger sample of rule grades

Writes judge-check.jsonl to the results folder, one line per answer with both grades and
the judge's reason, and judge-check.json with the counts.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .common import dev_settings, results_dir
from .judge import Judge

VERDICTS = ("correct", "partial", "wrong")
SETS = ("hand", "planted", "control", "rules")


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cases(results: Path, keys: Path, sample: int, split: str = "dev") -> list[dict]:
    """Every answer to judge: {"set", "key", "known", "record"}."""
    runs = {
        path.stem: {r["id"]: r for r in rows(path)}
        for path in sorted(results.glob(f"answers-{split}-*.jsonl"))
    }
    out = [
        {
            "set": "hand",
            "key": f"{stem}#{r['id']}",
            "known": r["verdict"],
            "record": r | {"facts": None},
        }
        for stem, answers in runs.items()
        for r in answers.values()
        if r.get("graded_by") == "hand"
    ]
    used = set()
    for item in json.loads(keys.read_text(encoding="utf-8")).values():
        if item.get("job") != "grade" or not item.get("control"):
            continue
        stem = f"answers-{split}-{item['run']}"
        saved = runs.get(stem, {}).get(item["id"])
        if saved is None or saved.get("graded_by") != "rules":
            continue
        used.add((stem, item["id"]))
        planted = item["planted"]
        out.append(
            {
                "set": "planted" if planted else "control",
                "key": f"{stem}#{item['id']}",
                "known": "wrong" if planted else "correct",
                # The audit kept its own copy of a planted answer, with the raised figure.
                "record": saved | {"answer": item["answer"] or saved["answer"], "facts": None},
            }
        )
    rest = [
        (stem, r)
        for stem, answers in runs.items()
        for r in answers.values()
        if r.get("graded_by") == "rules"
        and r["should_answer"]
        and r["answerable"]
        and r["verdict"] == "correct"
        and (stem, r["id"]) not in used
    ]
    for stem, r in random.Random(0).sample(rest, min(sample, len(rest))):
        out.append(
            {
                "set": "rules",
                "key": f"{stem}#{r['id']}",
                "known": "correct",
                "record": r | {"facts": None},
            }
        )
    return out


def summary(graded: list[dict]) -> dict:
    """Per set: how many answers, how many the judge graded as known, and the pairs that differ."""
    out = {}
    for name in SETS:
        part = [g for g in graded if g["set"] == name]
        if not part:
            continue
        pairs = Counter((g["known"], g["judge"]) for g in part)
        out[name] = {
            "answers": len(part),
            "agree": sum(n for (known, judge), n in pairs.items() if known == judge),
            "differ": {
                f"{known} -> {judge}": n
                for (known, judge), n in sorted(pairs.items())
                if known != judge
            },
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dir", type=Path, help="results folder, by default the model's own")
    ap.add_argument("--keys", type=Path, default=Path("results/audit/keys.json"))
    ap.add_argument("--sample", type=int, default=150, help="rule-graded answers to judge")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    cfg = dev_settings()
    args.dir = args.dir or results_dir(cfg)
    judge = Judge(cfg, faithfulness=False)
    if judge.manual:
        raise SystemExit("JUDGE_PROVIDER=manual calls no model, so there is nothing to check")
    todo = cases(args.dir, args.keys, args.sample)

    def grade(case: dict) -> dict:
        reply = judge.grade(case["record"])
        r = case["record"]
        return {
            "set": case["set"],
            "key": case["key"],
            "known": case["known"],
            "judge": reply["verdict"],
            "judge_reason": reply.get("reason", ""),
            "known_reason": r.get("reason", "") if case["set"] == "hand" else "",
            "question": r["question"],
            "required": [f["fact"] for f in r.get("required", [])],
            "answer": r["answer"],
        }

    with ThreadPoolExecutor(args.workers) as pool:
        graded = list(pool.map(grade, todo))

    with (args.dir / "judge-check.jsonl").open("w", encoding="utf-8") as f:
        for g in graded:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    result = {"judge": judge.name, **summary(graded)}
    (args.dir / "judge-check.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
