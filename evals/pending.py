"""Grading by hand: the answers the rules could not settle, out to one file and back.

With JUDGE_PROVIDER=manual the answer evaluation marks such answers "pending". So does
evals/screen.py for an answer the rules passed and a judge model questions: its reason is
in the export's `flag`.

    uv run python -m evals.pending export --dir results --out pending.jsonl
    # write one line per answer to grades.jsonl:
    # {"key": "...", "verdict": "correct" | "partial" | "wrong", "reason": "..."}
    uv run python -m evals.pending apply grades.jsonl --dir results

`key` is "<results file stem>#<question id>", as the export writes it. Applying rewrites each
results file and its summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .answers import summarise


def records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save(path: Path, rows: list[dict]) -> None:
    """Write a results file back, and count its summary again."""
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary_path = path.with_suffix(".json")
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    keep = {k: summary[k] for k in ("split", "model", "judge", "run", "minutes") if k in summary}
    summary_path.write_text(json.dumps(keep | summarise(rows), indent=2))


def export(directory: Path, out: Path) -> int:
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for path in sorted(directory.glob("answers-*.jsonl")):
            for r in records(path):
                if r.get("verdict") != "pending":
                    continue
                item = {
                    "key": f"{path.stem}#{r['id']}",
                    "question": r["question"],
                    "as_of": r["as_of"],
                    "required": [f["fact"] for f in r.get("required", [])],
                    "found_by_rules": r.get("facts"),
                    "expected": r.get("expected", ""),
                    "flag": r.get("flag", ""),
                    "answer": r["answer"],
                }
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                n += 1
    return n


def apply(grades_file: Path, directory: Path) -> int:
    grades = {g["key"]: g for g in records(grades_file)}
    changed = 0
    for path in sorted(directory.glob("answers-*.jsonl")):
        rows = records(path)
        touched = False
        for r in rows:
            g = grades.get(f"{path.stem}#{r['id']}")
            if g and r.get("verdict") == "pending":
                r |= {"verdict": g["verdict"], "reason": g.get("reason", ""), "graded_by": "hand"}
                touched = True
                changed += 1
        if touched:
            save(path, rows)
    return changed


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("action", choices=["export", "apply"])
    ap.add_argument("grades", nargs="?", type=Path, help="for apply: the grades file")
    ap.add_argument("--dir", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("pending.jsonl"))
    args = ap.parse_args()
    if args.action == "export":
        print(f"{export(args.dir, args.out)} answers to grade, written to {args.out}")
    else:
        print(f"{apply(args.grades, args.dir)} grades applied")


if __name__ == "__main__":
    main()
