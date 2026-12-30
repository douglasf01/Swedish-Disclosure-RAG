"""The part of the question audit that a model reads: batches out, results back.

`evals/audit.py` shows that a stored fact is in its source. It cannot show that the fact
answers the question as worded, or that a saved answer was graded right. For that, checker
models did two jobs, each without seeing what it was checking against:

    derive   answer a question from the data as of its date, with a quote for every fact.
             The checker sees the question and the date, not the stored facts, the gold
             releases or the category. Given: every holdout question, every dev question
             that some run got wrong, and a few dev questions every run got right (controls)
    grade    grade a saved answer against the data as of the date, not against the stored
             facts. Given: every answer that was graded by hand, some answers the rules
             graded correct (controls) and copies of such answers with the figure changed
             (planted errors, which a careful checker must call wrong)

    uv run python -m evals.audit_agents build --keys /somewhere/private/keys.json
    # run one checker per batch in results/audit/work, with the prompts in evals/audit-prompts
    uv run python -m evals.audit_agents build-rest --keys /somewhere/private/keys.json
    # derive batches for every question the first round left out, so that all are answered
    uv run python -m evals.audit_agents compare --keys /somewhere/private/keys.json

`build` gives every item an opaque key and writes which question it stands for to the keys
file, which the checkers must not be able to read. `compare` puts the results next to the
stored facts and grades and lists every difference, for a person to read against the source.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from .audit import Data, bare_figures
from .common import DEV_MODEL, QUESTIONS
from .facts import FIGURE, check_all, fold, plain_figures

RESULTS = Path(__file__).parent.parent / "results"
WORK = RESULTS / "audit" / "work"
RUNS = ["single", "multi", "single-hybrid+rerank", "multi-hybrid+rerank"]
GROUPS = ["insider", "reports", "press", "insider-mixed", "documents-mixed"]
BATCH = 25
CONTROLS = ["insider", "reports", "press", "insider+press", "insider+reports", "press+reports"]


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def answers() -> dict[str, dict[str, dict]]:
    """The dev answers the audit reads: the first run of each setup by the evaluations' model."""
    folder = RESULTS / DEV_MODEL
    return {run: {r["id"]: r for r in read(folder / f"answers-dev-{run}.jsonl")} for run in RUNS}


def group_of(q: dict, turn: int) -> str:
    """The batch group of a question. Refusal questions are spread, so no group gives them away."""
    category = q["category"]
    if category in ("insider", "reports", "press"):
        return category
    if category == "routing-trap":
        return "press"
    if category == "leak":
        return q.get("subtype") if q.get("subtype") in GROUPS else "reports"
    if category == "no-answer":
        return GROUPS[turn % len(GROUPS)]
    return "insider-mixed" if "insider" in category else "documents-mixed"


def chunks(items: list, size: int) -> list[list]:
    n = -(-len(items) // size)
    return [items[i::n] for i in range(n)] if n else []


def shifted(answer: str, fact: dict) -> str | None:
    """`answer` with the figure of `fact` raised by about a tenth, written the same way."""
    wanted = bare_figures(fact)
    text = plain_figures(answer)
    for m in FIGURE.finditer(text):
        whole = re.sub(r"[ \u00a0\u202f]", "", m.group(1))
        frac = m.group(2) or ""
        value = float(f"{whole}.{frac}" if frac else whole)
        if value not in wanted or value < 10:
            continue
        new = value * 1.13
        body = f"{new:,.{len(frac)}f}".replace(",", " ").replace(".", ",")
        if " " not in m.group(1) and "\u00a0" not in m.group(1):
            body = body.replace(" ", "")
        return text[: m.start()] + body + text[m.end() :]
    return None


def build(keys_path: Path, seed: int) -> None:
    rng = random.Random(seed)
    questions = read(QUESTIONS)
    by_id = {q["id"]: q for q in questions}
    runs = answers()
    dev = [q for q in questions if q["split"] == "dev"]
    missed = [q for q in dev if any(runs[r][q["id"]]["verdict"] != "correct" for r in RUNS)]
    clean = [q for q in dev if q not in missed]

    # derive: holdout, dev questions some run missed, and controls every run got right
    controls = []
    for category in CONTROLS:
        controls += rng.sample([q for q in clean if q["category"] == category], 2)
    picked = [q for q in questions if q["split"] == "holdout"] + missed + controls
    control_ids = {q["id"] for q in controls}
    grouped: dict[str, list[dict]] = defaultdict(list)
    turn = 0
    for q in picked:
        grouped[group_of(q, turn)].append(q)
        turn += q["category"] == "no-answer"
    keys: dict[str, dict] = {}
    numbers = list(range(1, len(picked) + 1))
    rng.shuffle(numbers)
    dates, batch = {}, 0
    for name in GROUPS:
        rng.shuffle(grouped[name])
        for part in chunks(grouped[name], BATCH):
            batch += 1
            rows = []
            for q in part:
                key = f"q{numbers.pop():03d}"
                keys[key] = {
                    "job": "derive",
                    "batch": batch,
                    "group": name,
                    "id": q["id"],
                    "control": q["id"] in control_ids,
                }
                dates[key] = q["as_of"]
                rows.append({"key": key, "question": q["question"], "as_of": q["as_of"]})
            write(WORK / f"derive-{batch}.jsonl", sorted(rows, key=lambda r: r["key"]))
            print(f"derive-{batch}: {len(rows)} questions ({name})")

    # grade: every hand-graded answer, controls the rules graded correct, and planted errors
    items: dict[str, list[dict]] = defaultdict(list)
    for run in RUNS:
        for qid, r in runs[run].items():
            if r["graded_by"] == "hand":
                items[qid].append({"run": run, "answer": r["answer"], "sources": r["sources"]})
    hand_questions = set(items)
    candidates = [
        q
        for q in clean
        if q["id"] not in control_ids
        and q["id"] not in hand_questions
        and len(q["required"]) == 1
        and q["required"][0].get("check") == "number"
    ]
    rng.shuffle(candidates)
    planted = 0
    for q in candidates:
        r = runs["single"][q["id"]]
        if r["graded_by"] != "rules" or r["verdict"] != "correct":
            continue
        changed = shifted(r["answer"], q["required"][0])
        if planted < 12 and changed and check_all(changed, q["required"]) == [False]:
            planted += 1
            row = {"run": "single", "answer": changed, "sources": r["sources"], "planted": True}
        elif planted >= 12:
            row = {"run": "single", "answer": r["answer"], "sources": r["sources"]}
        else:
            continue
        items[q["id"]].append(row | {"control": True})
        if len(items) == len(hand_questions) + 24:
            break
    order = sorted(items, key=lambda qid: (group_of(by_id[qid], 0), rng.random()))
    numbers = list(range(1, len(order) + 1))
    rng.shuffle(numbers)
    for batch, part in enumerate(chunks(order, 26), start=1):
        rows = []
        for qid in part:
            key = f"g{numbers.pop():03d}"
            q = by_id[qid]
            dates[key] = q["as_of"]
            given = []
            for letter, a in zip("abcd", items[qid], strict=False):
                keys[key + letter] = {
                    "job": "grade",
                    "batch": batch,
                    "id": qid,
                    "run": a["run"],
                    "control": a.get("control", False),
                    "planted": a.get("planted", False),
                    "answer": a["answer"] if a.get("planted") else "",
                }
                sources = [{k: s[k] for k in ("id", "header", "text")} for s in a["sources"]]
                given.append({"key": key + letter, "answer": a["answer"], "sources": sources})
            rows.append(
                {"key": key, "question": q["question"], "as_of": q["as_of"], "answers": given}
            )
        write(WORK / f"grade-{batch}.jsonl", sorted(rows, key=lambda r: r["key"]))
        print(
            f"grade-{batch}: {len(rows)} questions, {sum(len(r['answers']) for r in rows)} answers"
        )
    (WORK / "items.json").write_text(json.dumps(dates, indent=0))
    keys_path.parent.mkdir(parents=True, exist_ok=True)
    keys_path.write_text(json.dumps(keys, ensure_ascii=False, indent=1))
    print(f"{len(keys)} keys written to {keys_path}")


def build_rest(keys_path: Path, seed: int) -> None:
    """Derive batches for every question that no checker has answered yet."""
    rng = random.Random(seed + 1)
    keys = json.loads(keys_path.read_text())
    dates = json.loads((WORK / "items.json").read_text())
    done = {k["id"] for k in keys.values() if k["job"] == "derive"}
    grouped: dict[str, list[dict]] = defaultdict(list)
    turn = 0
    for q in read(QUESTIONS):
        if q["id"] not in done:
            grouped[group_of(q, turn)].append(q)
            turn += q["category"] == "no-answer"
    total = sum(len(part) for part in grouped.values())
    first = max(int(k[1:]) for k in keys if k.startswith("q")) + 1
    numbers = list(range(first, first + total))
    rng.shuffle(numbers)
    batch = max(k["batch"] for k in keys.values() if k["job"] == "derive")
    for name in GROUPS:
        rng.shuffle(grouped[name])
        for part in chunks(grouped[name], BATCH):
            batch += 1
            rows = []
            for q in part:
                key = f"q{numbers.pop():03d}"
                keys[key] = {
                    "job": "derive",
                    "batch": batch,
                    "group": name,
                    "id": q["id"],
                    "control": False,
                }
                dates[key] = q["as_of"]
                rows.append({"key": key, "question": q["question"], "as_of": q["as_of"]})
            write(WORK / f"derive-{batch}.jsonl", sorted(rows, key=lambda r: r["key"]))
            print(f"derive-{batch}: {len(rows)} questions ({name})")
    (WORK / "items.json").write_text(json.dumps(dates, indent=0))
    keys_path.write_text(json.dumps(keys, ensure_ascii=False, indent=1))
    print(f"{total} more questions, {len(keys)} keys in {keys_path}")


def squeeze(text: str) -> str:
    """Folded, without the line marks of the lookup tool and without spacing."""
    return re.sub(r"[\s⏎…]+", "", fold(text))


def quote_found(data: Data, evidence: dict) -> bool | None:
    """Whether a quote is in the release it names, or in a report attached to it."""
    quote, rid = evidence.get("quote") or "", evidence.get("release_id")
    if not quote or not rid:
        return None
    release = data.release(int(rid))
    if release is None:
        return False
    text = "\n".join([release["headline"], release["text"] or "", *data.reports(int(rid))])
    return squeeze(quote) in squeeze(text)


def compare(keys_path: Path) -> None:
    keys = json.loads(keys_path.read_text())
    by_id = {q["id"]: q for q in read(QUESTIONS)}
    runs = answers()
    data = Data()
    out = RESULTS / "audit"

    derived, review = [], 0
    for path in sorted(WORK.glob("derive-*.out.jsonl")):
        for r in read(path):
            k = keys[r["key"]]
            q = by_id[k["id"]]
            said = " ".join(
                [
                    r.get("answer", ""),
                    *(e.get("claim", "") for e in r.get("evidence", [])),
                    *(
                        json.dumps(e.get("rows", ""), ensure_ascii=False)
                        for e in r.get("evidence", [])
                    ),
                ]
            )
            facts = check_all(said, q.get("required", []))
            quotes = [quote_found(data, e) for e in r.get("evidence", [])]
            cited = {int(e["release_id"]) for e in r.get("evidence", []) if e.get("release_id")}
            should = bool(q.get("required") or q.get("gold"))
            differs = []
            if should != bool(r.get("answerable")):
                differs.append("answerable")
            if should and any(f is False for f in facts):
                differs.append("facts")
            if should and any(f is None for f in facts):
                differs.append("judge-fact")
            if any(found is False for found in quotes):
                differs.append("quote-not-found")
            if r.get("alternatives"):
                differs.append("alternative")
            if q.get("gold") and r.get("answerable") and not cited & set(q["gold"]):
                differs.append("other-release")
            if any(text and fold(text) in fold(said) for text in q.get("forbidden", [])):
                differs.append("forbidden")
            review += bool(differs)
            derived.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "split": q["split"],
                    "control": k["control"],
                    "batch": k["batch"],
                    "differs": differs,
                    "stored": [f["fact"] for f in q.get("required", [])],
                    "gold": q.get("gold", []),
                    "facts_found": facts,
                    "quotes_found": quotes,
                    "checker": {x: r.get(x) for x in r if x != "key"},
                }
            )
    write(out / "derive.jsonl", derived)
    print(f"derive: {len(derived)} questions, {review} to read")

    graded, caught, planted, differ = [], 0, 0, 0
    for path in sorted(WORK.glob("grade-*.out.jsonl")):
        for r in read(path):
            k = keys[r["key"]]
            stored = runs[k["run"]][k["id"]]
            expected = "wrong" if k["planted"] else stored["verdict"]
            planted += k["planted"]
            caught += k["planted"] and r.get("verdict") == "wrong"
            same = r.get("verdict") == expected
            differ += not same and not k["planted"]
            graded.append(
                {
                    "id": k["id"],
                    "run": k["run"],
                    "kind": "planted" if k["planted"] else "control" if k["control"] else "hand",
                    "batch": k["batch"],
                    "stored": expected,
                    "stored_reason": "" if k["planted"] else stored.get("reason", ""),
                    "same": same,
                    "quotes_found": [quote_found(data, e) for e in r.get("evidence", [])],
                    "checker": {x: r.get(x) for x in r if x != "key"},
                }
            )
    write(out / "grades-check.jsonl", graded)
    print(f"grade: {len(graded)} answers, {differ} differ from the stored grade")
    print(f"planted errors caught: {caught} of {planted}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("action", choices=["build", "build-rest", "compare"])
    ap.add_argument("--keys", type=Path, required=True, help="where the key file is kept")
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()
    if args.action == "build":
        build(args.keys, args.seed)
    elif args.action == "build-rest":
        build_rest(args.keys, args.seed)
    else:
        compare(args.keys)


if __name__ == "__main__":
    main()
