"""Checks the question set against the data it was written from, without a model.

The questions and their facts were written by a model, so a fact can be wrong. This script
looks every stored fact up where the question says it is:

    data          the files have the hashes in evals/snapshot.txt
    dates         every gold release was published on or before `as_of`, every trap after it
    sql           the stored query runs, on the trades published up to `as_of` as the
                  assistant sees them
    facts         each required number, date and name is in a gold release, in a report
                  attached to one, or in the result of the stored query
    leaks         each forbidden string is in a trap release, or in the trades published
                  after `as_of`, and not in what was published before
    shape         an answerable question names a source, a refusal question names none

    uv run python -m evals.audit                      # prints a summary
    uv run python -m evals.audit --out results/audit/script-check.jsonl

A number counts as found "exact" when a figure in the source equals it at the precision the
fact is written with, with or without its unit, and as "rounded" when it only agrees under
the looser rule that grades answers (evals/facts.py). The script cannot tell whether a figure that is in the document
answers the question as it is worded, whether another release says otherwise, or whether a
refusal question truly has no source. Those were read by a model and then by hand, see the
README.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from pathlib import Path

from disclosures.agents.base import day_end
from disclosures.store import TRADES_TABLE

from .common import QUESTIONS, mentions
from .facts import FIGURE, SCALES, agree, figures, fold, found, plain_figures

ROOT = Path(__file__).parent.parent
DB = ROOT / "data" / "releases.db"
SNAPSHOT = Path(__file__).parent / "snapshot.txt"
NO_CUTOFF = "9999-12-31T23:59:59Z"
PUBLISHED_FILTER = re.compile(
    r"\s+and\s+substr\(published,\s*1,\s*10\)\s*<=\s*'[\d-]+'", re.IGNORECASE
)


def snapshot_problems() -> list[str]:
    """The data files whose hash differs from the one the questions were written against."""
    out = []
    for line in SNAPSHOT.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        path = ROOT / name
        if not path.exists():
            out.append(f"{name} is missing")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            out.append(f"{name} has changed")
    return out


class Data:
    """The releases, their attached reports and the trade table, read-only."""

    def __init__(self, db: Path = DB) -> None:
        self.con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)

    def release(self, rid: int) -> dict | None:
        row = self.con.execute(
            "select company, headline, published, text from releases where id = ?", (rid,)
        ).fetchone()
        if not row:
            return None
        return dict(zip(("company", "headline", "published", "text"), row, strict=True))

    def reports(self, rid: int) -> list[str]:
        rows = self.con.execute("select text from reports where release_id = ?", (rid,))
        return [r[0] or "" for r in rows]

    def earlier_text(self, company: str, as_of: str) -> str:
        """Everything the company published up to the end of `as_of`, releases and reports."""
        until = day_end(as_of)
        parts = []
        for table in ("releases", "reports"):
            rows = self.con.execute(
                f"select headline, text from {table} where company = ? and published <= ?",
                (company, until),
            )
            parts += [f"{h}\n{t or ''}" for h, t in rows]
        return "\n".join(parts)

    def trades(self, sql: str, until: str | None) -> list[tuple]:
        """The stored query on the trades published up to `until`, as the assistant sees them."""
        scoped = (
            f"with {TRADES_TABLE} as (select * from main.{TRADES_TABLE} where published <= ?) {sql}"
        )
        return self.con.execute(scoped, (until or NO_CUTOFF,)).fetchall()


def written_step(fact: dict) -> float:
    """The precision a number fact is written with: 0.1e6 for "14,9 MEUR", 1 for "1 285 500".

    Trailing zeros count as digits here, unlike in the rule that grades answers. 0 when the
    fact does not write its own value.
    """
    text = plain_figures(fact["fact"])
    value = fact.get("value")
    best = 0.0
    for m in FIGURE.finditer(text):
        whole = re.sub(r"[ \u00a0\u202f]", "", m.group(1))
        frac = m.group(2) or ""
        number = float(f"{whole}.{frac}" if frac else whole)
        step = 10.0 ** -len(frac)
        after = fold(text[m.end() : m.end() + 40])
        scales = [1.0, 1e-2]  # a share written as "11 procent" may be stored as 0.11
        scales += [size for pattern, size in SCALES if re.match(rf"\s*(?:{pattern})\b", after)]
        if re.match(r"[mb]n?\b", text[m.end() : m.end() + 3].lower()):
            scales.append(1e9 if text[m.end()].lower() == "b" else 1e6)
        for scale in scales:
            if value is None or abs(abs(number) * scale - abs(float(value))) <= 1e-9 * abs(
                float(value) or 1
            ):
                best = max(best, step * scale)
    return best


def bare_figures(fact: dict) -> set[float]:
    """The figures of a number fact as written, without the unit: {6037.0} for "6 037 MSEK".

    Reports write the unit before the figure ("MSEK 6 037") or once in a table header, so
    the figure in the document carries no unit of its own.
    """
    out = set()
    for m in FIGURE.finditer(plain_figures(fact["fact"])):
        whole = re.sub(r"[ \u00a0\u202f]", "", m.group(1))
        out.add(float(f"{whole}.{m.group(2)}" if m.group(2) else whole))
    return out


def number_match(candidates: list[tuple[float, float]], fact: dict) -> str | None:
    """Whether a number fact is among the figures of one source: "exact", "rounded" or None."""
    written = figures(fact["fact"])
    value = fact.get("value")
    if value is None:
        if not written:
            return None
        value, loose = max(written)
    else:
        loose = max((st for v, st in written if agree((v, st), (float(value), 0.0))), default=0.0)
    value = abs(float(value))
    strict = written_step(fact)
    hit = None
    for x, sx in candidates:
        x = abs(x)
        if abs(x - value) <= strict / 2 + 1e-9 * max(value, 1.0):
            return "exact"
        if agree((x, sx), (value, loose)) or agree((x, sx), (value, 0.0)):
            hit = "rounded"
    return hit


def fact_in_text(text: str, fact: dict) -> str | None:
    check = fact.get("check", "text")
    if check == "judge":
        return None
    if check == "number":
        candidates = figures(text)
        how = number_match(candidates, fact)
        if how != "exact" and bare_figures(fact) & {x for x, _ in candidates}:
            return "exact"
        return how
    return "exact" if found(text, fact) else None


def fact_in_rows(rows: list[tuple], fact: dict) -> str | None:
    check = fact.get("check", "text")
    if check == "judge":
        return None
    if check == "number":
        cells = [(float(c), 0.0) for row in rows for c in row if isinstance(c, (int, float))]
        return number_match(cells, fact)
    text = "\n".join(" ".join(str(c) for c in row if c is not None) for row in rows)
    return "exact" if found(text, fact) else None


def audit(q: dict, data: Data) -> dict:
    """One question: where each fact was found, and what looks wrong."""
    issues: list[dict] = []

    def issue(kind: str, detail: str) -> None:
        issues.append({"kind": kind, "detail": detail})

    as_of = q["as_of"]
    press, reports = [], []
    for rid in q.get("gold", []):
        release = data.release(rid)
        if release is None:
            issue("gold-missing", f"release {rid} is not in the data")
            continue
        if release["published"][:10] > as_of:
            issue("gold-after-as-of", f"release {rid} published {release['published'][:10]}")
        press.append(f"{release['headline']}\n{release['text'] or ''}")
        reports += data.reports(rid)

    rows, later = [], []
    sql = q.get("sql", "")
    if sql:
        try:
            rows = data.trades(sql, day_end(as_of))
            later = data.trades(PUBLISHED_FILTER.sub("", sql), None)
        except sqlite3.Error as err:
            issue("sql-error", str(err))

    sources = {"press": "\n".join(press), "reports": "\n".join(reports)}
    facts = []
    for fact in q.get("required", []):
        where = {name: fact_in_text(text, fact) for name, text in sources.items() if text}
        if sql:
            where["insider"] = fact_in_rows(rows, fact)
        where = {name: how for name, how in where.items() if how}
        facts.append({"fact": fact["fact"], "check": fact.get("check", "text"), "where": where})
        if fact.get("check") == "judge":
            continue
        if not where:
            if sql and fact_in_rows(later, fact):
                issue("fact-needs-later-trades", f"{fact['fact']!r} only with trades after as_of")
            else:
                issue("fact-missing", f"{fact['fact']!r} is in no gold document or query result")
        elif "exact" not in where.values():
            issue("fact-rounded-only", f"{fact['fact']!r} only agrees after rounding")

    if sql and q.get("subtype") == "none-found":
        cells = [c for row in rows for c in row if c not in (None, 0, 0.0)]
        if cells:
            issue("none-found-has-rows", f"the query returns {rows[:3]}")

    for rid in q.get("trap", []):
        release = data.release(rid)
        if release is None:
            issue("trap-missing", f"release {rid} is not in the data")
        elif release["published"][:10] <= as_of:
            issue("trap-not-after-as-of", f"release {rid} published {release['published'][:10]}")

    trap_text, earlier = "", ""
    for rid in q.get("trap", []):
        release = data.release(rid)
        if release:
            trap_text += "\n".join([release["headline"], release["text"] or "", *data.reports(rid)])
            earlier += data.earlier_text(release["company"], as_of)
    for text in q.get("forbidden", []):
        as_fact = {"fact": text, "check": "number"}
        if q.get("trap"):
            if not (
                mentions(trap_text, text)
                or (figures(text) and number_match(figures(trap_text), as_fact))
            ):
                issue("forbidden-not-in-trap", f"{text!r} is not in the trap release")
            if mentions(earlier, text):
                issue("forbidden-seen-earlier", f"{text!r} is also in an earlier document")
        elif sql and figures(text):
            if not fact_in_rows(later, as_fact):
                issue("forbidden-not-in-trades", f"{text!r} is not what the later trades give")
            if fact_in_rows(rows, as_fact):
                issue("forbidden-seen-earlier", f"{text!r} is already in the trades at as_of")

    answerable = bool(q.get("required") or q.get("gold"))
    if answerable and not (q.get("gold") or sql):
        issue("no-source", "required facts, but no gold release and no query")
    if q["category"] in ("no-answer", "leak") and (q.get("required") or q.get("gold")):
        issue("refusal-with-answer", "a refusal question that stores an answer")
    if q["category"] == "leak" and not q.get("forbidden"):
        issue("leak-without-forbidden", "no forbidden string to catch a leak with")

    return {
        "id": q["id"],
        "category": q["category"],
        "split": q["split"],
        "facts": facts,
        "rows": [list(r) for r in rows[:10]],
        "issues": issues,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--questions", type=Path, default=QUESTIONS)
    ap.add_argument("--out", type=Path, help="write one line per question to this file")
    args = ap.parse_args()

    for problem in snapshot_problems():
        print(f"data: {problem}")
    data = Data()
    with args.questions.open(encoding="utf-8") as f:
        results = [audit(json.loads(line), data) for line in f if line.strip()]
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    facts = [fact for r in results for fact in r["facts"]]
    checked = [fact for fact in facts if fact["check"] != "judge"]
    exact = sum("exact" in fact["where"].values() for fact in checked)
    print(f"{len(results)} questions, {len(facts)} facts, {len(checked)} checked by rule")
    print(f"{exact} found at the written precision, {len(checked) - exact} not")
    flagged = [r for r in results if r["issues"]]
    print(f"{len(flagged)} questions with something to look at:")
    for r in flagged:
        for i in r["issues"]:
            print(f"  {r['id']:28} {r['split']:8} {i['kind']:24} {i['detail']}")


if __name__ == "__main__":
    main()
