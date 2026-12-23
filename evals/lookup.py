"""Looks things up in the data as of a date, for checking a question by hand or by a model.

Every command takes `--as-of YYYY-MM-DD` and shows only what was published up to the end of
that day, which is what the assistant sees when it is asked on that date.

    uv run python -m evals.lookup --as-of 2026-11-12 companies saab
    uv run python -m evals.lookup --as-of 2026-11-12 list "Saab AB" --since 2026-10-01
    uv run python -m evals.lookup --as-of 2026-11-12 find "orderingång" --company "Saab AB"
    uv run python -m evals.lookup --as-of 2026-11-12 show 1472090 --grep "Orderingång"
    uv run python -m evals.lookup --as-of 2026-11-12 schema
    uv run python -m evals.lookup --as-of 2026-11-12 sql "select count(*) from trades"

    companies NAME      company names in the releases and issuers in the trade table that
                        hold NAME
    list COMPANY        the company's releases, newest first: id, date, category, headline,
                        and "+report" when a report is attached
    find PATTERN        passages that match a regular expression (case ignored), in release
                        texts and attached reports, optionally for one company
    show ID             a release: its text, or with --grep the passages that match, from the
                        release and its attached reports
    schema              the columns of the trade table
    sql SELECT          one SELECT on the table `trades`

With `--item KEY --items FILE` the date is read from FILE (a JSON object of key to date)
instead of `--as-of`, and with `--log FILE` every call is appended to FILE. The audit of the
question set used both, so that a checker could not look past a question's date and its
searches were on record.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

from disclosures.agents.base import day_end
from disclosures.cloud.warehouse import QueryError, SqliteWarehouse

DB = Path(__file__).parent.parent / "data" / "releases.db"
SHOW_CHARS = 4000


def connect() -> sqlite3.Connection:
    return sqlite3.connect(f"file:{DB}?mode=ro", uri=True)


def passages(text: str, pattern: re.Pattern, context: int, limit: int) -> list[str]:
    """The text around each match, overlapping matches merged."""
    out, end = [], -1
    for m in pattern.finditer(text):
        if m.start() < end:
            continue
        start, end = max(0, m.start() - context), min(len(text), m.end() + context)
        out.append(text[start:end].replace("\n", " ⏎ "))
        if len(out) == limit:
            break
    return out


def companies(con: sqlite3.Connection, until: str, name: str) -> list[str]:
    like = f"%{name.lower()}%"
    out = ["In the releases:"]
    rows = con.execute(
        "select company, count(*) from releases where lower(company) like ? and published <= ? "
        "group by company order by company limit 40",
        (like, until),
    )
    out += [f"  {company}  ({n} releases)" for company, n in rows]
    out.append("In the trade table (issuer):")
    rows = con.execute(
        "select issuer, count(*) from insider_trades where lower(issuer) like ? "
        "and published <= ? group by issuer order by issuer limit 40",
        (like, until),
    )
    out += [f"  {issuer}  ({n} trades)" for issuer, n in rows]
    return out


def listing(con: sqlite3.Connection, until: str, company: str, since: str, limit: int) -> list[str]:
    rows = con.execute(
        "select r.id, r.published, r.category, r.headline, "
        "(select count(*) from reports p where p.release_id = r.id) "
        "from releases r where lower(r.company) like ? and r.published <= ? and r.published >= ? "
        "order by r.published desc limit ?",
        (f"%{company.lower()}%", until, since, limit + 1),
    ).fetchall()
    out = [
        f"{rid}  {published[:10]}  [{category}]  {headline}{'  +report' if n else ''}"
        for rid, published, category, headline, n in rows[:limit]
    ]
    if len(rows) > limit:
        out.append(f"(more than {limit}, narrow with --since or raise --limit)")
    return out or ["no releases"]


def find(
    con: sqlite3.Connection, until: str, pattern: str, company: str, where: str, limit: int
) -> list[str]:
    rx = re.compile(pattern, re.IGNORECASE)
    like = f"%{company.lower()}%"
    out, docs = [], 0
    tables = {"press": ["releases"], "reports": ["reports"], "all": ["releases", "reports"]}
    for table in tables[where]:
        key = "id" if table == "releases" else "release_id"
        rows = con.execute(
            f"select {key}, published, company, headline, text from {table} "
            "where lower(company) like ? and published <= ? order by published desc",
            (like, until),
        )
        for rid, published, name, headline, text in rows:
            hits = passages(f"{headline}\n{text or ''}", rx, 140, 2)
            if not hits:
                continue
            docs += 1
            if docs > limit:
                continue
            kind = "release" if table == "releases" else "report"
            out.append(f"{rid}  {published[:10]}  {name}  ({kind})  {headline[:90]}")
            out += [f"    …{h}…" for h in hits]
    if docs > limit:
        out.append(f"({docs} documents match, {limit} shown: narrow the pattern or the company)")
    return out or ["no match"]


def show(con: sqlite3.Connection, until: str, rid: int, grep: str, context: int) -> list[str]:
    row = con.execute(
        "select company, headline, category, published, text from releases "
        "where id = ? and published <= ?",
        (rid, until),
    ).fetchone()
    if not row:
        return [f"no release {rid} published by that date"]
    company, headline, category, published, text = row
    reports = con.execute(
        "select file_name, text from reports where release_id = ? and published <= ?",
        (rid, until),
    ).fetchall()
    sizes = ", ".join(f"{name} ({len(t or '')} characters)" for name, t in reports) or "none"
    out = [f"{rid}  {published}  {company}  [{category}]", headline, f"Attached reports: {sizes}"]
    if grep:
        rx = re.compile(grep, re.IGNORECASE)
        for label, body in [
            ("release", text or ""),
            *((f"report {n}", t or "") for n, t in reports),
        ]:
            for hit in passages(body, rx, context, 8):
                out.append(f"[{label}] …{hit}…")
        if len(out) == 3:
            out.append("no match")
    else:
        body = text or ""
        out.append(body[:SHOW_CHARS])
        if len(body) > SHOW_CHARS:
            out.append(f"(cut at {SHOW_CHARS} of {len(body)} characters, use --grep)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--as-of", help="YYYY-MM-DD")
    ap.add_argument("--item", help="read the date for this key from --items")
    ap.add_argument("--items", type=Path)
    ap.add_argument("--log", type=Path)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("companies")
    p.add_argument("name")
    p = sub.add_parser("list")
    p.add_argument("company")
    p.add_argument("--since", default="0000")
    p.add_argument("--limit", type=int, default=60)
    p = sub.add_parser("find")
    p.add_argument("pattern")
    p.add_argument("--company", default="")
    p.add_argument("--in", dest="where", choices=["press", "reports", "all"], default="all")
    p.add_argument("--limit", type=int, default=12)
    p = sub.add_parser("show")
    p.add_argument("id", type=int)
    p.add_argument("--grep", default="")
    p.add_argument("--context", type=int, default=200)
    sub.add_parser("schema")
    p = sub.add_parser("sql")
    p.add_argument("select")
    args = ap.parse_args()

    as_of = args.as_of
    if args.item:
        as_of = json.loads(args.items.read_text())[args.item]
    if not as_of or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", as_of):
        sys.exit("give --as-of YYYY-MM-DD, or --item with --items")
    until = day_end(as_of)
    if args.log:
        call = {"at": time.strftime("%H:%M:%S"), "item": args.item, "as_of": as_of}
        call |= {k: v for k, v in vars(args).items() if k not in ("log", "items", "item", "as_of")}
        with args.log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(call, ensure_ascii=False, default=str) + "\n")

    con = connect()
    try:
        if args.command == "companies":
            lines = companies(con, until, args.name)
        elif args.command == "list":
            lines = listing(con, until, args.company, args.since, args.limit)
        elif args.command == "find":
            lines = find(con, until, args.pattern, args.company, args.where, args.limit)
        elif args.command == "show":
            lines = show(con, until, args.id, args.grep, args.context)
        elif args.command == "schema":
            lines = [SqliteWarehouse(DB).describe()]
        else:
            rows = SqliteWarehouse(DB).query(args.select, until=until)
            lines = [json.dumps(r, ensure_ascii=False) for r in rows] or ["no rows"]
    except (QueryError, re.error) as err:
        lines = [f"error: {err}"]
    print(f"(data as of {as_of})")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
