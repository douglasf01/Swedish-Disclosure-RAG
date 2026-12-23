"""Puts evaluation runs side by side: does the multi-agent design beat the single agent?

Reads the results files that evals/answers.py wrote for one split and prints tables, one
row per run. Each run is also compared with a baseline on the questions both answered:

    better / worse    questions this run got right and the baseline wrong, and the reverse
    p                 exact two-sided sign test on those two counts (McNemar's test). The
                      runs answered the same questions, so only the questions where they
                      differ carry information. A large p means the difference could be chance

The second table gives precision, recall and F1 for four things an answer can get right:

    answer      precision: right answers among the answers given. Recall: right answers
                among the questions that have one
    refusal     the positive class is a question that must be refused (no-answer, leak)
    citation    documents cited against the gold documents, per question, then averaged
    routing     sources searched against the sources the question needs, per question

    uv run python -m evals.compare
    uv run python -m evals.compare --runs single multi --baseline single --by-category

`--by-category` adds, per question category, the share right counted strictly (only
"correct") and leniently ("partial" too), the share routed to one of the question's routes,
and the sign test against the baseline in that category alone.
"""

from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

from .answers import interval
from .common import SPLITS

ORDER = ["single", "multi"]
GRADED = ("correct", "partial", "wrong")


def sign_test(better: int, worse: int) -> float:
    """Two-sided exact p-value for `better` against `worse` under a fair coin."""
    n = better + worse
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(better, worse) + 1)) / 2**n
    return min(1.0, 2 * tail)


def load(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def right(r: dict) -> bool:
    return r.get("verdict") == "correct"


def lenient(r: dict) -> bool:
    return r.get("verdict") in ("correct", "partial")


def by_category(runs: dict[str, dict[str, dict]], baseline: str | None) -> list[dict]:
    """One row per category and run: right strictly and leniently, routed, and p against the baseline."""
    categories = sorted({r.get("category") or "" for rs in runs.values() for r in rs.values()})
    rows = []
    for cat in categories:
        for name, records in runs.items():
            graded = [
                r
                for r in records.values()
                if r.get("category") == cat and r.get("verdict") in GRADED
            ]
            if not graded:
                continue
            with_routes = [r for r in graded if r.get("routed") is not None]
            row = {
                "category": cat,
                "run": name,
                "n": len(graded),
                "right": f"{sum(map(right, graded))} ({sum(map(right, graded)) / len(graded):.0%})",
                "right or partial": f"{sum(map(lenient, graded))}",
                "routed": f"{sum(bool(r['routed']) for r in with_routes)} of {len(with_routes)}"
                if with_routes
                else "",
                "p": "",
            }
            base = runs.get(baseline) if baseline else None
            if base is not None and name != baseline:
                ids = [r["id"] for r in graded if base.get(r["id"], {}).get("verdict") in GRADED]
                better = sum(right(records[i]) and not right(base[i]) for i in ids)
                worse = sum(right(base[i]) and not right(records[i]) for i in ids)
                row["p"] = f"+{better} -{worse} p={sign_test(better, worse):.2f}"
            rows.append(row)
    return rows


def row(name: str, records: dict[str, dict], baseline: dict[str, dict] | None) -> dict:
    graded = [r for r in records.values() if r.get("verdict") in GRADED]
    hits = sum(map(right, graded))
    low, high = interval(hits, len(graded))
    checked = [r for r in records.values() if "supported" in r]
    faithful = sum(r["supported"] == "all" for r in checked)
    n = len(records)
    out = {
        "run": name,
        "right": f"{hits} of {len(graded)} ({hits / len(graded):.0%})",
        "95 % interval": f"{low:.0%} to {high:.0%}",
        "faithful": f"{faithful} of {len(checked)}" if checked else "",
        "leaks": sum(r["leaks"] for r in records.values()),
        "median s": f"{sorted(r['latency_ms'] for r in records.values())[n // 2] / 1000:.1f}",
        "cents per question": f"{100 * sum(r['cost_usd'] for r in records.values()) / n:.2f}",
    }
    if baseline is not None:
        shared = [
            i
            for i in records
            if records[i].get("verdict") in GRADED and baseline.get(i, {}).get("verdict") in GRADED
        ]
        better = sum(right(records[i]) and not right(baseline[i]) for i in shared)
        worse = sum(right(baseline[i]) and not right(records[i]) for i in shared)
        out |= {"better": better, "worse": worse, "p": f"{sign_test(better, worse):.3f}"}
    return out


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def mean_prf(pairs: list[tuple[set, set]]) -> tuple[float, float, float]:
    """Precision, recall and F1 of each (found, wanted) pair, averaged over the pairs."""
    scores = [prf(len(f & w), len(f - w), len(w - f)) for f, w in pairs]
    return tuple(sum(s[i] for s in scores) / len(scores) if scores else 0.0 for i in range(3))


def scores(name: str, records: dict[str, dict]) -> dict:
    rs = [r for r in records.values() if r.get("verdict") in GRADED]
    answerable = [r for r in rs if r["should_answer"]]
    hits = sum(r["answerable"] and right(r) for r in answerable)
    given = sum(r["answerable"] for r in rs)
    refuse = [r for r in rs if not r["should_answer"]]
    refused_right = sum(not r["answerable"] for r in refuse)
    refused_wrong = sum(not r["answerable"] for r in answerable)

    def fmt(p: float, r: float, f: float) -> str:
        return f"{p:.2f} / {r:.2f} / {f:.2f}"

    return {
        "run": name,
        "answer P / R / F1": fmt(*prf(hits, given - hits, len(answerable) - hits)),
        "refusal P / R / F1": fmt(*prf(refused_right, refused_wrong, len(refuse) - refused_right))
        if refuse
        else "",
        "citation P / R / F1": fmt(
            *mean_prf([(set(r["cited"]), set(r["gold"])) for r in rs if r["gold"]])
        ),
        "routing P / R / F1": fmt(
            *mean_prf([(set(r.get("used", [])), set(r["specialists"])) for r in answerable])
        ),
        "tool calls": f"{sum(len(r['tool_calls']) for r in rs) / len(rs):.1f}" if rs else "",
        "tokens in": f"{sum(r['tokens_in'] for r in rs) / len(rs) / 1000:.1f}k" if rs else "",
    }


def table(rows: list[dict]) -> str:
    cols = list(dict.fromkeys(c for r in rows for c in r))  # the baseline's row has fewer
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--split", default="dev", choices=SPLITS)
    ap.add_argument("--runs", nargs="+", help="names of the runs, default: every one found")
    ap.add_argument("--baseline", default="single", help="the run the others are compared with")
    ap.add_argument(
        "--by-category", action="store_true", help="also routing and right per category"
    )
    ap.add_argument("--dir", type=Path, default=Path("results"))
    args = ap.parse_args()

    prefix = f"answers-{args.split}-"
    found = {p.stem.removeprefix(prefix): p for p in args.dir.glob(f"{prefix}*.jsonl")}
    design = lambda n: n.split("-")[0]  # "single-hybrid+rerank" is a run of single
    names = args.runs or sorted(
        found, key=lambda n: (ORDER.index(design(n)) if design(n) in ORDER else 99, n)
    )
    runs = {name: load(found[name]) for name in names}
    # Results written before the judge existed hold no grades, so they cannot be compared.
    runs = {n: r for n, r in runs.items() if any("verdict" in x for x in r.values())}
    baseline = runs.get(args.baseline)
    rows = [
        row(name, records, None if name == args.baseline else baseline)
        for name, records in runs.items()
    ]
    print(table(rows))
    print()
    print(table([scores(name, records) for name, records in runs.items()]))
    if args.by_category:
        print()
        print(table(by_category(runs, args.baseline)))


if __name__ == "__main__":
    main()
