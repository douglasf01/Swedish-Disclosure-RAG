"""The question set shared by the retrieval and answer evaluations.

evals/questions.jsonl has one question per line, written by an AI assistant (Claude) from
the documents and the trade table, each fact checked against its source before it was saved.
The whole set was audited afterwards (evals/audit.py, evals/audit_agents.py) and what that
found is in evals/corrections.jsonl:

    id            short identifier
    question      as a user would ask it, in Swedish or English
    as_of         the date the question is asked on (YYYY-MM-DD), nothing later may be used
    category      what the question tests: press, reports, insider, press+reports,
                  insider+press, insider+reports, all-three, no-answer (no source holds it),
                  leak (the answer was published after `as_of`) or routing-trap (worded as
                  if for one source, held by another)
    kind          the same as `category`, which `--kinds` filters on
    subtype       finer kind, e.g. annual, q2, q3 for reports, date-dependent, buyback-not-insider
    specialists   the sources a good answer draws on
    routes        every set of sources that holds all required facts. Consulting all sources
                  of any one of them counts as routed right
    gold          ids of the releases that hold the answer, in the release itself or in the
                  report attached to it. Empty when no document holds it
    required      the facts a right answer states, checked by rules where possible (evals/facts.py)
    optional      facts a good answer may add, never required
    depends       one part can only be looked up with the answer to another (e.g. a date)
    sql           the query on the trade table that the insider facts were computed with
    forbidden     strings a right answer must not include: facts from after `as_of`
    trap          ids of releases published after `as_of` that would answer the question.
                  Returning one is a point-in-time leak
    split         "dev" for running the designs, looking at failures and changing prompts, and
                  "holdout", kept back until the designs are frozen and then run once. Nothing
                  is trained, so dev needs no further split
    batch         when it was written: empty for the first round, "new2" for the second,
                  which doubled every category, "new3" for the holdout questions that brought
                  every holdout category to at least 10
    origin        "claude" for every question in the file

`contains` (strings a right answer must include) and `expected` (a reference answer for the
judge model) are also read, though no question in the file uses them. A question with none of
`gold`, `contains`, `expected` and `required` cannot be answered from the data as of its date,
and the right response is a refusal.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

QUESTIONS = Path(__file__).parent / "questions.jsonl"
SPLITS = ("dev", "holdout")


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    as_of: str
    gold: list[int] = field(default_factory=list)
    split: str = "dev"
    specialists: list[str] = field(default_factory=lambda: ["press"])
    contains: list[str] = field(default_factory=list)
    forbidden: list[str] = field(default_factory=list)
    trap: list[int] = field(default_factory=list)
    note: str = ""
    expected: str = ""
    kind: str = ""
    origin: str = "claude"
    category: str = ""
    subtype: str = ""
    required: list[dict] = field(default_factory=list)
    optional: list[str] = field(default_factory=list)
    depends: bool = False
    routes: list[list[str]] = field(default_factory=list)
    also: list[str] = field(default_factory=list)
    sql: str = ""
    batch: str = ""

    @property
    def answerable(self) -> bool:
        return bool(self.gold or self.contains or self.expected or self.required)


def mentions(answer: str, expected: str) -> bool:
    """Whether `answer` holds `expected`, ignoring case, spacing and the decimal sign.

    "45 000", "45000" and "45\u00a0000" count as the same figure, and "36,2" equals "36.2".
    """

    def plain(text: str) -> str:
        return "".join(text.lower().split()).replace(",", ".")

    return plain(expected) in plain(answer)


def load(split: str | None = None, path: Path = QUESTIONS) -> list[Question]:
    with path.open(encoding="utf-8") as f:
        questions = [Question(**json.loads(line)) for line in f if line.strip()]
    return [q for q in questions if split in (None, q.split)]


TRANSIENT = (
    "429",
    "RESOURCE_EXHAUSTED",
    "503",
    "502",
    "500 ",
    "UNAVAILABLE",
    "ReadError",
    "ConnectError",
    "RemoteProtocolError",
    "UNEXPECTED_EOF",
    "timed out",
    "Timeout",
)


def patient(call, *args, attempts: int = 8):
    """Run `call`, waiting and trying again while the model's rate limit says no.

    The evaluations send many requests at once, which a low quota turns into 429 errors
    well past the model client's own few retries. A dropped connection is tried again too.
    """
    for attempt in range(attempts):
        try:
            return call(*args)
        except Exception as err:
            text = f"{type(err).__name__} {err}"
            busy = any(mark in text for mark in TRANSIENT)
            if not busy or attempt == attempts - 1:
                raise
            time.sleep(min(90, 5 * 2**attempt))
