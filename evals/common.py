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
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

from disclosures.config import Settings

QUESTIONS = Path(__file__).parent / "questions.jsonl"
SPLITS = ("dev", "holdout")

ENV_FILE = Path(".env")
RESULTS = Path("results")
# The model that answers in development when a Claude API key is at hand, and its list
# price in USD per million tokens in and out.
DEV_MODEL = "claude-haiku-5-5"
DEV_PRICES = {"claude-haiku-5-5": (0.10, 0.50)}
# Models that accept having their thinking turned off. The service's Gemini model replies
# without thinking, so the model that stands in for it in development does the same.
THINKING_OFF = frozenset(["claude-haiku-5-5"])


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


def read_env(path: Path = ENV_FILE) -> dict[str, str]:
    """The NAME=value lines of a .env file. Quotes around a value are dropped."""
    if not path.exists():
        return {}
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and name.strip() and not name.startswith("#"):
            found[name.strip()] = value.strip().strip("\"'")
    return found


def dev_settings(env_file: Path = ENV_FILE) -> Settings:
    """The settings of an evaluation run, which may answer with another model than the service.

    The service answers with Gemini, and its quota is shared by everything in the project. A
    long evaluation uses it up and takes the live service down with it. So with a Claude API
    key at hand (ANTHROPIC_API_KEY or CLAUDE_API, in the environment or in `.env`) the
    evaluations answer with Claude instead, by default DEV_MODEL. Its thinking is always
    turned off, since the service's model replies without thinking and the stand-in has to
    work the same way. Only the evaluations read `.env`: the service never does, so it keeps
    the model its own settings name.

    An explicit LLM_PROVIDER always wins. `LLM_PROVIDER=google` gives the service's own model,
    which is what the deploy gate uses and what a figure reported about the service must use.
    Results from two models are not comparable, see `results_dir`.
    """
    for name, value in read_env(env_file).items():
        os.environ.setdefault(name, value)
    key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CLAUDE_API")
    cfg = Settings()
    if not key or os.environ.get("LLM_PROVIDER"):
        return cfg
    os.environ["ANTHROPIC_API_KEY"] = key  # the name the Claude client reads
    model = os.environ.get("DEV_MODEL", DEV_MODEL)
    cfg = replace(cfg, llm_provider="anthropic", llm_model=model)
    if model in DEV_PRICES and not os.environ.get("PRICE_IN_PER_M"):
        cfg = replace(cfg, price_in=DEV_PRICES[model][0], price_out=DEV_PRICES[model][1])
    if model not in THINKING_OFF:
        raise SystemExit(
            f"DEV_MODEL={model} cannot have its thinking turned off, so it does not stand in "
            f"for the service's model. Use one of: {', '.join(sorted(THINKING_OFF))}"
        )
    return replace(cfg, llm_thinking="off")


def results_dir(cfg: Settings) -> Path:
    """Where a run's results go: the service's model in results/, any other in a folder of its own.

    That keeps a development run from overwriting, or being compared with, the service's.
    """
    return RESULTS if cfg.llm_provider == "google" else RESULTS / cfg.llm_model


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
