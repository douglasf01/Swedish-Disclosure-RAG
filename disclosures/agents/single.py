"""The single-agent design the multi-agent one is measured against.

    SingleAgent    one model holding every tool of every specialist, in one loop
    Direct         wraps it so that it answers like `MultiAgent` does

It goes through the same tool code and the same citation check as the specialists, so the
point-in-time and grounded-or-refuse rules hold for it too. The evaluation runs both designs
on the same questions (`ARCHITECTURE` in the settings chooses one).
"""

from __future__ import annotations

import copy
import time

from langchain_core.language_models import BaseChatModel

from .base import (
    NO_ANSWER,
    SourcePool,
    Sources,
    Specialist,
    in_language,
    spoken,
)
from .followup import Turn, standalone
from .graph import Answer
from .insider import InsiderSpecialist

SINGLE_PROMPT = """You are an analyst assistant for companies listed on Nasdaq Stockholm. \
Today's date is {today}. You only know what was published up to and including that date.

You have tools over these sources:
{sources}

Rules:
- Always use the tools before you answer. Use only what they return, never your own \
knowledge about the companies.
- Choose the tools by what the question asks for. A question that combines kinds of \
information needs several sources.
- The documents are in Swedish. Write every search query in Swedish, translating the \
user's terms when the question is in another language (for example "acting CEO" becomes \
"tillförordnad vd", "net sales" becomes "nettoomsättning").
- If a search finds nothing useful, try once more with other words or with a company filter.
- Search ranks by relevance, not by date. For the latest or most recent documents use a \
latest tool.
- Follow every claim with the source ids it comes from, in square brackets, for example \
[P3] or [R2][I1].
- If the tools do not return enough to answer: reply with {no_answer} on the first line, \
then one sentence on what is missing. Do not guess.
- If the question names no period and the answer depends on one: answer for the latest \
period the documents hold, or for all trades in the register, and say which period the \
answer covers, for example "in the third quarter of 2026" or "among all trades reported up \
to {today}".
- Answer briefly, in the language of the question. Give amounts and dates as the source \
states them.{insider}"""

INSIDER_RULES = """

The insider-trade register is a table that you query in {dialect} SQL:

{schema}

- Company names in the table differ from everyday names. First find the exact spelling, \
for example: SELECT DISTINCT issuer FROM trades WHERE LOWER(issuer) LIKE '%volvo%'
- Count only rows with status = 'Aktuell', unless the question is about corrections.
- The value of a trade is volume * price when volume_unit is 'Antal'.
- Aggregate in SQL (SUM, COUNT, GROUP BY) instead of adding up rows yourself.
- A result with no rows is an answer, not a failure: say that no such trade has been \
reported, and cite that result."""


class SingleAgent(Specialist):
    """One model with the tools of all the given specialists, named `press_search` and so on."""

    name = "single"
    prefix = ""
    summary = "Every source at once."
    max_steps = 8  # one loop does the work of several specialists, so it gets more rounds

    def __init__(self, parts: list[Specialist], model: BaseChatModel) -> None:
        self.parts = {p.name: p for p in parts}
        self.tools = []
        for part in parts:
            for definition in part.tools:
                renamed = copy.deepcopy(definition)
                function = renamed["function"]
                function["name"] = f"{part.name}_{function['name']}"
                function["description"] = f"[{part.name}] {function['description']}"
                self.tools.append(renamed)
        super().__init__(model)

    def system_prompt(self, today: str) -> str:
        listing = "\n".join(
            f"- {p.name} (tools named {p.name}_*, source ids [{p.prefix}1], [{p.prefix}2], ...): "
            f"{p.summary}"
            for p in self.parts.values()
        )
        insider = ""
        for part in self.parts.values():
            if isinstance(part, InsiderSpecialist):
                insider = INSIDER_RULES.format(
                    dialect=part.warehouse.dialect, schema=part.warehouse.describe()
                )
        return SINGLE_PROMPT.format(
            today=today, sources=listing, no_answer=NO_ANSWER, insider=insider
        )

    def sources(self) -> SourcePool:
        return SourcePool([Sources(p.name, p.prefix) for p in self.parts.values()])

    def call(self, name: str, args: dict, as_of: str | None, sources: SourcePool) -> dict:
        part, _, tool = name.partition("_")
        if part not in self.parts:
            return {"error": f"unknown tool {name}"}
        return self.parts[part].call(tool, args, as_of, sources[part])


class Direct:
    """Answers with one `SingleAgent`: no supervisor, no judge."""

    def __init__(self, worker: SingleAgent, sources: list[str], model: BaseChatModel) -> None:
        self.worker = worker
        self.specialists = dict.fromkeys(sources)  # the sources it reads, for reporting
        self.model = model  # without tools, for rewriting a follow-up question

    def answer(
        self, question: str, as_of: str | None = None, history: list[Turn] | None = None
    ) -> Answer:
        started = time.monotonic()
        asked = question
        question, rewrite = standalone(self.model, history, question)
        finding = self.worker.run(question, as_of, spoken(asked, question))
        return Answer(
            text=in_language(finding.text, asked, question),
            answerable=finding.answerable,
            citations=finding.sources,
            findings=[finding],
            tokens_in=rewrite.tokens_in + finding.usage.tokens_in,
            tokens_out=rewrite.tokens_out + finding.usage.tokens_out,
            latency_ms=int((time.monotonic() - started) * 1000),
            team=[self.worker.name],
            question=question,
        )
