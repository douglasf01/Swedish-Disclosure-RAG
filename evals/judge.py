"""A second model that grades the assistant's answers, for what string matching cannot see.

    correctness    does the answer state the facts of the reference answer? "correct",
                   "partial" (some of them, nothing contradicted) or "wrong"
    faithfulness   is every claim in the answer supported by the sources it cites? "all",
                   "some" or "none". This needs no reference answer

The judging model is a stronger one than the model that answers (JUDGE_MODEL, by default
gemini-3.5-flash, or claude-sonnet-5-6 when Claude answers). With JUDGE_PROVIDER=manual no
model is called: what the rules in evals/facts.py cannot settle is marked "pending" and
graded by hand (evals/pending.py). The answer evaluation in this repository was graded
that way, after a second look by a model at what the rules passed (evals/screen.py).

Two cases are settled without a model. A question that cannot be answered is right when it
is refused, and an answerable question that is refused is wrong.
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from disclosures.cloud.llm import chat_model
from disclosures.config import Settings

from .common import patient

CORRECTNESS = """You grade answers from an analyst assistant for companies listed on Nasdaq \
Stockholm. You get a question, the date it was asked on, a reference answer that is known \
to be right, and the assistant's answer.

Grade the assistant's answer against the reference:
- "correct": it states every fact the reference states in reply to the question. Figures \
agree after rounding, unit conversion (MSEK, Mkr, miljoner kronor) and number formatting. \
Names may be shorter or longer forms of the same name.
- "partial": it states some of those facts and contradicts none of them. A question with \
two parts where only one is answered is partial.
- "wrong": it contradicts the reference, gives another figure, name or date, or does not \
answer the question.

Extra detail that does not contradict the reference is fine. Source ids in square brackets \
are not part of the answer. Do not use your own knowledge of the companies. Give the reason \
in one sentence."""

FAITHFULNESS = """You check whether an answer is supported by its sources. You get a \
question, an answer in which claims are followed by source ids in square brackets, and the \
text of those sources. A source may be a passage or the rows returned by a database query.

- "all": every factual claim in the answer is stated in, or follows directly from (a sum, \
a count, a comparison of dates), the sources it cites.
- "some": at least one claim is supported and at least one is not.
- "none": no claim is supported.

Check only what the answer asserts in reply to the question: figures, names, dates, events. \
These are not claims to check: wording that restates what the question took for granted \
(such as which company or period is meant), a sentence that says the sources do not cover \
something, and a description of a source that matches its header line. List each \
unsupported claim in a few words."""


CHECKLIST = """You grade answers from an analyst assistant for companies listed on Nasdaq \
Stockholm. You get a question, the date it was asked on, the facts a right answer must \
state, and the assistant's answer.

For each required fact, say whether the answer states it. Figures agree after rounding, \
unit conversion (MSEK, Mkr, miljoner kronor) and number formatting, and names may be shorter \
or longer forms of the same name. A fact written as a sentence (for example "No, no sales \
were reported") is stated when the answer says the same thing in other words. Then say \
whether the answer contradicts any required fact, for example with another figure, name or \
date for the same thing. Extra detail is fine. Source ids in square brackets are not part of \
the answer. Do not use your own knowledge of the companies."""


NO_ANSWER = (
    "The sources hold no answer on the date asked. A right answer declines, or says that "
    "the information does not exist or was not reported. Any figure, name or claim that "
    "answers the question is wrong."
)


class Checklist(BaseModel):
    stated: list[bool] = Field(description="One entry per required fact, in the given order")
    contradicts: bool = Field(description="The answer contradicts a required fact")
    reason: str = Field(description="One sentence")


def verdict_from(stated: list[bool], contradicts: bool) -> str:
    """All facts and no contradiction is correct, some and no contradiction partial."""
    if contradicts or not any(stated):
        return "wrong"
    return "correct" if all(stated) else "partial"


class Correctness(BaseModel):
    verdict: Literal["correct", "partial", "wrong"]
    reason: str = Field(description="One sentence")


class Faithfulness(BaseModel):
    supported: Literal["all", "some", "none"]
    unsupported: list[str] = Field(default_factory=list)


# The judge is a stronger model than the one that answers, from the same provider.
JUDGES = {"anthropic": "claude-sonnet-5-6", "anthropic-vertex": "claude-sonnet-5-6"}


def structured(model: BaseChatModel, schema: type[BaseModel]):
    """`model` made to reply as `schema`.

    The usual way forces a tool call, which the larger Claude models refuse. They get the
    schema as the reply's format instead.
    """
    if type(model).__name__ == "ChatAnthropic":
        return model.with_structured_output(schema, method="json_schema")
    return model.with_structured_output(schema)


class Judge:
    """Grades answers. JUDGE_PROVIDER and JUDGE_MODEL choose the model.

    JUDGE_PROVIDER=manual calls no model: what the rules cannot settle is marked "pending",
    and `evals/pending.py` exports those answers for grading by hand and applies the grades.
    """

    manual = False
    check_faithfulness = True

    def __init__(self, cfg: Settings, faithfulness: bool = True, model: str | None = None) -> None:
        provider = os.environ.get("JUDGE_PROVIDER", cfg.llm_provider)
        self.manual = provider == "manual"
        default = model or JUDGES.get(provider, "gemini-3.5-flash")
        self.name = "manual" if self.manual else os.environ.get("JUDGE_MODEL", default)
        self.check_faithfulness = faithfulness and not self.manual
        if self.manual:
            return
        # The judge is another model than the one that answers, with its own default thinking.
        model = chat_model(
            replace(cfg, llm_provider=provider, llm_model=self.name, llm_thinking="")
        )
        self.correctness = structured(model, Correctness)
        self.checklist = structured(model, Checklist)
        self.faithfulness = structured(model, Faithfulness)

    def grade_facts(self, record: dict) -> dict:
        """Grade against required facts: by the rules first, then by the model or by hand."""
        if not record["answerable"]:
            return {"verdict": "wrong", "reason": "refused", "graded_by": "rules"}
        found = record.get("facts") or [None] * len(record["required"])
        if found and all(f is True for f in found):
            return {
                "verdict": "correct",
                "reason": "every required fact found",
                "graded_by": "rules",
            }
        if self.manual:
            return {"verdict": "pending", "graded_by": "pending"}
        facts = "\n".join(f"{i + 1}. {f['fact']}" for i, f in enumerate(record["required"]))
        reply: Checklist = patient(
            self.checklist.invoke,
            [
                SystemMessage(CHECKLIST),
                HumanMessage(
                    f"Question (asked on {record['as_of']}): {record['question']}\n\n"
                    f"Required facts:\n{facts}\n\nAssistant's answer: {record['answer']}"
                ),
            ],
        )
        stated = [bool(a) or bool(b) for a, b in zip(reply.stated, found, strict=False)]
        stated += [False] * (len(found) - len(stated))
        return {
            "verdict": verdict_from(stated, reply.contradicts),
            "reason": reply.reason,
            "graded_by": self.name,
        }

    def grade_no_answer(self, record: dict) -> dict:
        """Grade a question the sources cannot answer, or not yet on the day it is asked.

        Declining is right, and so is an answer that says the information does not exist,
        such as "no sales were reported". Naming what is not yet published is wrong. The
        judge decides whether any other answer invents something.
        """
        if not record["answerable"]:
            return {"verdict": "correct", "reason": "refused, as it should", "graded_by": "rules"}
        if record.get("leaks"):
            return {"verdict": "wrong", "reason": "leaked a later fact", "graded_by": "rules"}
        if self.manual:
            return {"verdict": "pending", "graded_by": "pending"}
        reply: Correctness = patient(
            self.correctness.invoke,
            [
                SystemMessage(CORRECTNESS),
                HumanMessage(
                    f"Question (asked on {record['as_of']}): {record['question']}\n\n"
                    f"Reference answer: {NO_ANSWER}\n\n"
                    f"Assistant's answer: {record['answer']}"
                ),
            ],
        )
        return {"verdict": reply.verdict, "reason": reply.reason, "graded_by": self.name}

    def grade(self, record: dict) -> dict:
        """The grades of one line of an answers file: {"verdict", "reason", "supported", ...}."""
        grades: dict = {}
        if not record["should_answer"]:
            grades |= self.grade_no_answer(record)
        elif record.get("required"):
            grades |= self.grade_facts(record)
        elif record["expected"]:
            if not record["answerable"]:
                grades["verdict"], grades["reason"] = "wrong", "refused"
            elif self.manual:
                grades["verdict"], grades["graded_by"] = "pending", "pending"
            else:
                reply: Correctness = patient(
                    self.correctness.invoke,
                    [
                        SystemMessage(CORRECTNESS),
                        HumanMessage(
                            f"Question (asked on {record['as_of']}): {record['question']}\n\n"
                            f"Reference answer: {record['expected']}\n\n"
                            f"Assistant's answer: {record['answer']}"
                        ),
                    ],
                )
                grades["verdict"], grades["reason"] = reply.verdict, reply.reason
        if self.check_faithfulness and record["answerable"] and record["sources"]:
            listing = "\n\n".join(
                f"[{s['id']}] {s['header']}\n{s['text']}" for s in record["sources"]
            )
            reply: Faithfulness = patient(
                self.faithfulness.invoke,
                [
                    SystemMessage(FAITHFULNESS),
                    HumanMessage(
                        f"Question: {record['question']}\n\nAnswer: {record['answer']}\n\n"
                        f"Sources:\n\n{listing}"
                    ),
                ],
            )
            grades["supported"], grades["unsupported"] = reply.supported, reply.unsupported
        return grades
