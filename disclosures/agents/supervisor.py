"""The supervisor: decides which specialists get which task, then reviews what they found.

It never answers anything itself. Its output is a plan, a list of assignments, written
twice: before the specialists run, and once more after they have, when a follow-up can
still change the answer. Each task must stand on its own, since a specialist sees nothing
but its task. The code below repairs a plan that names an unknown specialist or nobody.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from .base import Finding, Specialist, Usage

PLAN = """You route questions about companies listed on Nasdaq Stockholm to specialists. \
Today's date is {today}.

The specialists:
{specialists}

Decide which of them are needed to answer the question, and give each one its own task.

Rules:
- Choose every specialist whose source is likely to hold part of the answer. When you are \
unsure whether a source holds it, include that specialist: a specialist that finds nothing \
costs little, a missing one loses the answer.
- Each specialist sees ONLY the task you write — never the user's original question and \
never another specialist's part. Ask each specialist only for what its source can hold, \
and check every task against this checklist:
  * Company: name the company explicitly (never omit it or write "the company").
  * Person: name any person mentioned in the question, exactly as written.
  * Period and dates: state the exact period, year, or date range. For "after" a date, \
ask for "on or after" that date (inclusive). For "within N days/weeks after" a date, \
state both the inclusive start date and the end date. If the user gave no period, write \
"no period given" in the task and do not choose one yourself.
  * Operation: preserve whether to sum (total value/amount), count (total shares or \
trades), find the largest/smallest, or list (which insiders/events), and keep the exact \
metric requested.
  * Scope: keep the user's figures and wording, and do not narrow the question with \
conditions the user did not state (for example, do not narrow "insiders" to "managers \
or board members").
- When one part depends on another ("after the announcement", "after that report was \
published", "the new CEO's trades"), send now only the part that comes first, including \
asking for the exact publication date or person's name if needed. You will see the \
findings and can send the dependent part in the review round with what was found.
- Keep the language of the original question.
- Assign at most one task to each specialist."""

REVIEW = """You route questions about companies listed on Nasdaq Stockholm to specialists. \
Today's date is {today}. The specialists below have answered a first round.

The specialists:
{specialists}

Decide whether a second round is needed, and if so give each specialist needed its own \
self-contained task.

Send a follow-up only when it can still change the answer:
- a part of the question is not answered yet and another specialist, or the same one with \
other words, may hold it
- a part depends on a finding, such as trades after a date or by a person that a finding \
names. Put that exact date or name into the task

Each specialist sees ONLY the follow-up task you write — never the user's original \
question or earlier findings. Check every follow-up task against this checklist:
- Company and person: name the company and any person explicitly.
- Dates: state the exact period or date range. For "after" a date, ask for "on or after" \
that date (inclusive). For "within two weeks after" a date, state both the inclusive start \
date and the end date 14 days later.
- Operation and scope: state clearly whether to sum, count, find the largest/smallest, or \
list, and do not narrow the question with conditions the user did not state.

Return no assignments when the findings already answer every part, or when nothing more \
can be found. Keep the language of the original question. At most one task per specialist."""


class Assignment(BaseModel):
    specialist: str = Field(description="Name of the specialist")
    question: str = Field(description="The task for this specialist, self-contained")


class Plan(BaseModel):
    assignments: list[Assignment]


class Supervisor:
    def __init__(self, model: BaseChatModel, specialists: dict[str, Specialist]) -> None:
        self.specialists = specialists
        self.model = model.with_structured_output(Plan, include_raw=True)

    def plan(self, question: str, today: str) -> tuple[list[Assignment], Usage]:
        """The first round: who gets which task."""
        return self._ask(PLAN.format(today=today, specialists=self._listing()), question)

    def review(
        self, question: str, today: str, findings: list[Finding]
    ) -> tuple[list[Assignment], Usage]:
        """The follow-ups the first round calls for, often none."""
        lines = [f"Original question: {question}", "", "Findings:"]
        for f in findings:
            status = "answered" if f.answerable else "found nothing"
            lines.append(f"- {f.specialist} ({status}), asked: {f.question}\n  {f.text}")
        return self._ask(
            REVIEW.format(today=today, specialists=self._listing()),
            "\n".join(lines),
            fallback=False,
        )

    def _listing(self) -> str:
        return "\n".join(f"- {s.name}: {s.summary}" for s in self.specialists.values())

    def _ask(self, system: str, text: str, fallback: bool = True) -> tuple[list[Assignment], Usage]:
        usage = Usage()
        reply = self.model.invoke([SystemMessage(system), HumanMessage(text)])
        usage.count(reply["raw"])
        plan: Plan | None = reply["parsed"]
        # Keep the first assignment per known specialist.
        chosen: dict[str, Assignment] = {}
        for assignment in plan.assignments if plan else []:
            if assignment.specialist in self.specialists and assignment.question.strip():
                chosen.setdefault(assignment.specialist, assignment)
        if not chosen and fallback:
            # A first plan that names nobody must not become a refusal: ask everyone.
            return [Assignment(specialist=n, question=text) for n in self.specialists], usage
        return list(chosen.values()), usage
