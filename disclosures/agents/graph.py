"""The multi-agent assistant: a LangGraph graph of supervisor, specialists and judge.

                   ┌──> press ────┐                 ┌──> press ────┐
    supervisor ────┼──> reports ──┼──> supervisor ──┼──> reports ──┼──> judge
    (plan: who     └──> insider ──┘    (review:     └──> insider ──┘    (one answer)
     gets which task)                   any follow-up?)  (at most one round)

The supervisor gives each specialist it chooses a self-contained task: the company, any
person, the exact dates and the operation (sum, count, list). A specialist sees only that
task, never the user's question or another specialist's part. The chosen specialists run
in parallel. The supervisor then reads their findings once and may send one round of
follow-ups: to a specialist it did not ask, or with a date or a name a finding gave. The
judge combines all findings into the one answer the user reads.

Each node calls one object from this package and writes its result to the state.
"""

from __future__ import annotations

import operator
import time
from dataclasses import dataclass, field
from typing import Annotated, TypedDict

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .base import Finding, Source, Specialist, Usage, in_language, spoken, today
from .followup import Turn, standalone
from .judge import Judge, Verdict
from .supervisor import Assignment, Supervisor


@dataclass
class Step:
    """The supervisor's or the judge's part in one answer, for the web client's picture of it."""

    ran: bool  # False when there was nothing to route or combine, so no model was called
    latency_ms: int = 0
    tokens_in: int = 0
    tokens_out: int = 0


def timed(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


class State(TypedDict, total=False):
    question: str
    as_of: str | None
    tongue: str | None  # the user's language, "sv" or "en", when it could be told
    assignments: list[Assignment]  # the round about to run: the plan, then the follow-ups
    reviewed: bool  # the supervisor has read the first round's findings
    # Written by several nodes in the same step, so new values are appended, not assigned.
    findings: Annotated[list[Finding], operator.add]
    usage: Annotated[list[Usage], operator.add]
    supervising: Annotated[list[Step], operator.add]  # the plan, then the review
    verdict: Verdict
    judging: Step


class Task(TypedDict):
    """What one specialist node receives from the supervisor."""

    question: str
    as_of: str | None
    tongue: str | None
    round: int  # 1 for the plan's tasks, 2 for the follow-ups


@dataclass
class Answer:
    text: str
    answerable: bool
    citations: list[Source] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)  # one per task, follow-ups last
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0
    team: list[str] = field(default_factory=list)  # every specialist the supervisor could ask
    supervisor: Step = field(default_factory=lambda: Step(ran=False))  # plan and review together
    plan: Step = field(default_factory=lambda: Step(ran=False))
    review: Step = field(default_factory=lambda: Step(ran=False))
    judge: Step = field(default_factory=lambda: Step(ran=False))
    question: str = ""  # what was answered: a follow-up is rewritten to stand on its own


class MultiAgent:
    """Answers a question by delegating tasks to the given specialists.

    With one specialist the graph degenerates to that specialist alone: the supervisor
    has nothing to route or review and the judge nothing to combine, so neither calls
    the model.
    """

    def __init__(self, specialists: list[Specialist], model: BaseChatModel) -> None:
        self.specialists = {s.name: s for s in specialists}
        self.model = model
        self.supervisor = Supervisor(model, self.specialists)
        self.judge = Judge(model)
        self.graph = self._build()

    @property
    def alone(self) -> bool:
        return len(self.specialists) == 1

    def _build(self):
        graph = StateGraph(State)
        graph.add_node("plan", self._plan)
        graph.add_node("review", self._review)
        graph.add_node("judge", self._rule)
        for name, specialist in self.specialists.items():
            graph.add_node(name, self._consult(specialist))
            graph.add_edge(name, "review")
        graph.add_edge(START, "plan")
        graph.add_conditional_edges("plan", self._dispatch, list(self.specialists))
        graph.add_conditional_edges("review", self._dispatch, [*self.specialists, "judge"])
        graph.add_edge("judge", END)
        return graph.compile()

    def _plan(self, state: State) -> dict:
        started = time.monotonic()
        if self.alone:
            only = [Assignment(specialist=n, question=state["question"]) for n in self.specialists]
            return {"assignments": only, "usage": [Usage()], "supervising": []}
        assignments, usage = self.supervisor.plan(state["question"], today(state["as_of"]))
        step = Step(True, timed(started), usage.tokens_in, usage.tokens_out)
        return {"assignments": assignments, "usage": [usage], "supervising": [step]}

    def _review(self, state: State) -> dict:
        """After the first round: the follow-ups. After the follow-ups: nothing more."""
        if state.get("reviewed") or self.alone:
            return {"assignments": [], "reviewed": True}
        started = time.monotonic()
        follow_ups, usage = self.supervisor.review(
            state["question"], today(state["as_of"]), state["findings"]
        )
        step = Step(True, timed(started), usage.tokens_in, usage.tokens_out)
        return {
            "assignments": follow_ups,
            "reviewed": True,
            "usage": [usage],
            "supervising": [step],
        }

    @staticmethod
    def _dispatch(state: State) -> list[Send] | str:
        """One parallel branch per assignment, each to the node of its specialist."""
        if not state["assignments"]:
            return "judge"
        return [
            Send(
                a.specialist,
                Task(
                    question=a.question,
                    as_of=state["as_of"],
                    tongue=state.get("tongue"),
                    round=2 if state.get("reviewed") else 1,
                ),
            )
            for a in state["assignments"]
        ]

    @staticmethod
    def _consult(specialist: Specialist):
        def node(task: Task) -> dict:
            # The user's language, not the task's: the supervisor may write a task in English.
            finding = specialist.run(task["question"], task["as_of"], task["tongue"])
            finding.round = task["round"]
            return {"findings": [finding], "usage": [finding.usage]}

        return node

    def _rule(self, state: State) -> dict:
        started = time.monotonic()
        verdict = self.judge.rule(
            state["question"], today(state["as_of"]), state["findings"], state.get("tongue")
        )
        u = verdict.usage
        step = Step(verdict.combined, timed(started), u.tokens_in, u.tokens_out)
        return {"verdict": verdict, "usage": [verdict.usage], "judging": step}

    def answer(
        self, question: str, as_of: str | None = None, history: list[Turn] | None = None
    ) -> Answer:
        started = time.monotonic()
        asked = question
        question, rewrite = standalone(self.model, history, question)
        state = self.graph.invoke(
            {"question": question, "as_of": as_of, "tongue": spoken(asked, question)}
        )
        verdict: Verdict = state["verdict"]
        steps = state["supervising"]  # the plan, then the review, when the model was called
        idle = Step(ran=False)
        return Answer(
            text=in_language(verdict.text, asked, question),
            answerable=verdict.answerable,
            citations=verdict.citations,
            findings=state["findings"],
            tokens_in=rewrite.tokens_in + sum(u.tokens_in for u in state["usage"]),
            tokens_out=rewrite.tokens_out + sum(u.tokens_out for u in state["usage"]),
            latency_ms=timed(started),
            team=list(self.specialists),
            supervisor=Step(
                bool(steps),
                sum(s.latency_ms for s in steps),
                sum(s.tokens_in for s in steps),
                sum(s.tokens_out for s in steps),
            ),
            plan=steps[0] if steps else idle,
            review=steps[1] if len(steps) > 1 else idle,
            judge=state["judging"],
            question=question,
        )
