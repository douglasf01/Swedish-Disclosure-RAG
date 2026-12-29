"""The multi-agent design: supervisor plan, specialists in parallel, one review, the judge.

Each specialist gets its own scripted model, because the ones the supervisor chooses run
at the same time. The supervisor and the judge share one, and are called in this order:
the plan, the review, then the judge when there is something to combine.
"""

import pytest

from disclosures.agents import (
    REFUSAL,
    InsiderSpecialist,
    MultiAgent,
    PressSpecialist,
    ReportsSpecialist,
)

from .conftest import ScriptedModel, final, plan, search, tool_call

PRESS_ANSWER = [
    search(query="sänker prognosen"),
    final("Alfa sänkte prognosen till 120 MSEK [P1]."),
]
INSIDER_ANSWER = [
    tool_call("query_trades", sql="SELECT person, volume FROM trades WHERE issuer = 'Alfa AB'"),
    final("Anna Berg köpte 2 000 aktier den 15 september [I1]."),
]
DONE = plan()  # the review finds nothing missing: no follow-ups


@pytest.fixture
def team(retriever, reports_retriever, warehouse):
    """Builds the assistant from scripted replies: team(lead=[...], press=[...], insider=[...])."""

    def make(lead=(), press=(), reports=(), insider=()):
        models = {
            "lead": ScriptedModel(*lead),
            "press": ScriptedModel(*press),
            "reports": ScriptedModel(*reports),
            "insider": ScriptedModel(*insider),
        }
        specialists = [
            PressSpecialist(retriever, models["press"]),
            ReportsSpecialist(reports_retriever, models["reports"]),
            InsiderSpecialist(warehouse, models["insider"]),
        ]
        return MultiAgent(specialists, models["lead"]), models

    return make


def test_only_the_chosen_specialist_runs_and_its_finding_is_the_answer(team):
    assistant, models = team(
        lead=[plan(press="Har Alfa AB sänkt prognosen?"), DONE], press=PRESS_ANSWER
    )
    ans = assistant.answer("Har Alfa sänkt sin prognos?")
    assert ans.answerable and ans.text == "Alfa sänkte prognosen till 120 MSEK [P1]."
    assert [f.specialist for f in ans.findings] == ["press"]
    assert models["reports"].sent == [] and models["insider"].sent == []
    assert len(models["lead"].sent) == 2  # plan and review: one finding, nothing to combine
    assert (ans.tokens_in, ans.tokens_out) == (50 + 50 + 400, 5 + 5 + 50)
    assert ans.team == ["press", "reports", "insider"]
    assert ans.supervisor.ran and (ans.supervisor.tokens_in, ans.supervisor.tokens_out) == (100, 10)
    assert not ans.judge.ran and ans.judge.tokens_in == 0


def test_a_specialist_sees_only_its_task_never_the_users_question(team):
    original = "Sänkte Alfa prognosen, och köpte vd aktier?"
    assistant, models = team(
        lead=[
            plan(press="Har Alfa AB sänkt sin helårsprognos?", insider="Köpte Anna Berg aktier?"),
            DONE,
            final("NO_ANSWER"),
        ],
        press=PRESS_ANSWER,
        insider=INSIDER_ANSWER,
    )
    assistant.answer(original)
    assert models["press"].sent[0][1].content == "Har Alfa AB sänkt sin helårsprognos?"
    assert models["insider"].sent[0][1].content == "Köpte Anna Berg aktier?"
    assert all(original not in m.sent[0][1].content for m in (models["press"], models["insider"]))


def test_the_review_sends_one_follow_up_with_what_the_first_round_found(team):
    assistant, models = team(
        lead=[
            plan(press="Har Alfa AB sänkt sin helårsprognos, och vilket datum?"),
            plan(insider="Vilka insynspersoner köpte aktier i Alfa AB från och med 2026-09-10?"),
            final("Alfa sänkte prognosen [P1]. Därefter köpte Anna Berg aktier [I1]."),
        ],
        press=PRESS_ANSWER,
        insider=INSIDER_ANSWER,
    )
    ans = assistant.answer("Har Alfa sänkt prognosen, och köpte någon insynsperson efteråt?")
    assert ans.answerable and sorted(s.id for s in ans.citations) == ["I1", "P1"]
    assert [f.specialist for f in ans.findings] == ["press", "insider"]
    review = models["lead"].sent[1][1].content  # what the supervisor read before following up
    assert "press (answered), asked: Har Alfa AB sänkt sin helårsprognos" in review
    assert "120 MSEK [P1]" in review
    assert "från och med 2026-09-10" in models["insider"].sent[0][1].content
    assert ans.findings[1].question.startswith("Vilka insynspersoner")  # the task, for the trace
    assert ans.supervisor.tokens_in == 100 and ans.judge.ran


def test_the_answer_records_each_findings_round_and_both_supervisor_steps(team):
    # The web page draws the plan, the first round, the review and the follow-ups apart.
    assistant, _ = team(
        lead=[
            plan(press="Har Alfa AB sänkt prognosen?"),
            plan(insider="Köp i Alfa AB?"),
            final("Alfa sänkte prognosen [P1]. Därefter köpte Anna Berg aktier [I1]."),
        ],
        press=PRESS_ANSWER,
        insider=INSIDER_ANSWER,
    )
    ans = assistant.answer("Har Alfa sänkt prognosen, och köpte någon insynsperson efteråt?")
    assert [(f.specialist, f.round) for f in ans.findings] == [("press", 1), ("insider", 2)]
    assert ans.plan.ran and ans.review.ran
    assert ans.supervisor.tokens_in == ans.plan.tokens_in + ans.review.tokens_in


def test_there_is_only_one_review_round(team):
    # The follow-up finds nothing too, and the supervisor is not asked again: the next
    # call on the lead model is the judge's.
    refuse = [final("NO_ANSWER\nInget.")]
    assistant, models = team(
        lead=[plan(reports="a?"), plan(press="b?")],
        press=refuse,
        reports=refuse,
    )
    ans = assistant.answer("Fråga?")
    assert not ans.answerable and ans.text == REFUSAL
    assert len(models["lead"].sent) == 2 and [f.specialist for f in ans.findings] == [
        "reports",
        "press",
    ]


def test_judge_combines_findings_and_keeps_their_sources(team):
    combined = "Alfa sänkte prognosen [P1]. Därefter köpte vd Anna Berg 2 000 aktier [I1]."
    assistant, models = team(
        lead=[
            plan(press="Har Alfa AB sänkt prognosen?", insider="Har ledningen i Alfa AB köpt?"),
            DONE,
            final(combined),
        ],
        press=PRESS_ANSWER,
        insider=INSIDER_ANSWER,
    )
    ans = assistant.answer("Sänkte Alfa prognosen, och handlade ledningen efteråt?")
    assert ans.answerable and ans.text == combined
    assert [(s.id, s.kind) for s in ans.citations] == [("P1", "press"), ("I1", "insider")]
    brief = models["lead"].sent[2][1].content  # what the judge was shown
    assert "[P1] Alfa AB, Alfa sänker prognosen, 2026-09-10" in brief and "[I1]" in brief
    assert ans.tokens_in == 50 + 50 + 400 + 400 + 300
    assert ans.judge.ran and ans.judge.tokens_in == 300 and ans.judge.latency_ms >= 0


def test_judge_answer_must_cite_what_the_specialists_cited(team):
    for text in ("Alfa sänkte prognosen och vd köpte aktier.", "Alfa sänkte prognosen [R7]."):
        assistant, _ = team(
            lead=[plan(press="a?", insider="b?"), DONE, final(text)],
            press=PRESS_ANSWER,
            insider=INSIDER_ANSWER,
        )
        ans = assistant.answer("Fråga?")
        assert not ans.answerable and ans.text == REFUSAL and ans.citations == []


def test_judge_is_told_which_specialist_found_nothing(team):
    combined = "Anna Berg köpte 2 000 aktier [I1]. Källorna säger inget om utdelningen."
    assistant, models = team(
        lead=[plan(press="a?", insider="b?"), DONE, final(combined)],
        press=[search(query="utdelning"), final("NO_ANSWER\nInget om utdelning.")],
        insider=INSIDER_ANSWER,
    )
    ans = assistant.answer("Fråga?")
    assert ans.answerable and ans.text == combined and [s.id for s in ans.citations] == ["I1"]
    brief = models["lead"].sent[2][1].content
    assert "No finding from the press specialist." in brief
    assert "Inget om utdelning" not in brief  # uncited text never reaches the judge


def test_refusal_when_no_specialist_can_answer(team):
    refuse = [search(query="x"), final("NO_ANSWER\nSaknas.")]
    assistant, _ = team(lead=[plan(press="a?", reports="b?"), DONE], press=refuse, reports=refuse)
    ans = assistant.answer("Fråga?")
    assert not ans.answerable and ans.text == REFUSAL


def test_a_broken_plan_falls_back_to_asking_everyone_with_the_question(team):
    refuse = [final("NO_ANSWER")]
    for broken in (plan(), plan(weather="Blir det regn?"), None):
        assistant, models = team(lead=[broken, DONE], press=refuse, reports=refuse, insider=refuse)
        ans = assistant.answer("Ursprunglig fråga")
        assert sorted(f.specialist for f in ans.findings) == ["insider", "press", "reports"]
        assert models["insider"].sent[0][1].content == "Ursprunglig fråga"


def test_as_of_reaches_every_specialist(team):
    assistant, models = team(
        lead=[plan(press="Har Alfa AB sänkt prognosen?", insider="Hur många affärer?"), DONE],
        press=[search(query="Alfa sänker prognosen"), final("NO_ANSWER")],
        insider=[
            tool_call("query_trades", sql="SELECT COUNT(*) AS n FROM trades"),
            final("NO_ANSWER"),
        ],
    )
    assistant.answer("Fråga?", as_of="2026-06-30")
    assert "2026-09-10" not in models["press"].sent[1][-1].content
    assert '"n": 1' in models["insider"].sent[1][-1].content


def test_a_single_specialist_needs_no_supervisor_and_no_judge(retriever):
    lead = ScriptedModel()
    assistant = MultiAgent([PressSpecialist(retriever, ScriptedModel(*PRESS_ANSWER))], lead)
    ans = assistant.answer("Har Alfa sänkt prognosen?")
    assert ans.answerable and lead.sent == []
    assert not ans.supervisor.ran and not ans.judge.ran


def test_every_writer_is_told_the_users_language_also_when_the_task_is_in_another(team):
    assistant, models = team(
        lead=[
            plan(press="Has Alfa AB lowered its forecast?", insider="Did Anna Berg buy shares?"),
            DONE,
            final("Alfa sänkte prognosen [P1]."),
        ],
        press=PRESS_ANSWER,
        insider=INSIDER_ANSWER,
    )
    assistant.answer("Sänkte Alfa prognosen, och köpte vd aktier under året?")
    rule = "The user writes in Swedish. Write your whole reply in Swedish"
    assert rule in models["press"].sent[0][0].content
    assert rule in models["insider"].sent[0][0].content
    assert rule in models["lead"].sent[2][0].content  # the judge
