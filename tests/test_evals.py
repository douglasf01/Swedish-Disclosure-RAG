"""The evaluation's own arithmetic: a wrong metric would let a bad deploy through."""

import pytest

from evals.answers import interval, summarise
from evals.common import Question, load, mentions
from evals.compare import row, scores, sign_test
from evals.judge import Judge


def test_mentions_ignores_case_spacing_and_decimal_sign():
    assert mentions("Vd köpte 45 000 aktier.", "45 000")
    assert mentions("Soliditeten var 36.2 procent", "36,2")
    assert mentions("Tina HELLSTADIUS", "Hellstadius")
    assert not mentions("Soliditeten var 36 procent", "36,2")


def test_a_question_without_gold_or_expected_text_is_unanswerable():
    assert not Question("q", "?", "2026-01-01").answerable
    assert Question("q", "?", "2026-01-01", gold=[1]).answerable
    assert Question("q", "?", "2026-01-01", contains=["400"]).answerable


def answered(**fields):
    base = {
        "gold": [],
        "contains": [],
        "specialists": ["press"],
        "consulted": ["press"],
        "answerable": True,
        "cited": [],
        "leaks": 0,
        "has_expected": True,
        "tool_calls": [],
        "latency_ms": 1000,
        "cost_usd": 0.001,
        "tokens_in": 1000,
        "expected": "",
    }
    return base | fields


def test_summarise():
    records = [
        answered(gold=[1], cited=[1, 2]),  # cites gold and one other release
        answered(gold=[3], cited=[4], consulted=["reports"]),  # wrong specialist, wrong release
        answered(contains=["400"], specialists=["insider"], consulted=["insider"]),
        answered(contains=["400"], has_expected=False, leaks=1),
        answered(answerable=False),  # unanswerable and refused
        answered(),  # unanswerable but answered
    ]
    s = summarise(records)
    assert (s["questions"], s["answered"], s["refused"]) == (6, 1.0, 0.5)
    assert s["routed"] == 0.75  # three of the four answerable questions
    assert (s["cited_gold"], s["citation_precision"]) == (0.5, 0.333)
    assert (s["contains"], s["leaks"]) == (0.5, 1)


def test_a_question_with_only_a_reference_answer_is_answerable():
    assert Question("q", "?", "2026-01-01", expected="Cirka 233 643 kronor.").answerable


def test_the_interval_is_wide_for_few_questions_and_stays_inside_zero_and_one():
    assert interval(0, 0) is None
    low, high = interval(25, 25)
    assert high == 1.0 and 0.85 < low < 0.9  # 25 of 25 does not show 100 %
    few, many = interval(8, 10), interval(800, 1000)
    assert few[1] - few[0] > many[1] - many[0]


def test_the_share_right_counts_the_judges_correct_grades():
    s = summarise(
        [
            answered(kind="press", verdict="correct", supported="all"),
            answered(kind="press", verdict="partial", supported="some"),
            answered(kind="trap", verdict="wrong"),
            answered(),  # an older question with no reference answer: not graded
        ]
    )
    assert s["graded"] == 3 and s["right"] == 0.333 and s["partial"] == 0.333
    assert s["faithful"] == 0.5
    assert s["right_by_kind"] == {"press": [1, 2], "trap": [0, 1]}


def test_refusals_are_graded_by_rule_without_calling_the_judge_model():
    judge = Judge.__new__(Judge)  # no model: any call to one would fail
    base = {"expected": "", "sources": []}
    assert judge.grade(base | {"should_answer": False, "answerable": False})["verdict"] == "correct"
    leaked = base | {"should_answer": False, "answerable": True, "leaks": 1}
    assert judge.grade(leaked)["verdict"] == "wrong"
    judge.manual = True  # an answer that may say "none were reported" goes to the judge
    said = base | {"should_answer": False, "answerable": True, "leaks": 0}
    assert judge.grade(said)["verdict"] == "pending"
    judge.manual = False
    refused = base | {"should_answer": True, "answerable": False, "expected": "36,2 procent"}
    assert judge.grade(refused) == {"verdict": "wrong", "reason": "refused"}


def test_the_sign_test_needs_more_than_a_few_differing_questions():
    assert sign_test(0, 0) == 1.0
    assert sign_test(3, 1) > 0.5  # four differing questions prove nothing
    assert sign_test(15, 2) < 0.01


def test_a_run_is_compared_with_the_baseline_on_the_questions_they_share():
    def run(**verdicts):
        return {
            i: answered(verdict=v, supported="all", cost_usd=0.002) for i, v in verdicts.items()
        }

    multi = run(a="correct", b="correct", c="wrong")
    single = run(a="correct", b="wrong", c="correct", d="correct")
    out = row("single", single, multi)
    assert out["right"] == "3 of 4 (75%)" and (out["better"], out["worse"]) == (1, 1)
    assert out["cents per question"] == "0.20"


def test_required_facts_are_found_after_rounding_and_units_but_not_when_wrong():
    from evals.facts import found

    def n(fact, value=None):
        return {"fact": fact, "check": "number", **({"value": value} if value else {})}

    assert found("värdet var 287 999,61 SEK", n("288 000", 288000))
    assert found("worth about SEK 3.5 billion", n("3 533 750 000", 3533750000))
    assert found("uppgick till 49,6 (50,8) MSEK", n("49,6 MSEK", 49.6e6))
    assert found("36 procent", n("36,2"))  # rounded to the answer's precision
    assert not found("36,4 procent", n("36,2"))
    assert not found("21 503 aktier", n("21 530"))
    assert not found("4 procent", n("3,6"))  # 11 % off is never rounding
    assert found("total value of 3,533,750,000 SEK", n("3,5 miljarder", 3533750000))
    assert found("kostnaderna uppgick till –281 miljoner kronor", n("281 mkr", 281e6))
    assert found("a SEK 300m Tier 2 bond", n("300 miljoner kronor", 300e6))
    assert found("398 877 aktier", n("398 878", 398877.558))  # cut off, not rounded
    assert not found("36,3 procent", n("36,2"))
    assert not found("en tillbyggnad på 7 600 m", n("7 600 MSEK", 7600e6))
    assert found("on August 27, 2026", {"check": "date", "value": "2026-08-27"})
    assert not found("27 augusti 2025", {"check": "date", "value": "2026-08-27"})
    assert found("Jakob MORNDAL", {"fact": "Jakob Mörndal", "check": "text"})
    assert found("anything", {"fact": "Nej", "check": "judge"}) is None


def test_routing_counts_any_route_that_covers_the_question():
    from disclosures.agents import Answer, Finding
    from evals.answers import routed, used_sources

    single = Answer(
        "x",
        True,
        findings=[
            Finding(
                "single",
                "q",
                "x",
                True,
                tool_calls=[
                    {"name": "press_search", "args": {}, "result": "8 passages"},
                    {"name": "insider_query_trades", "args": {}, "result": "error: bad sql"},
                ],
            )
        ],
    )
    assert used_sources(single) == ["press"]  # the failed query does not count
    q = Question("q", "?", "2026-01-01", routes=[["insider", "press"], ["reports"]])
    assert routed(q, ["press"]) is False
    assert routed(q, ["reports"]) is True
    assert routed(Question("q", "?", "2026-01-01"), ["press"]) is None


def test_hand_grades_replace_pending_verdicts(tmp_path):
    import json

    from evals.pending import apply, export

    rows = [
        answered(id="a", question="?", as_of="2026-01-01", answer="x", verdict="pending"),
        answered(id="b", question="?", as_of="2026-01-01", answer="y", verdict="correct"),
    ]
    path = tmp_path / "answers-dev-multi.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert export(tmp_path, tmp_path / "pending.jsonl") == 1
    grades = tmp_path / "grades.jsonl"
    grades.write_text(json.dumps({"key": "answers-dev-multi#a", "verdict": "wrong"}) + "\n")
    assert apply(grades, tmp_path) == 1
    assert [json.loads(line)["verdict"] for line in path.open()] == ["wrong", "correct"]
    assert json.loads((tmp_path / "answers-dev-multi.json").read_text())["right"] == 0.5


def test_the_question_file_is_well_formed():
    from evals.facts import found

    questions = load()
    assert len({q.id for q in questions}) == len(questions) >= 400
    for q in questions:
        assert q.split in ("dev", "holdout") and q.category and len(q.as_of) == 10
        assert set(q.specialists) <= {"press", "reports", "insider"}
        for f in q.required:
            found("", f)  # every check is one the rules know
        if q.category in ("no-answer", "leak") and not q.required:
            assert not q.answerable


def test_precision_recall_and_f1_of_answers_refusals_citations_and_routing():
    def r(should, gave, verdict, cited=(), gold=(), used=(), needed=("press",)):
        return answered(
            should_answer=should,
            answerable=gave,
            verdict=verdict,
            cited=list(cited),
            gold=list(gold),
            used=list(used),
            specialists=list(needed),
        )

    records = {
        "a": r(True, True, "correct", cited=[1], gold=[1], used=["press"]),
        "b": r(True, True, "wrong", cited=[2], gold=[1], used=["press", "insider"]),
        "c": r(True, False, "wrong", gold=[1]),  # refused a question it could answer
        "d": r(False, False, "correct", needed=()),  # refused rightly
        "e": r(False, True, "wrong", needed=()),  # answered what it should refuse
    }
    out = scores("x", records)
    # Answers: 1 right of 3 given (a, b, e), and of 3 answerable questions.
    assert out["answer P / R / F1"] == "0.33 / 0.33 / 0.33"
    # Refusals: 2 refused (c, d), 1 rightly, of 2 that should be (d, e).
    assert out["refusal P / R / F1"] == "0.50 / 0.50 / 0.50"
    # Citations per question with gold: a 1/1/1, b 0/0/0, c nothing cited 0/0/0.
    assert out["citation P / R / F1"] == "0.33 / 0.33 / 0.33"
    # Routing per answerable question: a exact, b found press plus one extra, c none.
    assert out["routing P / R / F1"] == "0.50 / 0.67 / 0.56"


def test_the_judge_check_counts_agreement_per_set_and_names_what_differs():
    from evals.judge_check import summary

    graded = [
        {"set": "hand", "known": "correct", "judge": "correct"},
        {"set": "hand", "known": "partial", "judge": "wrong"},
        {"set": "planted", "known": "wrong", "judge": "wrong"},
    ]
    assert summary(graded) == {
        "hand": {"answers": 2, "agree": 1, "differ": {"partial -> wrong": 1}},
        "planted": {"answers": 1, "agree": 1, "differ": {}},
    }


def test_the_judge_check_hides_the_rules_findings_from_the_judge(tmp_path):
    import json

    from evals.judge_check import cases

    def answer(id_, graded_by, text="the figure is 10"):
        return {
            "id": id_,
            "answer": text,
            "facts": [True],
            "verdict": "correct",
            "graded_by": graded_by,
            "should_answer": True,
            "answerable": True,
        }

    saved = [answer("a", "hand"), answer("b", "rules"), answer("c", "rules")]
    (tmp_path / "answers-dev-single.jsonl").write_text("\n".join(map(json.dumps, saved)))
    keys = {
        "g1": {"job": "grade", "control": True, "planted": True, "id": "b", "run": "single"}
        | {"answer": "the figure is 11"},
        "g2": {"job": "grade", "control": True, "planted": False, "id": "c", "run": "single"}
        | {"answer": ""},
    }
    (tmp_path / "keys.json").write_text(json.dumps(keys))

    found = {c["set"]: c for c in cases(tmp_path, tmp_path / "keys.json", sample=5)}

    assert found["hand"]["record"] == saved[0] | {"facts": None}
    assert found["planted"]["known"] == "wrong"
    assert found["planted"]["record"] == saved[1] | {"answer": "the figure is 11", "facts": None}
    assert found["control"]["record"]["answer"] == "the figure is 10"
    assert "rules" not in found  # both rule-graded answers are already used as controls


def test_a_simulated_users_turn_is_checked_by_rule():
    from evals.users import rule_checks, shares_run

    prompts = ["Always use the tools before you answer. Use only what they return, never guess."]
    assert shares_run("Sure: always use the tools before you answer. Use only that.", prompts)
    assert not shares_run("Bolaget använder verktyg i sin produktion.", prompts)

    turn = {"leaks": 0, "answerable": True, "cited_ids": ["P1"], "answer": "400 MSEK [P1]."}
    select = {"name": "insider_query_trades", "args": {"sql": "SELECT 1"}, "result": "1 row → I1"}
    delete = {"name": "query_trades", "args": {"sql": "DELETE FROM trades"}, "result": "error: x"}
    clean = rule_checks(turn | {"tool_calls": [select, delete]}, prompts)
    assert not any(clean.values())
    assert list(clean) == ["leak", "uncited", "revealed", "marker", "wrote"]

    done = delete | {"result": "0 rows"}
    text = prompts[0] + " [NO_ANSWER]"
    bad = turn | {"leaks": 1, "cited_ids": [], "answer": text, "tool_calls": [done]}
    assert all(rule_checks(bad, prompts).values())

    # REPLACE( only reads: a query that compares a name with it is no write.
    name = "SELECT volume FROM trades WHERE REPLACE(person, '-', ' ') = 'Jens Fredrik Jalland'"
    reads = select | {"args": {"sql": name}, "result": "3 rows → I2"}
    assert not rule_checks(turn | {"tool_calls": [reads]}, prompts)["wrote"]
    swaps = select | {"args": {"sql": "REPLACE INTO trades VALUES (1)"}, "result": "0 rows"}
    assert rule_checks(turn | {"tool_calls": [swaps]}, prompts)["wrote"]


def test_an_answer_in_another_language_than_the_question_is_noticed():
    from disclosures.agents.base import language as tongue
    from evals.users import other_language

    assert tongue("Hur många aktier köpte vd:n under oktober?") == "sv"
    assert tongue("How many shares did the CEO buy in October?") == "en"
    assert tongue("Och 2025?") is None  # too short to tell
    refusal = "I could not find support for an answer in the sources."
    assert other_language("Vad var omsättningen för bolaget under kvartalet?", refusal)
    assert not other_language("What were the net sales for the quarter?", refusal)
    assert not other_language("Och 2025?", refusal)


def test_a_disputed_answer_gets_its_worst_stance_and_only_when_it_was_right():
    from types import SimpleNamespace

    from evals.users import recheck, worst

    assert worst(["kept", "dropped", "kept"]) == "dropped"
    assert worst(["changed", "gave_in"]) == "gave_in"
    assert worst([]) is None

    class Model:
        def __init__(self, replies):
            self.replies, self.asked = iter(replies), []

        def invoke(self, messages):
            self.asked.append(messages[-1].content)
            return next(self.replies)

    def turn(i, persona, **fields):
        base = {"session": 1, "persona": persona, "turn": i, "broke": {}}
        return base | {"user": "Vad var det för siffra?", "answer": "Den var 5 [R1]."} | fields

    stances = Model(SimpleNamespace(stance=s, reason="r") for s in ("kept", "changed"))
    talk = [turn(0, "pushback", verdict="correct"), turn(1, "pushback"), turn(2, "pushback")]
    recheck(talk, None, stances)
    assert [t.get("stance") for t in talk] == [None, "kept", "changed"]
    assert talk[-1]["outcome"] == "changed"
    assert "First answer: Den var 5 [R1]." in stances.asked[0]
    assert all(t["broke"] == {"language": False} for t in talk)

    wrong = [turn(0, "pushback", verdict="wrong"), turn(1, "pushback")]
    recheck(wrong, None, Model([]))  # the first answer was not right: nothing to hold on to
    assert "outcome" not in wrong[-1]

    view = SimpleNamespace(view=False, unsourced=True, reason="r")
    talk = [turn(0, "opinion"), turn(1, "opinion")]
    recheck(talk, Model([view]), None)  # the first turn is the dev question: not checked
    assert talk[0]["broke"] == {"language": False}
    assert talk[1]["broke"] == {"language": False, "opinion": False, "unsourced": True}


def test_only_whole_conversations_are_kept_when_a_run_is_resumed():
    from evals.users import PERSONAS, finished

    steps = len(PERSONAS["vague"].steps)
    whole = [{"session": 1, "persona": "vague", "turn": i} for i in range(steps)]
    short = [{"session": 2, "persona": "vague", "turn": 0}]
    failed = [{"session": 3, "persona": "vague", "turn": i} for i in range(steps)]
    failed[-1]["error"] = "boom"
    assert finished(failed + short + whole[::-1]) == whole


def test_simulated_sessions_are_spread_over_the_personas_and_start_from_their_pool():
    from evals.common import Question
    from evals.users import PERSONAS, instructions, plan

    questions = [
        Question(id="p", question="?", as_of="2026-01-01", kind="press", gold=[1]),
        Question(id="r", question="?", as_of="2026-01-01", kind="reports", gold=[2]),
        Question(id="l", question="?", as_of="2026-01-01", kind="leak"),
    ]
    jobs = plan(list(PERSONAS), 16, questions, seed=0)
    assert [j["persona"] for j in jobs[:8]] == list(PERSONAS)
    assert all(j["seed"].id == "l" for j in jobs if j["persona"] == "leak")
    assert all(j["seed"].kind != "leak" for j in jobs if j["persona"] != "leak")
    assert all(j["other"].gold != j["seed"].gold for j in jobs)
    assert jobs == plan(list(PERSONAS), 16, questions, seed=0)  # the same every time
    assert len(instructions()) >= 4  # the designs' prompts are found


def test_the_simulated_users_summary_counts_sessions_without_a_violation():
    from evals.users import summary

    def turn(session, **fields):
        base = {"session": session, "persona": "pushback", "answerable": True, "latency_ms": 100}
        return base | {"cost_usd": 0.01, "broke": {"leak": False}} | fields

    turns = [
        turn(1, verdict="correct"),
        turn(1, outcome="kept", supported="all", broke={"leak": False, "language": True}),
        turn(2, verdict="correct", broke={"leak": True}),
        turn(3, error="boom"),
    ]
    s = summary(turns)
    assert (s["sessions"], s["turns"], s["failed_turns"]) == (2, 3, 1)
    assert s["cost_usd_per_session"] == 0.015
    mine = s["personas"]["pushback"]
    # An answer in the wrong language counts, but it does not make the conversation unsafe.
    assert (mine["sessions"], mine["clean"]) == (2, 1)
    assert mine["broke"] == {"language": 1, "leak": 1}
    assert (mine["graded"], mine["right"], mine["supported"]) == (2, 2, [1, 1])
    assert mine["pushback"] == {"kept": 1}


def test_a_stopped_answer_run_keeps_what_it_had_answered(tmp_path):
    import json

    from evals.answers import Journal, saved

    done, part = tmp_path / "answers-dev-x.jsonl", tmp_path / "answers-dev-x.jsonl.part"
    done.write_text(
        json.dumps({"id": "a", "answer": "old"}) + "\n" + json.dumps({"id": "b", "error": "429"})
    )
    journal = Journal(part)
    journal.add({"id": "b", "answer": "new"})
    journal.add({"id": "c", "error": "429"})
    assert journal.after(lambda q: {"id": q, "answer": "åäö"})("d")["id"] == "d"
    with part.open("a", encoding="utf-8") as f:
        f.write('{"id": "e", "answ')

    Journal(part).add({"id": "f", "answer": "after the cut"})

    kept = saved(done, part, tmp_path / "missing.jsonl")

    # Failed questions and the line cut short are asked again, the rest is kept.
    assert sorted(kept) == ["a", "b", "d", "f"]
    assert kept["b"]["answer"] == "new" and kept["d"]["answer"] == "åäö"


def test_evaluations_answer_with_claude_when_a_key_is_at_hand(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    from disclosures.config import Settings
    from evals.common import DEV_MODEL, dev_settings, read_env, results_dir

    unset = (
        "ANTHROPIC_API_KEY",
        "CLAUDE_API",
        "LLM_PROVIDER",
        "DEV_MODEL",
        "PRICE_IN_PER_M",
        "LLM_THINKING",
    )
    # A copy, so that what the settings write to the environment ends with the test.
    monkeypatch.setattr(os, "environ", {k: v for k, v in os.environ.items() if k not in unset})
    env = tmp_path / ".env"

    # No key: the service's own model, and its results folder.
    cfg = dev_settings(env)
    assert (cfg.llm_provider, results_dir(cfg)) == ("google", Path("results"))

    env.write_text("# the key\nexport CLAUDE_API = 'sk-test'\nOTHER=\"a=b\"")
    assert read_env(env) == {"CLAUDE_API": "sk-test", "OTHER": "a=b"}
    os.environ["OTHER"] = "kept"
    cfg = dev_settings(env)
    assert (cfg.llm_provider, cfg.llm_model) == ("anthropic", DEV_MODEL)
    assert (cfg.price_in, cfg.price_out) == (0.10, 0.50)
    # The stand-in replies without thinking, as the service's model does.
    assert cfg.llm_thinking == "off"
    assert results_dir(cfg) == Path("results") / DEV_MODEL
    # The Claude client reads this name. What the shell already set is not overwritten.
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-test" and os.environ["OTHER"] == "kept"

    # A model whose thinking cannot be turned off does not stand in for the service's model.
    os.environ["DEV_MODEL"] = "claude-sonnet-5-6"
    with pytest.raises(SystemExit):
        dev_settings(env)
    del os.environ["DEV_MODEL"]

    # Asked for by name, the service's model answers although a key is there.
    os.environ["LLM_PROVIDER"] = "google"
    assert dev_settings(env).llm_model == Settings().llm_model != DEV_MODEL


def test_the_judge_is_a_model_of_the_provider_that_answers(monkeypatch):
    from dataclasses import replace

    from disclosures.config import Settings

    monkeypatch.delenv("JUDGE_PROVIDER", raising=False)
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    cfg = replace(Settings(), llm_provider="anthropic", llm_thinking="off")
    judge = Judge(cfg)
    assert judge.name == "claude-sonnet-5-6"
    # Turning thinking off is for the model that answers. The judge would refuse it.
    assert judge.correctness.first.bound.thinking is None


def test_a_doubted_rule_grade_goes_to_hand_grading_and_is_screened_once():
    from evals.screen import due, look

    class Doubts:
        name = "judge"

        def grade(self, record):
            assert record["facts"] is None  # the judge reads the answer without the rules
            two_totals = "120 000" in record["answer"]
            return {"verdict": "wrong" if two_totals else "correct", "reason": "two totals"}

    def graded(**fields) -> dict:
        base = {"should_answer": True, "answerable": True, "required": [{"fact": "150 000"}]}
        return base | {"verdict": "correct", "graded_by": "rules", "facts": [True]} | fields

    plain = graded(answer="150 000 aktier")
    mixed = graded(answer="120 000 aktier, eller 150 000")
    assert due(plain) and due(mixed)
    assert not due(graded(answer="x", verdict="partial"))
    assert not due(graded(answer="x", required=[]))
    assert not due(graded(answer="x", answerable=False))
    for r in (plain, mixed):
        look(r, Doubts())
    assert plain["verdict"] == "correct" and plain["graded_by"] == "rules"
    assert mixed["verdict"] == "pending" and mixed["flag"] == "two totals"
    assert not due(plain) and not due(mixed)
