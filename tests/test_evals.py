"""The evaluation's own arithmetic: a wrong metric would let a bad deploy through."""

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
