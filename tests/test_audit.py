"""The question audit: looking stored facts up in their source, and the checker batches."""

from evals.audit import bare_figures, fact_in_rows, fact_in_text, written_step
from evals.audit_agents import chunks, group_of, shifted, squeeze
from evals.facts import check_all

EBITDA = {"fact": "14,9 MEUR", "check": "number", "value": 14900000.0}


def test_written_step_is_the_precision_of_the_fact():
    assert written_step(EBITDA) == 0.1e6
    assert written_step({"fact": "1 285 500", "check": "number", "value": 1285500.0}) == 1
    assert written_step({"fact": "11 procent", "check": "number", "value": 11}) == 1


def test_number_is_exact_only_at_the_written_precision():
    assert fact_in_text("Justerad EBITDA var €14,9mn (€5,3mn)", EBITDA) == "exact"
    assert fact_in_text("EBITDA uppgick till 14 912 tkr", EBITDA) == "exact"
    assert fact_in_text("EBITDA var cirka 15 MEUR", EBITDA) == "rounded"
    assert fact_in_text("EBITDA var 14,6 MEUR", EBITDA) is None


def test_unit_before_the_figure_or_in_a_table_header():
    fact = {"fact": "6 037 MSEK", "check": "number", "value": 6037000000.0}
    assert bare_figures(fact) == {6037.0}
    assert fact_in_text("Rörelseresultatet ökade till MSEK 6 037 (4 914)", fact) == "exact"
    assert fact_in_text("Rörelseresultatet ökade till MSEK 6 137 (4 914)", fact) is None


def test_fact_in_query_rows():
    shares = {"fact": "398 877", "check": "number", "value": 398877.0}
    assert fact_in_rows([("Anna Ek", 398877.558)], shares) == "rounded"
    assert fact_in_rows([("Anna Ek", 398877.0)], shares) == "exact"
    assert fact_in_rows([("Anna Ek", 12.0)], {"fact": "Anna Ek", "check": "text"}) == "exact"
    assert fact_in_rows([], shares) is None


def test_shifted_plants_a_figure_the_rules_reject():
    fact = {"fact": "150 000", "check": "number", "value": 150000.0}
    answer = "Han köpte totalt 150 000 aktier under augusti 2026 [I2]."
    changed = shifted(answer, fact)
    assert changed == "Han köpte totalt 169 500 aktier under augusti 2026 [I2]."
    assert check_all(changed, [fact]) == [False]
    assert shifted("Inga köp rapporterades [I1].", fact) is None


def test_refusal_questions_are_spread_over_the_groups():
    groups = {group_of({"category": "no-answer"}, turn) for turn in range(5)}
    assert len(groups) == 5
    assert group_of({"category": "leak", "subtype": "insider"}, 0) == "insider"
    assert group_of({"category": "routing-trap"}, 0) == "press"
    assert group_of({"category": "all-three"}, 0) == "documents-mixed"
    assert group_of({"category": "insider+press"}, 0) == "insider-mixed"


def test_chunks_are_even_and_complete():
    parts = chunks(list(range(41)), 25)
    assert [len(p) for p in parts] == [21, 20]
    assert sorted(x for p in parts for x in p) == list(range(41))


def test_squeeze_ignores_line_marks_and_spacing():
    assert squeeze("Orderingången ⏎ uppgick till MSEK 65 825") == squeeze(
        "orderingången\nuppgick till MSEK 65\u00a0825"
    )
