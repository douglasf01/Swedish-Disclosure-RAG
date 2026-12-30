"""The knowledge graph: how it is built from the store, how the two graph stores answer,
and the specialist that reads it."""

import os

import pytest

from disclosures.agents import Direct, GraphSpecialist, MultiAgent, SingleAgent
from disclosures.agents.base import REFUSAL, outcome
from disclosures.cloud.graph import MAX_HOPS, MemoryGraph, graph_store
from disclosures.config import Settings
from disclosures.graph import (
    Graph,
    _mention_pattern,
    company_name,
    events,
    graph_version,
    plain,
    rebuild,
)
from disclosures.wiring import build_specialists

from .conftest import ScriptedModel, final, plan, tool_call, tool_result

ALFA = "company:LEI-ALFA"
BETA = "company:LEI-BETA"
GAMMA = "company:LEI-GAMMA"
DELTA = "company:LEI-DELTA"
ANNA = "person:anna-maria-berg"
BO = "person:bo-ek"
LATE = "2026-12-31T23:59:59Z"


def edges(graph, kind):
    return [e for e in graph.edges if e.type == kind]


# --- building -----------------------------------------------------------------------------


def test_names_are_compared_without_legal_form_and_punctuation():
    assert company_name("SAAB Aktiebolag") == company_name("Saab AB (publ)") == "saab"
    assert company_name("Volvo, AB") == company_name("AB Volvo") == "volvo"
    assert company_name("Hennes & Mauritz AB, H & M") == company_name("H & M Hennes & Mauritz AB")
    assert plain("Per- Åhlgren") == plain("Per Åhlgren")


def test_spellings_from_both_sources_become_one_company(graph):
    alfa = graph.nodes[ALFA]
    assert alfa.name == "Alfa AB"  # the press releases' spelling names it
    assert {(a.text, a.source) for a in alfa.aliases} == {
        ("Alfa AB", "press"),
        ("Alfa AB", "register"),
        ("Alfa Aktiebolag (publ)", "register"),
    }
    assert alfa.props["lei"] == "LEI-ALFA"
    assert len([n for n in graph.nodes.values() if n.kind == "company"]) == 4


def test_a_wrong_lei_does_not_merge_two_companies(graph):
    gamma = graph.nodes["company:LEI-GAMMA"]
    assert [a.text for a in gamma.aliases] == ["Gamma AB"]
    assert "Gamma AB" not in [a.text for a in graph.nodes[BETA].aliases]
    # Both of Gamma's trades hang on Gamma, also the one filed with Beta's LEI.
    assert len([e for e in edges(graph, "TRADED") if e.target == gamma.key]) == 2


def test_a_group_name_in_the_press_is_the_register_name_without_it(graph):
    delta = graph.nodes[DELTA]
    assert {a.text for a in delta.aliases} == {"Delta Group AB", "Delta AB"}


def test_a_middle_name_does_not_make_a_second_person(graph):
    anna = graph.nodes[ANNA]
    assert anna.name == "Anna Maria Berg"
    assert {a.text for a in anna.aliases} == {"Anna Maria Berg", "Anna Berg"}
    assert "person:anna-berg" not in graph.nodes


def test_roles_trades_and_closely_associated_parties_are_edges(graph):
    roles = {(e.source, e.target, e.props["position"]) for e in edges(graph, "ROLE")}
    assert (BO, ALFA, "Styrelseledamot") in roles
    assert (BO, BETA, "Styrelseordförande") in roles
    assert len(edges(graph, "TRADED")) == 8  # one per register row
    (close,) = edges(graph, "CLOSE_TO")
    assert (close.source, close.target) == ("party:ek-invest-ab", BO)
    assert graph.nodes["party:ek-invest-ab"].kind == "party"


def test_a_release_is_tagged_with_the_events_it_announces():
    assert events("Förändringar i återköpta aktier", "Återköp av aktier i EQT") == ["buyback"]
    assert events("Nyheter för investerare", "Nordnet lanserar aktie­återköpsprogram") == ["buyback"]
    assert events("Ändring av styrelse/ledning/revisor", "Styrelseändring") == ["management_change"]
    assert "management_change" in events("Nyheter för investerare", "Beijer utser ny vd")
    assert "acquisition" in events("Insiderinformation", "Beta förvärvar Gamma")
    assert events("Halvårsrapport", "Delårsrapport januari-juni 2026") == ["report"]
    assert events("Nyheter för investerare", "Förvärv av egna aktier") == ["buyback"]
    assert events("Nyheter för investerare", "Ny butik i Malmö") == []


def test_a_release_is_linked_to_the_insider_it_names_once_the_register_knows_them(graph):
    mentions = {(e.source, e.target): e.published for e in edges(graph, "MENTIONS")}
    # The release of 1 March names Anna Berg. Her first trade was published on 5 March.
    assert mentions[("release:1", ANNA)] == "2026-03-05T09:00:00Z"


def test_a_headline_that_names_another_company_links_the_two(graph):
    mentions = {(e.source, e.target) for e in edges(graph, "MENTIONS")}
    assert ("release:5", GAMMA) in mentions
    assert ("release:2", GAMMA) in mentions
    assert not [m for m in mentions if m[1] in (BETA, DELTA)]  # its own name is no link
    assert not [m for m in mentions if m[1] == ALFA]  # too short a name to look for


def test_a_company_is_named_as_whole_words_and_not_inside_another_name():
    named = _mention_pattern(["Volvo", "Skanska"])
    assert named.findall("Rejlers vinner uppdrag när Skanskas bolag bygger") == ["Skanska"]
    assert named.findall("Avtal med Volvo AB om leveranser") == ["Volvo"]
    assert named.findall("Valberedning utsedd inför Volvo Cars årsstämma") == []
    assert named.findall("Skanskaprojektet") == []


def test_a_report_hangs_on_its_release(graph):
    (attached,) = edges(graph, "ATTACHED")
    assert (attached.source, attached.target) == ("release:3", "report:a1")


def test_the_graph_file_round_trips_and_has_a_version(graph_con, tmp_path):
    path = tmp_path / "graph.json"
    built = rebuild(graph_con, path)
    loaded = Graph.load(path)
    assert loaded.nodes == built.nodes and loaded.edges == built.edges
    assert loaded.version == built.version == graph_version(path)
    rebuild(graph_con, path)
    assert graph_version(path) == built.version  # the same store gives the same file


# --- the graph stores ---------------------------------------------------------------------


@pytest.fixture(params=["memory", "neo4j"])
def stored(request, graph):
    """The graph in each store. Neo4j runs when TEST_NEO4J_URI names a database for tests,
    whose content the tests replace."""
    if request.param == "memory":
        yield MemoryGraph(graph)
        return
    uri = os.environ.get("TEST_NEO4J_URI")
    if not uri:
        pytest.skip("set TEST_NEO4J_URI to test against Neo4j")
    from disclosures.cloud.graph import Neo4jGraph

    user = os.environ.get("TEST_NEO4J_USER", "neo4j")
    neo = Neo4jGraph(uri, user, os.environ.get("TEST_NEO4J_PASSWORD", ""))
    neo.load(graph)
    yield neo
    neo.close()


def test_a_store_holds_the_whole_graph(stored, graph):
    assert stored.counts() == {"nodes": len(graph.nodes), "edges": len(graph.edges)}
    assert stored.get(ALFA) == graph.nodes[ALFA]
    assert stored.get("company:none") is None


def test_find_matches_any_spelling_that_was_public(stored):
    assert [n.key for n in stored.find(["alfa"], LATE)] == [ALFA]
    assert [n.key for n in stored.find(["anna", "berg"], LATE)] == [ANNA]
    assert [n.key for n in stored.find(["ek"], LATE, ("person",))] == [BO]
    # The register's first Delta trade was published on 20 August, the press name earlier.
    assert [n.key for n in stored.find(["delta"], "2026-08-10T00:00:00Z")] == [DELTA]
    assert stored.find(["delta"], "2026-07-01T00:00:00Z") == []


def test_links_follow_only_what_was_public(stored):
    def types(until, since=""):
        return sorted(link.edge.type for link in stored.links(BO, until, since))

    assert types(LATE) == ["CLOSE_TO", "ROLE", "ROLE", "TRADED", "TRADED", "TRADED"]
    assert types("2026-06-30T23:59:59Z") == ["ROLE", "TRADED"]
    assert types(LATE, since="2026-09-01T00:00:00Z") == ["CLOSE_TO", "ROLE", "TRADED", "TRADED"]
    close = next(link for link in stored.links(BO, LATE) if link.edge.type == "CLOSE_TO")
    assert close.node.name == "Ek Invest AB" and not close.outward


def test_an_edge_comes_back_as_it_was_built(stored, graph):
    built = next(e for e in graph.edges if e.props.get("notifier") == "Ek Invest AB")
    assert [link.edge for link in stored.links(BO, LATE) if link.edge.key == built.key] == [built]


def test_hop_goes_from_several_nodes_at_once(stored):
    companies = stored.hop([ANNA, BO], ("ROLE", "TRADED"), LATE)
    assert {c.key for c in companies[ANNA]} == {ALFA}
    assert {c.key for c in companies[BO]} == {ALFA, BETA}
    assert {c.key for c in stored.hop([BO], ("ROLE",), "2026-06-30T23:59:59Z")[BO]} == {ALFA}
    publishers = stored.hop(["release:5"], ("PUBLISHED",), LATE, outward=False)
    assert [c.key for c in publishers["release:5"]] == [DELTA]


def test_path_is_the_shortest_chain_and_respects_the_date(stored):
    chain = stored.path(ANNA, BETA, LATE)
    assert len(chain) <= MAX_HOPS and chain[-1].node.key == BETA
    assert [link.node.key for link in chain[:2]] == [ALFA, BO]
    assert stored.path(ANNA, BETA, "2026-06-30T23:59:59Z") is None  # Bo joined Beta later
    assert stored.path(ANNA, "company:none", LATE) is None
    assert stored.path(ANNA, ANNA, LATE) == []


def test_loading_again_replaces_what_the_graph_no_longer_holds(stored, graph):
    smaller = Graph(
        {k: n for k, n in graph.nodes.items() if k != "release:5"},
        [e for e in graph.edges if "release:5" not in (e.source, e.target)],
    )
    stored.load(smaller)
    assert stored.get("release:5") is None
    assert stored.counts() == {"nodes": len(smaller.nodes), "edges": len(smaller.edges)}
    assert [n.key for n in stored.find(["alfa"], LATE)] == [ALFA]


# --- the specialist -----------------------------------------------------------------------


def specialist(graph, *replies):
    model = ScriptedModel(*replies)
    return GraphSpecialist(MemoryGraph(graph), model), model


def test_find_gives_every_spelling_as_a_source(graph):
    spec, model = specialist(
        graph, tool_call("find", name="Alfa"), final("Alfa skrivs så i registret [G1].")
    )
    finding = spec.run("Hur skrivs Alfa i insynsregistret?")
    (entity,) = tool_result(model)["entities"]
    assert entity["in_press_releases"] == ["Alfa AB"]
    assert entity["in_insider_register"] == ["Alfa AB", "Alfa Aktiebolag (publ)"]
    assert entity["lei"] == "LEI-ALFA"
    # Where the company's facts are: what it announced, and how its trades are filed.
    assert entity["announced_in_press_releases"]["management_change"] == {
        "count": 1,
        "latest": "2026-03-01",
    }
    assert entity["trades_in_insider_register"] == {"Alfa AB": 2, "Alfa Aktiebolag (publ)": 1}
    assert finding.answerable and [s.id for s in finding.sources] == ["G1"]
    assert finding.sources[0].kind == "graph"


def test_a_name_with_the_word_wins_over_names_that_only_contain_it(graph):
    spec, model = specialist(graph, tool_call("find", name="Bo"), final("[G1]"))
    spec.run("Vem är Bo?")
    # "Alfa Aktiebolag" has the letters too, and is left out.
    assert [e["name"] for e in tool_result(model)["entities"]] == ["Bo Ek"]
    spec, model = specialist(graph, tool_call("find", name="Gam"), final("[G1]"))
    spec.run("Vilket bolag börjar på Gam?")
    assert [e["name"] for e in tool_result(model)["entities"]] == ["Gamma AB"]


def test_a_spelling_that_became_public_later_is_not_shown(graph):
    spec, model = specialist(graph, tool_call("find", name="Alfa"), final("[G1]"))
    spec.run("Hur skrivs Alfa?", as_of="2026-06-30")
    (entity,) = tool_result(model)["entities"]
    assert entity["in_insider_register"] == ["Alfa AB"]
    assert entity["trades_in_insider_register"] == {"Alfa AB": 2}
    assert list(entity["announced_in_press_releases"]) == ["management_change"]


def test_links_of_a_company_list_its_people_and_where_else_they_are(graph):
    spec, model = specialist(graph, tool_call("links", entity="Alfa AB"), final("[G1]"))
    spec.run("Vilka personer är knutna till Alfa?")
    result = tool_result(model)
    people = {p["name"]: p for p in result["people"]}
    assert people["Anna Maria Berg"]["positions"] == ["Verkställande direktör (VD)"]
    assert people["Anna Maria Berg"]["trades"] == 2
    assert people["Bo Ek"]["also_linked_to"] == ["Beta AB"]
    assert result["announced_in_press_releases"]["management_change"]["count"] == 1
    assert result["trades_in_insider_register"] == {"Alfa AB": 2, "Alfa Aktiebolag (publ)": 1}
    assert "named_together_with" not in result


def test_links_of_a_company_list_who_named_it_in_a_headline(graph):
    spec, model = specialist(graph, tool_call("links", entity="Gamma"), final("[G1]"))
    spec.run("Vilka bolag nämns ihop med Gamma?")
    together = tool_result(model)["named_together_with"]
    assert [(t["date"], t["published_by"]) for t in together] == [
        ("2026-08-01", "Delta Group AB"),
        ("2026-06-15", "Beta AB"),
    ]
    spec, model = specialist(graph, tool_call("links", entity="Delta"), final("[G1]"))
    spec.run("Vilka bolag nämner Delta?")
    (own,) = tool_result(model)["named_together_with"]
    assert own["company"] == "Gamma AB" and own["published_by"] == "Delta Group AB"


def test_links_of_a_person_list_companies_parties_and_releases(graph):
    spec, model = specialist(graph, tool_call("links", entity="Bo Ek"), final("[G1]"))
    spec.run("Var har Bo Ek uppdrag?")
    result = tool_result(model)
    assert [c["name"] for c in result["companies"]] == ["Alfa AB", "Beta AB"]
    assert result["closely_associated_parties"] == ["Ek Invest AB"]
    spec, model = specialist(graph, tool_call("links", entity="Anna Berg"), final("[G1]"))
    spec.run("Var nämns Anna Berg?")
    (named,) = tool_result(model)["named_in_press_releases"]
    assert named["headline"] == "Alfa byter vd" and named["company"] == "Alfa AB"


def test_events_show_that_a_buyback_is_a_press_release(graph):
    spec, model = specialist(
        graph,
        tool_call("events", company="Beta", type="buyback"),
        final("Beta meddelade ett återköp den 27 juli 2026 [G1]."),
    )
    finding = spec.run("Har Beta köpt tillbaka aktier?")
    result = tool_result(model)
    assert result["count"] == 1
    assert result["events"][0]["headline"] == "Återköp av aktier i Beta under vecka 30"
    assert "press release" in result["note"]
    assert finding.answerable and finding.tool_calls[0]["result"] == "1 event → G1"


def test_events_stop_at_the_question_date_and_at_the_models_until(graph):
    spec, model = specialist(graph, tool_call("events", company="Alfa"), final("[G1]"))
    spec.run("Vad har Alfa meddelat?", as_of="2026-06-30")
    assert [e["date"] for e in tool_result(model)["events"]] == ["2026-03-01"]
    spec, model = specialist(
        graph, tool_call("events", company="Alfa", until="2026-03-31"), final("[G1]")
    )
    spec.run("Vad meddelade Alfa i mars?")
    assert [e["date"] for e in tool_result(model)["events"]] == ["2026-03-01"]
    spec, model = specialist(
        graph, tool_call("events", company="Alfa", since="2026-09-01"), final("[G1]")
    )
    spec.run("Vad har Alfa meddelat i höst?")
    (event,) = tool_result(model)["events"]
    assert event["kinds"] == ["inside_information", "forecast"] and event["report_attached"]


def test_nothing_found_is_not_a_source(graph):
    spec, model = specialist(
        graph,
        tool_call("events", company="Alfa", type="buyback"),
        final("Alfa har inte köpt tillbaka aktier [G1]."),
    )
    finding = spec.run("Har Alfa köpt tillbaka aktier?")
    assert tool_result(model)["events"] == [] and "source" not in tool_result(model)
    assert not finding.answerable and finding.text == REFUSAL


def test_a_name_that_fits_several_asks_for_an_id(graph):
    spec, model = specialist(graph, tool_call("links", entity="a"), final("NO_ANSWER"))
    spec.run("Vad är a knutet till?")
    result = tool_result(model)
    assert "several" in result["error"] and len(result["matches"]) > 1
    spec, model = specialist(graph, tool_call("links", entity="Okänd AB"), final("NO_ANSWER"))
    spec.run("Vad är Okänd knutet till?")
    assert "nothing in the graph" in tool_result(model)["error"]


def test_an_id_from_an_earlier_result_names_the_node(graph):
    spec, model = specialist(graph, tool_call("links", entity=BO), final("[G1]"))
    spec.run("Var har personen uppdrag?")
    assert tool_result(model)["entity"]["name"] == "Bo Ek"


def test_path_says_how_two_are_connected(graph):
    spec, model = specialist(
        graph, tool_call("path", start="Delta", end="Cia Dal"), final("Via Gamma [G1].")
    )
    finding = spec.run("Hur hänger Delta ihop med Cia Dal?")
    steps = tool_result(model)["steps"]
    assert steps[:2] == [
        'Delta Group AB published the press release "Delta lägger bud på Gamma" on 2026-08-01',
        'the press release "Delta lägger bud på Gamma" of 2026-08-01 names Gamma AB',
    ]
    assert steps[2].startswith("Cia Dal ") and steps[2].count("Gamma AB") == 1
    assert finding.answerable and finding.tool_calls[0]["result"] == "3 steps → G1"


def test_no_path_before_the_relation_was_public(graph):
    spec, model = specialist(graph, tool_call("path", start="Delta", end="Gamma"), final("[G1]"))
    finding = spec.run("Hur hänger Delta ihop med Gamma?", as_of="2026-07-15")
    assert "error" in tool_result(model)  # Delta itself was not public yet
    assert not finding.answerable
    spec, model = specialist(graph, tool_call("path", start="Beta", end="Alfa"), final("[G1]"))
    finding = spec.run("Hur hänger Beta ihop med Alfa?", as_of="2026-06-30")
    assert tool_result(model)["steps"] == [] and not finding.answerable  # Bo joined Beta later


def test_outcome_describes_graph_results():
    assert outcome({"entities": [{}, {}]}, ["G1"]) == "2 matches → G1"
    assert outcome({"entity": {"name": "Alfa AB"}, "companies": []}, ["G2"]) == (
        "relations of Alfa AB → G2"
    )
    assert outcome({"events": [], "note": "none"}, []) == "0 events"
    assert outcome({"companies": ["Alfa AB"]}, []) == "1 company"


# --- notes in the insider register's results ----------------------------------------------


def notes(graph, sql, until=LATE):
    from disclosures.agents.knowledge import register_notes

    return register_notes(MemoryGraph(graph), sql, until)


def test_a_query_that_leaves_out_a_spelling_is_told_so(graph):
    (note,) = notes(graph, "SELECT SUM(volume) FROM trades WHERE issuer = 'Alfa AB'")
    assert note == (
        "Trades in Alfa AB are also filed under the issuer 'Alfa Aktiebolag (publ)' (1), "
        "which this query leaves out."
    )
    # Every spelling named, one way or the other: nothing to add.
    assert notes(graph, "SELECT * FROM trades WHERE LOWER(issuer) LIKE '%alfa%'") == []
    both = "SELECT * FROM trades WHERE issuer IN ('Alfa AB', 'Alfa Aktiebolag (publ)')"
    assert notes(graph, both) == []
    # The other spelling was not public yet.
    assert (
        notes(graph, "SELECT * FROM trades WHERE issuer = 'Alfa AB'", "2026-06-30T23:59:59Z") == []
    )


def test_a_query_about_a_company_with_buybacks_is_told_where_they_are(graph):
    (note,) = notes(graph, "SELECT * FROM trades WHERE issuer = 'Beta AB' AND nature = 'Förvärv'")
    assert note.startswith("Beta AB has announced share buybacks in 1 press release, the latest")
    assert "2026-07-27" in note and "not in this register" in note
    assert (
        notes(graph, "SELECT * FROM trades WHERE issuer = 'Beta AB'", "2026-07-01T00:00:00Z") == []
    )


def test_one_persons_trades_are_not_told_about_buybacks(graph):
    # They cannot be mistaken for the company's own purchases.
    of_bo = "SELECT * FROM trades WHERE issuer = 'Beta AB' AND person LIKE '%Bo Ek%'"
    assert notes(graph, of_bo) == []


def test_only_the_values_compared_with_the_issuer_name_a_company(graph):
    # 'Alfa AB' is here the name of a notifier, and 'Aktuell' a status.
    by_other = "SELECT * FROM trades WHERE notifier = 'Alfa AB' AND status = 'Aktuell'"
    assert notes(graph, by_other) == []
    both = (
        "SELECT * FROM trades WHERE LOWER(issuer) = 'alfa ab' OR issuer = 'Alfa Aktiebolag (publ)'"
    )
    assert notes(graph, both) == []


def test_a_query_across_companies_or_of_none_gets_no_notes(graph):
    assert notes(graph, "SELECT issuer, COUNT(*) FROM trades GROUP BY issuer") == []
    assert (
        notes(graph, "SELECT * FROM trades WHERE status = 'Aktuell' AND person LIKE '%Ek%'") == []
    )
    three = "SELECT * FROM trades WHERE issuer IN ('Alfa AB', 'Beta AB', 'Gamma AB')"
    assert notes(graph, three) == []


def test_the_insider_tool_shows_the_notes_and_keeps_them_in_its_source(graph, warehouse):
    from disclosures.agents import InsiderSpecialist

    sql = "SELECT SUM(volume) AS n FROM trades WHERE issuer = 'Beta AB' AND nature = 'Förvärv'"
    model = ScriptedModel(tool_call("query_trades", sql=sql), final("Inga köp [I1]."))
    finding = InsiderSpecialist(warehouse, model, MemoryGraph(graph)).run("Köpte Beta aktier?")
    (note,) = tool_result(model)["from_the_knowledge_graph"]
    assert "press releases" in note and note in finding.sources[0].text
    # Without a graph the result is as before.
    model = ScriptedModel(tool_call("query_trades", sql=sql), final("Inga köp [I1]."))
    InsiderSpecialist(warehouse, model).run("Köpte Beta aktier?")
    assert set(tool_result(model)) == {"source", "rows"}


# --- in the two designs --------------------------------------------------------------------


def test_the_single_agent_gets_the_graph_tools_under_their_name(graph, retriever):
    from disclosures.agents import PressSpecialist

    model = ScriptedModel(
        tool_call("graph_events", company="Beta", type="buyback"),
        tool_call("press_search", query="Beta återköp"),
        final("Beta återköpte aktier vecka 30 [G1]."),
    )
    parts = [PressSpecialist(retriever, model), GraphSpecialist(MemoryGraph(graph), model)]
    agent = SingleAgent(parts, model)
    names = [t["function"]["name"] for t in agent.tools]
    assert names[-4:] == ["graph_find", "graph_links", "graph_events", "graph_path"]
    answer = Direct(agent, ["press", "graph"], model).answer("Har Beta köpt tillbaka aktier?")
    assert answer.answerable and [c.id for c in answer.citations] == ["G1"]
    assert "graph (tools named graph_*, source ids [G1]" in model.sent[0][0].content


def test_the_supervisor_can_give_the_graph_specialist_a_task(graph, retriever):
    from disclosures.agents import PressSpecialist

    model = ScriptedModel(
        plan(graph="Which events has Beta AB announced? No period given."),
        tool_call("events", company="Beta AB"),
        final("Beta meddelade ett återköp [G1]."),
        plan(),
    )
    team = MultiAgent(
        [PressSpecialist(retriever, model), GraphSpecialist(MemoryGraph(graph), model)], model
    )
    answer = team.answer("Vad har Beta meddelat?")
    assert answer.team == ["press", "graph"]
    assert answer.answerable and [f.specialist for f in answer.findings] == ["graph"]


def test_the_graph_specialist_is_built_only_when_asked_for_and_built(graph, retriever, monkeypatch):
    monkeypatch.setenv("SPECIALISTS", "press,graph")
    model = ScriptedModel()
    built = build_specialists(Settings(), {"press": retriever}, model, MemoryGraph(graph))
    assert [s.name for s in built] == ["press", "graph"]
    monkeypatch.setenv("SPECIALISTS", "insider,graph")
    insider, _ = build_specialists(Settings(), {}, model, MemoryGraph(graph))
    assert insider.graph is not None  # the register's results get the graph's notes
    monkeypatch.setenv("SPECIALISTS", "press,graph")
    without = build_specialists(Settings(), {"press": retriever}, model, None)
    assert [s.name for s in without] == ["press"]
    assert Settings().uses_graph
    monkeypatch.setenv("SPECIALISTS", "press")
    assert not Settings().uses_graph


def test_the_graph_store_is_chosen_by_the_settings(graph_con, tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    assert graph_store(Settings()) is None  # no graph file yet
    built = rebuild(graph_con, Settings().graph_path)
    store = graph_store(Settings())
    assert isinstance(store, MemoryGraph) and store.version == built.version
    monkeypatch.setenv("GRAPH_STORE", "neo4j")
    with pytest.raises(ValueError, match="NEO4J_URI"):
        graph_store(Settings())
    monkeypatch.setenv("GRAPH_STORE", "other")
    with pytest.raises(ValueError, match="unknown GRAPH_STORE"):
        graph_store(Settings())
