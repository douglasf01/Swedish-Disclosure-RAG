import json

from fastapi.testclient import TestClient

from disclosures.agents import Direct, MultiAgent, PressSpecialist, SingleAgent
from disclosures.app import FAILED, create_app
from disclosures.config import Settings

from .conftest import ScriptedModel, final, search, tool_call

ONE = [tool_call("press_search", query="förvärv Gamma"), final("Beta förvärvar Gamma [P1].")]
TEAM = [search(query="förvärv Gamma"), final("Beta förvärvar Gamma för 400 MSEK [P1].")]


def client(retriever, replies, **env):
    assistant = MultiAgent([PressSpecialist(retriever, ScriptedModel(*replies))], ScriptedModel())
    return TestClient(create_app(assistant, {"press": retriever}, Settings(**env)))


def test_ask_returns_answer_citations_and_cost(retriever):
    replies = [search(query="förvärv Gamma"), final("Beta förvärvar Gamma för 400 MSEK [P1].")]
    with client(retriever, replies) as c:
        r = c.post("/ask", json={"question": "Vad köper Beta?"})
    body = r.json()
    assert r.status_code == 200 and body["answerable"]
    cited = body["citations"][0]
    assert (cited["id"], cited["kind"], cited["company"]) == ("P1", "press", "Beta AB")
    assert body["tokens"] == {"in": 400, "out": 50} and body["cost_usd"] > 0
    (asked,) = body["specialists"]
    assert asked["name"] == "press" and asked["answerable"]
    assert asked["tool_calls"] == [
        {"name": "search", "args": {"query": "förvärv Gamma"}, "result": "3 passages → P1–P3"}
    ]


def test_ask_returns_the_flow_of_the_answer(retriever):
    replies = [search(query="förvärv Gamma"), final("Beta förvärvar Gamma för 400 MSEK [P1].")]
    with client(retriever, replies) as c:
        body = c.post("/ask", json={"question": "Vad köper Beta?", "as_of": "2026-12-31"}).json()
    assert body["as_of"] == "2026-12-31" and body["team"] == ["press"]
    # One specialist: nothing to route and nothing to combine, so no model call for either.
    assert not body["supervisor"]["ran"] and not body["judge"]["ran"]
    (asked,) = body["specialists"]
    assert asked["text"] == "Beta förvärvar Gamma för 400 MSEK [P1]."
    assert (asked["cited"], asked["seen"], asked["rounds"]) == (["P1"], 3, 1)
    assert asked["tokens"] == {"in": 400, "out": 50} and asked["latency_ms"] >= 0


def test_a_finding_without_an_answer_shows_no_text(retriever):
    replies = [search(query="utdelning"), final("NO_ANSWER\nUtdelningen är 5 kronor, tror jag.")]
    with client(retriever, replies) as c:
        body = c.post("/ask", json={"question": "Vad blir utdelningen?"}).json()
    (asked,) = body["specialists"]
    assert not asked["answerable"] and asked["text"] == "" and asked["cited"] == []


def test_ask_validates_input(retriever):
    with client(retriever, []) as c:
        assert c.post("/ask", json={"question": "x"}).status_code == 422
        assert c.post("/ask", json={"question": "Vad hände?", "as_of": "igår"}).status_code == 422


def test_model_failure_becomes_a_clean_error(retriever):
    with client(retriever, []) as c:  # the scripted model has no reply left and raises
        assert c.post("/ask", json={"question": "Vad hände?"}).status_code == 502


def test_rate_limit_and_daily_cap(retriever):
    replies = [final("NO_ANSWER")] * 5
    with client(retriever, replies, per_ip_per_min=2, daily_cap=10) as c:
        codes = [c.post("/ask", json={"question": "Vad hände?"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    with client(retriever, replies, per_ip_per_min=10, daily_cap=1) as c:
        codes = [c.post("/ask", json={"question": "Vad hände?"}).status_code for _ in range(2)]
    assert codes == [200, 429]


def test_search_and_health_need_no_model(retriever):
    with client(retriever, []) as c:
        hits = c.get("/search", params={"q": "förvärva aktier", "as_of": "2026-12-31"}).json()[
            "hits"
        ]
        assert hits[0]["release_id"] == 2
        assert c.get("/search", params={"q": "x", "corpus": "reports"}).status_code == 404
        assert c.get("/health").json()["corpora"] == {
            "press": {"passages": 3, "newest": "2026-09-10T16:00:00Z", "version": ""}
        }
        assert "Swedish Disclosure RAG" in c.get("/").text


def test_health_reports_the_knowledge_graph_when_one_is_loaded(retriever, graph):
    from disclosures.cloud.graph import MemoryGraph

    assistant = MultiAgent([PressSpecialist(retriever, ScriptedModel())], ScriptedModel())
    app = create_app(assistant, {"press": retriever}, Settings(), graph=MemoryGraph(graph))
    with TestClient(app) as c:
        health = c.get("/health").json()
    assert health["graph"] == {"nodes": len(graph.nodes), "edges": len(graph.edges), "version": ""}
    assert health["specialists"] == ["press", "insider"]  # no reports index in this test
    with client(retriever, []) as c:
        assert "graph" not in c.get("/health").json()


def test_a_follow_up_is_rewritten_with_the_earlier_turns_and_then_answered(retriever):
    lead = ScriptedModel(final("Vad betalar Beta för Gamma?"))
    worker = ScriptedModel(search(query="Beta Gamma pris"), final("400 MSEK [P1]."))
    app = create_app(MultiAgent([PressSpecialist(retriever, worker)], lead), {"press": retriever})
    earlier = [{"question": "Vad köper Beta?", "answer": "Beta förvärvar Gamma [P1]."}]
    with TestClient(app) as c:
        body = c.post("/ask", json={"question": "Och priset?", "history": earlier}).json()
    assert body["question"] == "Vad betalar Beta för Gamma?" and body["answer"] == "400 MSEK [P1]."
    # The rewrite read the earlier turn, and the specialist got the rewritten question only.
    assert "Beta förvärvar Gamma" in lead.sent[0][-1].content
    assert worker.sent[0][-1].content == "Vad betalar Beta för Gamma?"
    assert body["tokens"] == {"in": 700, "out": 90}  # the rewrite's 300 and 40 are counted


def test_a_question_without_earlier_turns_is_not_rewritten(retriever):
    replies = [search(query="förvärv Gamma"), final("Beta förvärvar Gamma för 400 MSEK [P1].")]
    with client(retriever, replies) as c:  # the lead model has no reply: a call would fail
        body = c.post("/ask", json={"question": "Vad köper Beta?"}).json()
    assert body["question"] == "Vad köper Beta?" and body["answerable"]


def test_ask_limits_the_earlier_turns(retriever):
    turn = {"question": "Vad köper Beta?", "answer": "Gamma."}
    with client(retriever, []) as c:
        assert c.post("/ask", json={"question": "Och?", "history": [turn] * 13}).status_code == 422
        long = [{"question": "x" * 501, "answer": ""}]
        assert c.post("/ask", json={"question": "Och?", "history": long}).status_code == 422


def both(retriever, single, multi, **env):
    """Both designs over the press index, each with its own scripted replies."""
    model = ScriptedModel(*single)
    designs = {
        "single": Direct(SingleAgent([PressSpecialist(retriever, model)], model), ["press"], model),
        "multi": MultiAgent([PressSpecialist(retriever, ScriptedModel(*multi))], ScriptedModel()),
    }
    return TestClient(create_app(designs, {"press": retriever}, Settings(**env)))


def compared(response):
    """The lines of a /compare reply, by design."""
    return {line["design"]: line for line in map(json.loads, response.text.splitlines())}


def test_compare_answers_with_both_designs_one_line_each(retriever):
    with both(retriever, ONE, TEAM) as c:
        r = c.post("/compare", json={"question": "Vad köper Beta?"})
    got = compared(r)
    assert r.status_code == 200 and set(got) == {"single", "multi"}
    one, team = got["single"], got["multi"]
    assert one["answer"] == "Beta förvärvar Gamma [P1]." and one["team"] == ["single"]
    assert one["specialists"][0]["tool_calls"][0]["name"] == "press_search"
    assert team["answer"] == "Beta förvärvar Gamma för 400 MSEK [P1]." and team["team"] == ["press"]
    # One round of tool calls and the reply after it, in each design.
    assert one["model_calls"] == 2 and team["model_calls"] == 2
    assert not team["plan"]["ran"] and not team["review"]["ran"]
    assert [s["round"] for s in team["specialists"]] == [1]


def test_one_design_failing_leaves_the_other_its_answer(retriever):
    with both(retriever, ONE, []) as c:  # the team's model has no reply left and raises
        got = compared(c.post("/compare", json={"question": "Vad köper Beta?"}))
    assert got["multi"] == {"design": "multi", "error": FAILED}
    assert got["single"]["answerable"]


def test_a_comparison_counts_as_one_question(retriever):
    with both(retriever, ONE, TEAM, per_ip_per_min=10, daily_cap=1) as c:
        codes = [c.post("/compare", json={"question": "Vad köper Beta?"}).status_code for _ in "12"]
    assert codes == [200, 429]


def test_ask_answers_with_the_design_the_settings_name(retriever):
    with both(retriever, ONE, TEAM, architecture="multi") as c:
        assert c.post("/ask", json={"question": "Vad köper Beta?"}).json()["design"] == "multi"
    with both(retriever, ONE, TEAM) as c:  # the default
        assert c.post("/ask", json={"question": "Vad köper Beta?"}).json()["design"] == "single"
