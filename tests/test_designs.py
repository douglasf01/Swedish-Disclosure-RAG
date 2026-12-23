"""The single agent the multi-agent design is measured against, and the switches the evaluation uses."""

from dataclasses import replace

import pytest

from disclosures.agents import (
    REFUSAL,
    Direct,
    InsiderSpecialist,
    PressSpecialist,
    SingleAgent,
)
from disclosures.config import Settings
from disclosures.retrieve import Filters, Retriever

from .conftest import ScriptedModel, final, tool_call

SQL = "SELECT person, volume FROM trades WHERE issuer = 'Alfa AB'"


@pytest.fixture
def single(retriever, warehouse):
    def make(*replies):
        model = ScriptedModel(*replies)
        parts = [PressSpecialist(retriever, model), InsiderSpecialist(warehouse, model)]
        return Direct(SingleAgent(parts, model), ["press", "insider"]), model

    return make


def test_one_agent_holds_every_specialists_tools_under_their_names(single):
    assistant, _ = single()
    names = [t["function"]["name"] for t in assistant.worker.tools]
    assert names == ["press_search", "press_latest", "press_list_companies", "insider_query_trades"]


def test_one_agent_can_cite_two_sources_in_one_answer(single):
    assistant, _ = single(
        tool_call("press_search", query="sänker prognosen"),
        tool_call("insider_query_trades", sql=SQL),
        final("Alfa sänkte prognosen till 120 MSEK [P1]. Anna Berg köpte aktier [I1]."),
    )
    ans = assistant.answer("Har Alfa sänkt prognosen, och har vd köpt aktier?")
    assert ans.answerable and [s.id for s in ans.citations] == ["P1", "I1"]
    assert [s.kind for s in ans.citations] == ["press", "insider"]
    assert [c["name"] for c in ans.findings[0].tool_calls] == [
        "press_search",
        "insider_query_trades",
    ]
    assert ans.team == ["single"] and not ans.supervisor.ran and not ans.judge.ran


def test_one_agent_cannot_see_past_the_question_date(single):
    assistant, _ = single(
        tool_call("press_search", query="sänker prognosen"),
        tool_call("insider_query_trades", sql=SQL),
        final("Alfa sänkte prognosen [P1]."),
    )
    ans = assistant.answer("Har Alfa sänkt prognosen?", as_of="2026-07-01")
    seen = assistant.worker  # the prognosis release is from September, so nothing cites it
    assert seen.name == "single" and all(s.published[:10] <= "2026-07-01" for s in ans.citations)


def test_one_agent_gets_an_error_for_a_tool_it_does_not_have(single):
    assistant, _ = single(tool_call("reports_search", query="x"), final("Inget [P1]."))
    ans = assistant.answer("Vad står i rapporten?")
    assert ans.findings[0].tool_calls[0]["result"].startswith("error: unknown tool")
    assert not ans.answerable and ans.text == REFUSAL


class LastFirst:
    """A reranker that prefers the passage the first ranking put last."""

    def score(self, query, texts):
        return [float(i) for i in range(len(texts))]


def test_the_reranker_reorders_the_first_ranking_and_keeps_the_date_filter(retriever):
    plain = retriever.search("Alfa", mode="bm25")
    reranked = Retriever(retriever.index, retriever.embedder, "bm25+rerank", LastFirst())
    hits = reranked.search("Alfa")
    assert [h.chunk.id for h in hits] == [h.chunk.id for h in reversed(plain)]
    early = reranked.search("Alfa", filters=Filters(as_of="2026-07-01"))
    assert early and all(h.chunk.published[:10] <= "2026-07-01" for h in early)


def test_a_reranked_mode_without_a_reranker_is_an_error(retriever):
    with pytest.raises(ValueError):
        retriever.search("Alfa", mode="hybrid+rerank")


def test_azure_openai_is_one_more_provider_behind_the_same_interface():
    from disclosures.cloud.llm import chat_model

    cfg = replace(
        Settings(),
        llm_provider="azure",
        llm_model="my-deployment",
        azure_endpoint="https://example.openai.azure.com",
        azure_api_key="not-a-real-key",
    )
    model = chat_model(cfg)
    assert type(model).__name__ == "AzureChatOpenAI" and model.deployment_name == "my-deployment"
    assert hasattr(model, "bind_tools") and hasattr(model, "with_structured_output")
    with pytest.raises(ValueError):
        chat_model(replace(cfg, azure_endpoint=""))
