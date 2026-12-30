"""The single agent the multi-agent design is measured against, and the switches the evaluation uses."""

from dataclasses import replace

import pytest

from disclosures.agents import (
    REFUSAL,
    REFUSAL_SV,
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
        return Direct(SingleAgent(parts, model), ["press", "insider"], model), model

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
    assert not ans.answerable and ans.text == REFUSAL_SV  # refused in the user's language


def test_the_fixed_refusal_follows_the_language_of_the_user():
    from disclosures.agents.base import in_language

    assert in_language(REFUSAL, "Vad var omsättningen under kvartalet?") == REFUSAL_SV
    assert in_language(REFUSAL, "What were the net sales in the quarter?") == REFUSAL
    # A follow-up too short to tell is settled by the question it was rewritten to.
    assert in_language(REFUSAL, "Och 2025?", "Vad var omsättningen under 2025?") == REFUSAL_SV
    assert in_language(REFUSAL, "Och 2025?") == REFUSAL
    assert in_language("Den var 5 [R1].", "Vad var den?") == "Den var 5 [R1]."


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


def test_claude_replies_get_room_for_the_thinking_that_counts_against_their_limit(monkeypatch):
    from disclosures.cloud.llm import MAX_OUTPUT_TOKENS, chat_model

    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    model = chat_model(replace(Settings(), llm_provider="anthropic", llm_model="claude-haiku-5-5"))
    assert type(model).__name__ == "ChatAnthropic" and model.max_tokens > MAX_OUTPUT_TOKENS
    assert model.thinking is None

    quiet = chat_model(
        replace(
            Settings(), llm_provider="anthropic", llm_model="claude-haiku-5-5", llm_thinking="off"
        )
    )
    assert quiet.thinking == {"type": "disabled"}


def test_a_rewrite_that_is_empty_or_too_long_falls_back_to_the_users_words():
    from disclosures.agents.followup import Turn, standalone

    earlier = [Turn("Vad köper Beta?", "Gamma [P1].")]
    for reply in ("", "x" * 501):
        model = ScriptedModel(final(reply))
        assert standalone(model, earlier, "Och priset?")[0] == "Och priset?"
    model = ScriptedModel()
    assert standalone(model, [], "Vad köper Beta?")[0] == "Vad köper Beta?" and not model.sent


def test_the_rewrite_reads_only_the_latest_turns_and_the_start_of_each_answer():
    from disclosures.agents.followup import MAX_ANSWER, MAX_TURNS, Turn, standalone

    earlier = [Turn(f"fråga {i}", "a" * 5000) for i in range(10)]
    model = ScriptedModel(final("Vad är priset?"))
    question, usage = standalone(model, earlier, "Och priset?")
    sent = model.sent[0][-1].content
    assert question == "Vad är priset?" and (usage.tokens_in, usage.tokens_out) == (300, 40)
    assert "fråga 3" not in sent and "fråga 4" in sent and MAX_TURNS == 6
    assert "a" * (MAX_ANSWER + 1) not in sent


def test_the_language_of_a_question_is_told_by_its_words_not_by_the_names_in_it():
    from disclosures.agents.base import language, reply_rule

    assert language("Hur många aktier köpte Karl Åberg under oktober?") == "sv"
    assert language("Karl Åberg bought 1 115 shares in Industrivärden during October.") == "en"
    assert language("Och 2025?") is None
    assert language("Vilket nummer är expansionen The Wolves of the North för The Lord?") == "sv"
    assert "in English" in reply_rule("en") and reply_rule(None) == ""


def test_one_agent_is_told_the_users_language_from_the_message_before_the_rewrite(single):
    from disclosures.agents import Turn

    assistant, model = single(
        final("What were the net sales of Alfa in 2025?"),  # the rewrite, in English
        tool_call("press_search", query="nettoomsättning"),
        final("Den var 5 [P1]."),
    )
    earlier = [Turn("Vad var omsättningen för Alfa under 2026?", "Den var 4 [P1].")]
    assistant.answer("Och vad var den under året innan dess?", history=earlier)
    assert "The user writes in Swedish" in model.sent[1][0].content
