"""The language model, as a LangChain chat model.

The agents only use `bind_tools`, `with_structured_output` and `invoke`, which every
provider's integration offers. Adding a provider is one more branch in `chat_model`.
"""

from __future__ import annotations

import os
from dataclasses import replace

from langchain_core.language_models import BaseChatModel

from ..config import Settings

MAX_OUTPUT_TOKENS = 2000
MAX_RETRIES = 4  # for rate limits: the Gemini API's free tier allows few calls a minute
# Claude's limit is set where no reply reaches it. A Claude model that thinks before it
# replies has those tokens counted against the same limit, and a reply that hits the limit is
# cut off in the middle. Only tokens that are written are paid for. The Python client refuses
# more than 21 333 without streaming. LLM_THINKING=off turns the thinking off.
CLAUDE_MAX_TOKENS = 20_000


def chat_model(cfg: Settings) -> BaseChatModel:
    if cfg.llm_provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        # No temperature: current Gemini models use fixed sampling and warn when one is set.
        options = {
            "model": cfg.llm_model,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "max_retries": MAX_RETRIES,
        }
        if cfg.api_key:  # the Gemini API: has a free tier, handy for local runs
            return ChatGoogleGenerativeAI(google_api_key=cfg.api_key, **options)
        # Vertex AI, authenticated as the service account the code runs as.
        return ChatGoogleGenerativeAI(
            vertexai=True, project=cfg.project, location=cfg.location, **options
        )
    if cfg.llm_provider == "azure":
        from langchain_openai import AzureChatOpenAI

        # Azure OpenAI. LLM_MODEL names the deployment, not the model behind it. Without an
        # API key the client falls back to the AZURE_OPENAI_AD_TOKEN environment variable.
        if not cfg.azure_endpoint:
            raise ValueError("LLM_PROVIDER=azure needs AZURE_OPENAI_ENDPOINT")
        return AzureChatOpenAI(
            azure_endpoint=cfg.azure_endpoint,
            azure_deployment=cfg.llm_model,
            api_version=cfg.azure_api_version,
            api_key=cfg.azure_api_key or None,
            max_tokens=MAX_OUTPUT_TOKENS,
            max_retries=MAX_RETRIES,
        )
    if cfg.llm_provider in ("anthropic", "anthropic-vertex"):
        from langchain_anthropic import ChatAnthropic

        options = {
            "model": cfg.llm_model,
            "max_tokens": CLAUDE_MAX_TOKENS,
            "max_retries": MAX_RETRIES,
        }
        if cfg.llm_thinking == "off":
            options["thinking"] = {"type": "disabled"}
        if cfg.llm_provider == "anthropic":
            # The Claude API, with ANTHROPIC_API_KEY read by the client.
            return ChatAnthropic(**options)
        # Claude on Vertex AI, authenticated like Gemini on Vertex. Needs quota for the model.
        from anthropic import AnthropicVertex, AsyncAnthropicVertex

        if not cfg.project:
            raise ValueError("LLM_PROVIDER=anthropic-vertex needs GOOGLE_CLOUD_PROJECT")
        where = {"project_id": cfg.project, "region": cfg.anthropic_region}
        return ChatAnthropic(
            client=AnthropicVertex(**where),
            async_client=AsyncAnthropicVertex(**where),
            **options,
        )
    raise ValueError(f"unknown LLM_PROVIDER {cfg.llm_provider!r}. Add it in {__name__}")


def role_model(cfg: Settings, role: str, provider: str, model: str) -> BaseChatModel:
    """The model of an evaluation role, such as the judge, which may differ from the answerer.

    `<ROLE>_PROVIDER` and `<ROLE>_MODEL` choose it, for example JUDGE_PROVIDER=anthropic and
    JUDGE_MODEL=claude-opus-5-5. The defaults are given by the caller.
    """
    chosen = replace(
        cfg,
        llm_provider=os.environ.get(f"{role}_PROVIDER", provider),
        llm_model=os.environ.get(f"{role}_MODEL", model),
        llm_thinking="",
    )
    return chat_model(chosen)


CLAUDE = "claude-opus-5-5"


def claude_provider() -> str:
    """The Claude API when a key is set, otherwise Claude on Vertex AI."""
    return "anthropic" if os.environ.get("ANTHROPIC_API_KEY") else "anthropic-vertex"
