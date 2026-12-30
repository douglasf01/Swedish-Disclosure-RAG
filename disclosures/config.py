"""Settings, read from environment variables so the same image runs locally and in the cloud.

`LLM_PROVIDER`, `STORAGE_PROVIDER`, `WAREHOUSE`, `VECTOR_STORE` and `GRAPH_STORE` choose an
implementation in `disclosures/cloud/`. Everything else is plain configuration.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # Data: local files, mirrored to a bucket when one is configured.
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", "data")))
    bucket: str = field(default_factory=lambda: _env("DATA_BUCKET", ""))  # empty = local files only
    storage_provider: str = field(default_factory=lambda: _env("STORAGE_PROVIDER", "gcs"))

    # Embeddings run in-process on CPU, so they are the same in every environment.
    embed_model: str = field(
        default_factory=lambda: _env("EMBED_MODEL", "intfloat/multilingual-e5-small")
    )
    model_cache: str = field(default_factory=lambda: _env("MODEL_CACHE", "models"))

    # Search: "bm25", "dense" or "hybrid", with "+rerank" to reorder the best candidates
    # with the cross-encoder below (slower, see the README for what it buys).
    search_mode: str = field(default_factory=lambda: _env("SEARCH_MODE", "hybrid"))
    rerank_model: str = field(
        default_factory=lambda: _env("RERANK_MODEL", "BAAI/bge-reranker-v2-m3-int8")
    )

    # Where the passages are searched: "files" loads each index into the service's memory,
    # "qdrant" keeps them in a Qdrant vector database. With no QDRANT_URL the client runs
    # Qdrant's local mode on files under the data directory, which is for trying it out.
    vector_store: str = field(default_factory=lambda: _env("VECTOR_STORE", "files"))
    qdrant_url: str = field(default_factory=lambda: _env("QDRANT_URL", ""))
    qdrant_api_key: str = field(default_factory=lambda: _env("QDRANT_API_KEY", ""))
    # Prefix of the collection names, so several environments can share one cluster.
    qdrant_prefix: str = field(default_factory=lambda: _env("QDRANT_PREFIX", "disclosures"))

    # Language model: "google" (the Gemini API with a key, otherwise Vertex AI), "azure"
    # (Azure OpenAI, where LLM_MODEL names the deployment), "anthropic" (the Claude API) or
    # "anthropic-vertex" (Claude on Vertex AI).
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "google"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "gemini-3.5-flash-lite"))
    # "off" asks a Claude model not to think before it replies. Empty leaves the model's own
    # default. Only some Claude models accept it, the others answer with an error.
    llm_thinking: str = field(default_factory=lambda: _env("LLM_THINKING", ""))
    api_key: str = field(default_factory=lambda: _env("GEMINI_API_KEY", ""))  # empty = Vertex AI
    azure_endpoint: str = field(default_factory=lambda: _env("AZURE_OPENAI_ENDPOINT", ""))
    azure_api_key: str = field(default_factory=lambda: _env("AZURE_OPENAI_API_KEY", ""))
    azure_api_version: str = field(
        default_factory=lambda: _env("AZURE_OPENAI_API_VERSION", "2024-10-21")
    )
    project: str = field(default_factory=lambda: _env("GOOGLE_CLOUD_PROJECT", ""))
    location: str = field(default_factory=lambda: _env("VERTEX_LOCATION", "global"))
    # Region for Claude on Vertex AI (LLM_PROVIDER=anthropic-vertex).
    anthropic_region: str = field(default_factory=lambda: _env("ANTHROPIC_VERTEX_REGION", "global"))
    # USD per million tokens, used only for the cost estimate in the logs.
    price_in: float = field(default_factory=lambda: float(_env("PRICE_IN_PER_M", "0.30")))
    price_out: float = field(default_factory=lambda: float(_env("PRICE_OUT_PER_M", "2.50")))

    # Warehouse for the insider-trade table: "sqlite" reads the local store, "bigquery" a dataset.
    warehouse: str = field(default_factory=lambda: _env("WAREHOUSE", "sqlite"))
    warehouse_dataset: str = field(default_factory=lambda: _env("WAREHOUSE_DATASET", "disclosures"))

    # Where the knowledge graph is queried: "files" loads the graph file into memory,
    # "neo4j" queries a Neo4j graph database.
    graph_store: str = field(default_factory=lambda: _env("GRAPH_STORE", "files"))
    neo4j_uri: str = field(default_factory=lambda: _env("NEO4J_URI", ""))
    neo4j_user: str = field(default_factory=lambda: _env("NEO4J_USER", "neo4j"))
    neo4j_password: str = field(default_factory=lambda: _env("NEO4J_PASSWORD", ""))
    neo4j_database: str = field(default_factory=lambda: _env("NEO4J_DATABASE", "neo4j"))

    # Which specialists the assistant may consult, comma-separated. "graph" can be added: it
    # follows relations between companies, people and events in the knowledge graph.
    specialists: str = field(default_factory=lambda: _env("SPECIALISTS", "press,reports,insider"))
    # How they are put together: "multi" (a supervisor delegates tasks to the specialists and
    # a judge combines their findings) or "single" (one agent holding every specialist's tools).
    architecture: str = field(default_factory=lambda: _env("ARCHITECTURE", "single"))

    # The web service, as projects/PROJECT/locations/REGION/services/NAME. The ingestion job
    # restarts it when the indexes have changed. Empty = restart nothing (local runs).
    api_service: str = field(default_factory=lambda: _env("API_SERVICE", ""))

    # Spending guards for the public endpoint.
    daily_cap: int = field(default_factory=lambda: int(_env("DAILY_QUESTION_CAP", "50")))
    per_ip_per_min: int = field(default_factory=lambda: int(_env("PER_IP_PER_MINUTE", "6")))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "releases.db"

    def index_dir(self, corpus: str) -> Path:
        return self.data_dir / "index" / corpus

    @property
    def graph_path(self) -> Path:
        return self.data_dir / "graph.json"

    @property
    def uses_graph(self) -> bool:
        return "graph" in {name.strip() for name in self.specialists.split(",")}
