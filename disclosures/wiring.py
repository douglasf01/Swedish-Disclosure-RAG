"""Builds the running system from the settings: indexes, retrievers and the assistant.

The web service and the evaluations both start here, so they are guaranteed to run the
same thing.
"""

from __future__ import annotations

from .agents import (
    Direct,
    InsiderSpecialist,
    MultiAgent,
    PressSpecialist,
    ReportsSpecialist,
    SingleAgent,
    Specialist,
)
from .cloud.llm import chat_model
from .cloud.storage import blob_store
from .cloud.warehouse import warehouse
from .config import Settings
from .index import CORPORA, FastEmbedder, FastReranker, Index, index_files
from .retrieve import Retriever
from .telemetry import log

DOCUMENT_SPECIALISTS = {"press": PressSpecialist, "reports": ReportsSpecialist}
ARCHITECTURES = ("multi", "single")


def load_retrievers(cfg: Settings) -> dict[str, Retriever]:
    """One retriever per corpus that has an index, downloading the indexes first if needed."""
    if store := blob_store(cfg):
        store.download(index_files(CORPORA), cfg.data_dir)
    embedder = FastEmbedder(cfg.embed_model, cfg.model_cache)
    reranker = None
    if cfg.search_mode.endswith("+rerank"):
        reranker = FastReranker(cfg.rerank_model, cfg.model_cache)
    retrievers = {}
    for corpus in CORPORA:
        if (cfg.index_dir(corpus) / "chunks.jsonl").exists():
            index = Index.load(cfg.index_dir(corpus))
            retrievers[corpus] = Retriever(index, embedder, cfg.search_mode, reranker)
            log("index_loaded", corpus=corpus, passages=len(retrievers[corpus].index.chunks))
        else:
            log("index_missing", severity="WARNING", corpus=corpus)
    return retrievers


def build_assistant(cfg: Settings, retrievers: dict[str, Retriever]) -> MultiAgent | Direct:
    """The assistant with the specialists named in the settings, in the chosen architecture.

    A document specialist whose index is missing is left out, so the service still starts
    when a corpus has not been built yet.
    """
    if cfg.architecture not in ARCHITECTURES:
        raise ValueError(f"unknown ARCHITECTURE {cfg.architecture!r}. Choose from {ARCHITECTURES}")
    model = chat_model(cfg)
    specialists: list[Specialist] = []
    for name in (n.strip() for n in cfg.specialists.split(",")):
        if name in DOCUMENT_SPECIALISTS:
            if name in retrievers:
                specialists.append(DOCUMENT_SPECIALISTS[name](retrievers[name], model))
        elif name == "insider":
            specialists.append(InsiderSpecialist(warehouse(cfg), model))
        elif name:
            raise ValueError(f"unknown specialist {name!r} in SPECIALISTS")
    if not specialists:
        raise RuntimeError("no specialist could be built. Check SPECIALISTS and the indexes")
    if cfg.architecture == "single":
        return Direct(SingleAgent(specialists, model), [s.name for s in specialists], model)
    return MultiAgent(specialists, model)
