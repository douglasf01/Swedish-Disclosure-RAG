"""Builds the running system from the settings: search, the knowledge graph and the assistant.

The web service and the evaluations both start here, so they are guaranteed to run the
same thing.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from .agents import (
    Direct,
    GraphSpecialist,
    InsiderSpecialist,
    MultiAgent,
    PressSpecialist,
    ReportsSpecialist,
    SingleAgent,
    Specialist,
)
from .cloud.graph import GraphStore, graph_store
from .cloud.llm import chat_model
from .cloud.storage import blob_store
from .cloud.vectors import qdrant_retriever
from .cloud.warehouse import warehouse
from .config import Settings
from .index import CORPORA, FastEmbedder, FastReranker, Index, index_files
from .retrieve import Retriever, Search
from .telemetry import log

DOCUMENT_SPECIALISTS = {"press": PressSpecialist, "reports": ReportsSpecialist}
ARCHITECTURES = ("single", "multi")


def load_retrievers(cfg: Settings) -> dict[str, Search]:
    """One retriever per corpus that has passages.

    With index files they are downloaded first if needed and loaded into memory. With a
    vector database nothing is loaded: the retriever queries the collection.
    """
    embedder = FastEmbedder(cfg.embed_model, cfg.model_cache)
    reranker = None
    if cfg.search_mode.endswith("+rerank"):
        reranker = FastReranker(cfg.rerank_model, cfg.model_cache)
    retrievers: dict[str, Search] = {}
    if cfg.vector_store == "qdrant":
        for corpus in CORPORA:
            found = qdrant_retriever(cfg, corpus, embedder, reranker)
            if passages := found.passages():
                retrievers[corpus] = found
                log("collection_ready", corpus=corpus, passages=passages)
            else:
                log("collection_missing", severity="WARNING", corpus=corpus)
        return retrievers
    if cfg.vector_store != "files":
        raise ValueError(f"unknown VECTOR_STORE {cfg.vector_store!r}. Choose files or qdrant")
    if store := blob_store(cfg):
        store.download(index_files(CORPORA), cfg.data_dir)
    for corpus in CORPORA:
        if (cfg.index_dir(corpus) / "chunks.jsonl").exists():
            index = Index.load(cfg.index_dir(corpus))
            retrievers[corpus] = Retriever(index, embedder, cfg.search_mode, reranker)
            log("index_loaded", corpus=corpus, passages=retrievers[corpus].passages())
        else:
            log("index_missing", severity="WARNING", corpus=corpus)
    return retrievers


def load_graph(cfg: Settings) -> GraphStore | None:
    """The knowledge graph, when the graph specialist is among the SPECIALISTS.

    The graph file is downloaded first if needed. None when the specialist is not asked
    for, or when the graph has not been built yet.
    """
    if not cfg.uses_graph:
        return None
    if cfg.graph_store == "files" and (store := blob_store(cfg)):
        store.download([cfg.graph_path.name], cfg.data_dir)
    graph = graph_store(cfg)
    if graph is None:
        log("graph_missing", severity="WARNING")
    else:
        log("graph_ready", store=cfg.graph_store, **graph.counts())
    return graph


def build_specialists(
    cfg: Settings,
    retrievers: dict[str, Search],
    model: BaseChatModel,
    graph: GraphStore | None = None,
) -> list[Specialist]:
    """The specialists named in the settings.

    A document specialist whose index is missing is left out, and so is the graph
    specialist without a graph, so the service still starts when one has not been built.
    """
    specialists: list[Specialist] = []
    for name in (n.strip() for n in cfg.specialists.split(",")):
        if name in DOCUMENT_SPECIALISTS:
            if name in retrievers:
                specialists.append(DOCUMENT_SPECIALISTS[name](retrievers[name], model))
        elif name == "insider":
            specialists.append(InsiderSpecialist(warehouse(cfg), model, graph))
        elif name == "graph":
            if graph is not None:
                specialists.append(GraphSpecialist(graph, model))
        elif name:
            raise ValueError(f"unknown specialist {name!r} in SPECIALISTS")
    if not specialists:
        raise RuntimeError("no specialist could be built. Check SPECIALISTS and the indexes")
    return specialists


def _design(name: str, specialists: list[Specialist], model: BaseChatModel) -> MultiAgent | Direct:
    if name == "single":
        return Direct(SingleAgent(specialists, model), [s.name for s in specialists], model)
    return MultiAgent(specialists, model)


def build_assistant(
    cfg: Settings, retrievers: dict[str, Search], graph: GraphStore | None = None
) -> MultiAgent | Direct:
    """The assistant in the architecture the settings choose.

    The knowledge graph is loaded here when the settings ask for it and none is given.
    """
    if cfg.architecture not in ARCHITECTURES:
        raise ValueError(f"unknown ARCHITECTURE {cfg.architecture!r}. Choose from {ARCHITECTURES}")
    model = chat_model(cfg)
    graph = graph or load_graph(cfg)
    return _design(cfg.architecture, build_specialists(cfg, retrievers, model, graph), model)


def build_designs(
    cfg: Settings, retrievers: dict[str, Search], graph: GraphStore | None = None
) -> dict[str, MultiAgent | Direct]:
    """Both architectures over the same specialists, tools and model, for the web service.

    A specialist keeps nothing between questions, so the two designs can share them and
    answer at the same time.
    """
    if cfg.architecture not in ARCHITECTURES:
        raise ValueError(f"unknown ARCHITECTURE {cfg.architecture!r}. Choose from {ARCHITECTURES}")
    model = chat_model(cfg)
    specialists = build_specialists(cfg, retrievers, model, graph)
    return {name: _design(name, specialists, model) for name in ARCHITECTURES}
