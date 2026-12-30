"""Daily job: fetch new data, update the indexes, the warehouse and the knowledge graph,
publish to the bucket.

1. download the SQLite store and the indexes from the bucket
2. ingest press releases, reports and insider trades since the last run
3. extend each index with the new passages, and send them to the vector database if one
   is configured
4. replace the warehouse table with the insider trades
5. rebuild the knowledge graph, if the graph specialist is in use, and load the graph store
6. upload the store, the indexes and the graph file
7. restart the web service if it has not loaded these files, and wait until it has. What
   lives in a vector or graph database needs no restart

python -m disclosures.job [--since YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime

from . import graph, ingest, store
from .cloud.graph import graph_store
from .cloud.service import ApiService, api_service
from .cloud.storage import blob_store
from .cloud.vectors import qdrant_retriever
from .cloud.warehouse import warehouse
from .config import Settings
from .index import CORPORA, FastEmbedder, index_files, index_version, rebuild
from .telemetry import log

POLL_SECONDS = 15  # between health checks while the new instance starts
WAIT_SECONDS = 900  # it downloads the indexes and loads them and the model: a minute or two


def loaded(url: str) -> dict[str, str]:
    """The versions of the files the web service has loaded: one per corpus, and "graph"
    for the knowledge graph. Empty if it does not answer."""
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=30) as response:
            status = json.load(response)
        versions = {name: corpus["version"] for name, corpus in status["corpora"].items()}
        if "graph" in status:
            versions["graph"] = status["graph"]["version"]
        return versions
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def refresh(
    service: ApiService,
    versions: dict[str, str],
    check: Callable[[str], dict[str, str]] = loaded,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Make the web service serve `versions` of its files. Returns whether it was restarted.

    The service loads the index files and the graph file only when it starts, so new ones
    reach it through a restart. One that already has them, for example because Cloud Run
    restarted it on its own, is left alone. Raises TimeoutError if the new instance never
    reports them, so the job fails visibly instead of leaving the service on old data.
    """
    url = service.url()

    def current() -> bool:
        # The service may report more than the job published, such as a corpus it reads
        # from a vector database, which has no version.
        have = check(url)
        return all(have.get(name) == version for name, version in versions.items())

    if current():
        return False
    service.restart()
    for _ in range(WAIT_SECONDS // POLL_SECONDS):
        sleep(POLL_SECONDS)
        if current():
            return True
    raise TimeoutError(f"the web service did not load the new files within {WAIT_SECONDS} s")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch new data and publish the updated indexes.")
    ap.add_argument("--since", help="backfill from this date instead of the newest stored release")
    args = ap.parse_args(sys.argv[1:])
    cfg = Settings()
    files = [cfg.db_path.name, *index_files(CORPORA)]

    bucket = blob_store(cfg)
    if bucket:
        bucket.download(files, cfg.data_dir)
    con = store.connect(cfg.db_path)

    if args.since:
        since = datetime.fromisoformat(args.since).replace(tzinfo=UTC)
    else:
        since = ingest.default_since(con, fallback_days=30)
    new = ingest.run(con, since, datetime.now(UTC))

    embedder = FastEmbedder(cfg.embed_model, cfg.model_cache)
    passages, versions = {}, {}
    for corpus in CORPORA:
        index = rebuild(con, corpus, cfg.index_dir(corpus), embedder)
        passages[corpus] = len(index.chunks)
        if cfg.vector_store == "qdrant":
            sent = qdrant_retriever(cfg, corpus, embedder).sync(index)
            log("vectors_synced", corpus=corpus, **sent)
        else:
            versions[corpus] = index_version(cfg.index_dir(corpus))
    warehouse(cfg).load(store.trades(con))
    if cfg.uses_graph:
        built = graph.rebuild(con, cfg.graph_path)
        graph_store(cfg, built).load(built)
        files.append(cfg.graph_path.name)
        if cfg.graph_store == "files":
            versions["graph"] = built.version
        log("graph_built", store=cfg.graph_store, **built.counts())
    con.close()

    if bucket:
        bucket.upload(files, cfg.data_dir)
    log("ingest_done", new=new, passages=passages, versions=versions)

    # Only what the service loads from files needs a restart to reach it.
    if versions and (service := api_service(cfg)):
        restarted = refresh(service, versions)
        log("api_restarted" if restarted else "api_current", versions=versions)


if __name__ == "__main__":
    main()
