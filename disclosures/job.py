"""Daily job: fetch new data, update the indexes and the warehouse, publish to the bucket.

1. download the SQLite store and the indexes from the bucket
2. ingest press releases, reports and insider trades since the last run
3. extend each index with the new passages
4. replace the warehouse table with the insider trades
5. upload the store and the indexes
6. restart the web service if it has not loaded these indexes, and wait until it has

python -m disclosures.job [--since YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime

from . import ingest, store
from .cloud.service import ApiService, api_service
from .cloud.storage import blob_store
from .cloud.warehouse import warehouse
from .config import Settings
from .index import CORPORA, FastEmbedder, index_files, index_version, rebuild
from .telemetry import log

POLL_SECONDS = 15  # between health checks while the new instance starts
WAIT_SECONDS = 900  # it downloads the indexes and loads them and the model: a minute or two


def loaded(url: str) -> dict[str, str]:
    """The index versions the web service has loaded, per corpus. Empty if it does not answer."""
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=30) as response:
            corpora = json.load(response)["corpora"]
        return {name: corpus["version"] for name, corpus in corpora.items()}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def refresh(
    service: ApiService,
    versions: dict[str, str],
    check: Callable[[str], dict[str, str]] = loaded,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Make the web service serve `versions` of the indexes. Returns whether it was restarted.

    The service loads the indexes only when it starts, so new ones reach it through a
    restart. One that already has them, for example because Cloud Run restarted it on its
    own, is left alone. Raises TimeoutError if the new instance never reports them, so the
    job fails visibly instead of leaving the service on old data.
    """
    url = service.url()
    if check(url) == versions:
        return False
    service.restart()
    for _ in range(WAIT_SECONDS // POLL_SECONDS):
        sleep(POLL_SECONDS)
        if check(url) == versions:
            return True
    raise TimeoutError(f"the web service did not load the new indexes within {WAIT_SECONDS} s")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch new data and publish the updated indexes.")
    ap.add_argument("--since", help="backfill from this date instead of the newest stored release")
    args = ap.parse_args()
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
    passages = {
        corpus: len(rebuild(con, corpus, cfg.index_dir(corpus), embedder).chunks)
        for corpus in CORPORA
    }
    warehouse(cfg).load(store.trades(con))
    con.close()

    if bucket:
        bucket.upload(files, cfg.data_dir)
    versions = {corpus: index_version(cfg.index_dir(corpus)) for corpus in CORPORA}
    log("ingest_done", new=new, passages=passages, versions=versions)

    if service := api_service(cfg):
        restarted = refresh(service, versions)
        log("api_restarted" if restarted else "api_current", versions=versions)


if __name__ == "__main__":
    main()
