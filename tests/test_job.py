"""The job's last step: the web service must end up serving the indexes the job published."""

import io
import json
from types import SimpleNamespace

import pytest

from disclosures import job
from disclosures.cloud.service import LABEL, CloudRunService
from disclosures.index import Index, build, chunk_release, index_version

from .conftest import RELEASES, HashEmbedder

NEW = {"press": "aaa", "reports": "bbb"}
OLD = {"press": "aaa", "reports": "000"}


class FakeService:
    def __init__(self):
        self.restarts = 0

    def url(self):
        return "https://api.example"

    def restart(self):
        self.restarts += 1


def answers(*replies):
    """A health check that returns the given versions, one per call, then the last forever."""
    replies = list(replies)
    return lambda url: replies.pop(0) if len(replies) > 1 else replies[0]


def test_a_service_that_has_the_indexes_is_not_restarted():
    service = FakeService()
    assert not job.refresh(service, NEW, check=answers(NEW), sleep=lambda s: None)
    assert service.restarts == 0


def test_a_service_on_old_indexes_is_restarted_and_awaited():
    service, waits = FakeService(), []
    # Old indexes, then no answer while the new instance starts, then the new indexes.
    check = answers(OLD, OLD, {}, NEW)
    assert job.refresh(service, NEW, check=check, sleep=waits.append)
    assert service.restarts == 1
    assert len(waits) == 3


def test_a_restart_that_never_loads_the_indexes_fails_the_job():
    service = FakeService()
    with pytest.raises(TimeoutError):
        job.refresh(service, NEW, check=answers(OLD), sleep=lambda s: None)
    assert service.restarts == 1


def test_loaded_reads_the_versions_from_the_health_endpoint(monkeypatch):
    health = {"status": "ok", "corpora": {"press": {"passages": 3, "version": "aaa"}}}
    body = io.BytesIO(json.dumps(health).encode())
    monkeypatch.setattr(job.urllib.request, "urlopen", lambda url, timeout: body)
    assert job.loaded("https://api.example") == {"press": "aaa"}


def test_loaded_is_empty_when_the_service_does_not_answer(monkeypatch):
    def refuse(url, timeout):
        raise OSError("connection refused")

    monkeypatch.setattr(job.urllib.request, "urlopen", refuse)
    assert job.loaded("https://api.example") == {}


def test_index_version_follows_the_files(tmp_path):
    chunks = [c for rel in RELEASES for c in chunk_release(rel)]
    build(chunks, HashEmbedder()).save(tmp_path)
    first = index_version(tmp_path)
    assert Index.load(tmp_path).version == first

    build(chunks[:-1], HashEmbedder()).save(tmp_path)
    assert index_version(tmp_path) != first


def test_cloud_run_restart_changes_only_the_template_label():
    service = SimpleNamespace(
        uri="https://api.example", template=SimpleNamespace(labels={"team": "x"})
    )
    client = SimpleNamespace(get_service=lambda name: service, updated=[])
    client.update_service = lambda service: client.updated.append(service)

    run = CloudRunService("projects/p/locations/r/services/api", client=client)
    assert run.url() == "https://api.example"
    run.restart()
    assert client.updated == [service]
    assert service.template.labels["team"] == "x"
    assert len(service.template.labels[LABEL]) == len("20261210-093000")


def test_loaded_reads_the_graph_version_too(monkeypatch):
    health = {
        "status": "ok",
        "corpora": {"press": {"passages": 3, "version": ""}},
        "graph": {"nodes": 9, "edges": 12, "version": "ggg"},
    }
    body = io.BytesIO(json.dumps(health).encode())
    monkeypatch.setattr(job.urllib.request, "urlopen", lambda url, timeout: body)
    assert job.loaded("https://api.example") == {"press": "", "graph": "ggg"}


def test_only_the_files_the_job_published_decide_a_restart():
    # The corpora are read from a vector database, so they have no version to wait for.
    have = {"press": "", "reports": "", "graph": "ggg"}
    service = FakeService()
    assert not job.refresh(service, {"graph": "ggg"}, check=answers(have), sleep=lambda s: None)
    assert service.restarts == 0
    check = answers(have, have | {"graph": "new"})
    assert job.refresh(service, {"graph": "new"}, check=check, sleep=lambda s: None)
    assert service.restarts == 1


def test_the_job_fills_the_vector_database_and_builds_the_graph(graph_con, tmp_path, monkeypatch):
    """One run with both stores switched on, with nothing new to fetch."""
    from disclosures.cloud.graph import graph_store
    from disclosures.cloud.vectors import qdrant_retriever
    from disclosures.config import Settings
    from disclosures.graph import Graph

    graph_con.close()
    (tmp_path / "graph-store.db").rename(tmp_path / "releases.db")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("VECTOR_STORE", "qdrant")
    monkeypatch.setenv("SPECIALISTS", "press,reports,insider,graph")
    monkeypatch.setattr(job, "FastEmbedder", lambda model, cache: HashEmbedder())
    monkeypatch.setattr(job.ingest, "run", lambda con, since, until: {"press": 0})
    monkeypatch.setattr(job.sys, "argv", ["job"])
    logged = []
    monkeypatch.setattr(job, "log", lambda event, **fields: logged.append((event, fields)))

    job.main()

    cfg = Settings()
    assert qdrant_retriever(cfg, "press", HashEmbedder()).passages() == 5
    assert qdrant_retriever(cfg, "reports", HashEmbedder()).passages() == 2
    built = Graph.load(cfg.graph_path)
    assert graph_store(cfg).counts() == {"nodes": len(built.nodes), "edges": len(built.edges)}
    events = dict(logged)
    assert events["vectors_synced"] == {"corpus": "reports", "sent": 2, "deleted": 0, "passages": 2}
    # Search lives in the database, so only the graph file has a version to restart for.
    assert events["ingest_done"]["versions"] == {"graph": built.version}
