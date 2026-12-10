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
