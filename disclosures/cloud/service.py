"""The deployed web service, as the ingestion job sees it: something to restart.

Each instance of the web service loads the indexes once, when it starts. After the job has
published new indexes, it restarts the service so that they are loaded. The job checks the
service's health endpoint before and after, see `disclosures/job.py`.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Protocol

from ..config import Settings

LABEL = "ingest-restart"  # on the revision template: when the job last restarted the service


class ApiService(Protocol):
    def url(self) -> str:
        """The address the service answers at."""
        ...

    def restart(self) -> None:
        """Start new instances, which load the indexes now in the bucket. Does not wait."""
        ...


class CloudRunService:
    """A Cloud Run service. Changing its revision template starts a new revision, and
    traffic moves to it once it is ready, so the old revision answers in the meantime."""

    def __init__(self, name: str, client=None) -> None:
        if client is None:
            from google.cloud import run_v2

            client = run_v2.ServicesClient()
        self.client = client
        self.name = name  # projects/PROJECT/locations/REGION/services/NAME

    def url(self) -> str:
        return self.client.get_service(name=self.name).uri

    def restart(self) -> None:
        service = self.client.get_service(name=self.name)
        # A new label value changes the template and nothing else. It also differs on every
        # restart, so a retry after a revision that failed to start still makes a new one.
        service.template.labels[LABEL] = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        # The returned operation is not awaited: reading it needs a project-wide permission,
        # while the caller can watch the service's own health endpoint instead.
        self.client.update_service(service=service)


def api_service(cfg: Settings) -> ApiService | None:
    """The service the job restarts after publishing new indexes, or None to restart nothing."""
    if not cfg.api_service:
        return None
    return CloudRunService(cfg.api_service)
