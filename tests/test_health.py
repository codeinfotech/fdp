"""/readyz must probe only the backends this deployment is configured to use.

Before this fix, /readyz unconditionally probed redis + postgres + minio (the
docker-compose service set) and therefore returned a permanent 503 on a
healthy bare-metal demo host running memory store / local blobs / eager
Celery — the exact configuration of the M1 demo (SPRINT.md Day-21
deliverable #1).
"""

from __future__ import annotations

import pytest

from fdp.config import settings


def test_readyz_ready_when_all_configured_backends_are_inprocess(client):
    """memory store + local blobs + eager celery (the conftest env): nothing
    external is in play, so readiness is a 200 with every check skipped."""
    resp = client.get("/readyz")
    assert resp.status_code == 200
    checks = resp.json()["checks"]
    assert checks["redis"].startswith("skipped")
    assert checks["postgres"].startswith("skipped")
    assert checks["s3"].startswith("skipped")


def test_readyz_skip_labels_name_the_reason(client):
    """Skipped checks say WHY they were skipped, so an operator reading the
    payload can tell 'not configured' apart from 'not probed by accident'."""
    checks = client.get("/readyz").json()["checks"]
    assert checks["redis"] == "skipped (celery_eager)"
    assert checks["postgres"] == "skipped (store_backend=memory)"
    assert checks["s3"] == "skipped (blob_backend=local)"


def test_readyz_still_503_when_a_configured_backend_is_down(client, monkeypatch):
    """A deployment that IS configured for postgres must still fail readiness
    when postgres is unreachable — skipping is keyed to configuration, never
    to reachability."""
    monkeypatch.setattr(settings, "store_backend", "postgres")
    # Closed local port → immediate connection refused, no 3s timeout wait.
    monkeypatch.setattr(
        settings, "database_url", "postgresql+asyncpg://x:x@127.0.0.1:1/fdp"
    )
    resp = client.get("/readyz")
    assert resp.status_code == 503
    detail = resp.json()["detail"]
    assert "postgres" in detail["failed"]
    # The other two, still unconfigured, must not appear as failures.
    assert "redis" not in detail["failed"]
    assert "s3" not in detail["failed"]


def test_healthz_untouched(client):
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
