"""Test environment: in-process stores, local blobs, eager Celery.

Must run before any `fdp` import — fdp.config.Settings and the Celery app
read these at import time.

Hard-set (not setdefault): inside the compose containers FDP_STORE_BACKEND is
postgres, and letting the suite run against the persistent database makes
tests order- and history-dependent (fixed job ids collide across runs;
content-hash dedupe matches jobs from previous runs). The suite is hermetic
by design — always memory store + local blobs + eager Celery + stub models.
"""

import os
import tempfile

import pytest

os.environ["FDP_STORE_BACKEND"] = "memory"
os.environ["FDP_BLOB_BACKEND"] = "local"
os.environ["FDP_CELERY_EAGER"] = "true"
os.environ["FDP_BLOB_DIR"] = tempfile.mkdtemp(prefix="fdp_test_blobs_")
os.environ["FDP_MODEL_BACKEND"] = "stub"


# Shared API fixtures (Phase 5 test files use these; older suites carry their
# own per-file copies, which pytest lets shadow these without conflict).
@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from fdp.api.app import app

    return TestClient(app)


@pytest.fixture
def auth():
    from fdp.config import settings

    return {"X-FDP-Key": settings.api_key}
