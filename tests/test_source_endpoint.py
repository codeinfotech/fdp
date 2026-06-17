"""
Phase 6.1 — GET /v1/documents/{job_id}/source (PHASE6_VISUAL_REVIEW.md §2, 6.1).

Two assertions the spec requires:
  1. Streamed bytes are byte-identical to the stored blob (SHA-256 equal, §7).
  2. An audit access event with action="source_viewed" is recorded in the
     chain of custody on every fetch (§11).

Also verifies cache headers (no-store/private) and auth gating.

Implementation note: `fdp.worker.tasks` imports the pdf_structural pipeline
at module level (which needs pikepdf). We mock it in sys.modules so POSTs
always return 202 and the blob+job are created; the source endpoint under
test operates on the stored blob, not on pipeline output, so this is correct.
"""

from __future__ import annotations

import hashlib
import io
import pathlib
import sys
from unittest.mock import MagicMock

import pytest
from PIL import Image

FIXTURES = pathlib.Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _mock_worker_tasks(monkeypatch):
    """Replace fdp.worker.tasks with a mock so POST /documents always 202s.

    The source endpoint tests check the STORED BLOB, not pipeline output.
    Mocking the task means the blob is stored (steps 1-6 in submit_document)
    but the triage pipeline never runs — exactly what we need.
    """
    mock_tasks = MagicMock()
    mock_tasks.triage_document.apply_async.return_value = MagicMock(id="fake-task-id")
    monkeypatch.setitem(sys.modules, "fdp.worker.tasks", mock_tasks)


def _submit(client, auth, data: bytes, filename: str, mime: str) -> str:
    """Submit a file and return the job_id; asserts 202."""
    resp = client.post(
        "/v1/documents",
        files={"file": (filename, io.BytesIO(data), mime)},
        headers=auth,
    )
    assert resp.status_code == 202, resp.text
    return resp.json()["job_id"]


def _jpeg(size: tuple[int, int] = (160, 120)) -> bytes:
    img = Image.new("RGB", size, color=(200, 180, 160))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _png() -> bytes:
    img = Image.new("RGB", (80, 60), color=(100, 140, 180))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Byte-identity: SHA-256 of response body == SHA-256 of original upload
# ---------------------------------------------------------------------------

def test_source_bytes_identical_pdf(client, auth):
    """GET …/source must serve the ORIGINAL bytes verbatim — never re-encoded."""
    raw = (FIXTURES / "sample.pdf").read_bytes()
    job_id = _submit(client, auth, raw, "sample.pdf", "application/pdf")

    resp = client.get(f"/v1/documents/{job_id}/source", headers=auth)
    assert resp.status_code == 200, resp.text

    expected = hashlib.sha256(raw).hexdigest()
    actual = hashlib.sha256(resp.content).hexdigest()
    assert actual == expected, (
        f"Streamed bytes differ from stored blob: "
        f"expected SHA-256={expected}, got={actual}"
    )


def test_source_bytes_identical_jpeg(client, auth):
    raw = _jpeg()
    job_id = _submit(client, auth, raw, "receipt.jpg", "image/jpeg")

    resp = client.get(f"/v1/documents/{job_id}/source", headers=auth)
    assert resp.status_code == 200, resp.text

    expected = hashlib.sha256(raw).hexdigest()
    actual = hashlib.sha256(resp.content).hexdigest()
    assert actual == expected


def test_source_bytes_identical_png(client, auth):
    raw = _png()
    job_id = _submit(client, auth, raw, "scan.png", "image/png")

    resp = client.get(f"/v1/documents/{job_id}/source", headers=auth)
    assert resp.status_code == 200, resp.text

    expected = hashlib.sha256(raw).hexdigest()
    actual = hashlib.sha256(resp.content).hexdigest()
    assert actual == expected


# ---------------------------------------------------------------------------
# 2. Audit event: "source_viewed" is appended on every fetch (§11)
# ---------------------------------------------------------------------------

def test_source_fetch_appends_audit_event(client, auth):
    """Every GET …/source must record a chain-of-custody access event."""
    raw = _jpeg()
    job_id = _submit(client, auth, raw, "bill.jpg", "image/jpeg")

    resp = client.get(f"/v1/documents/{job_id}/source", headers=auth)
    assert resp.status_code == 200

    audit = client.get(f"/v1/documents/{job_id}/audit", headers=auth).json()
    events = audit["events"]

    source_events = [
        e for e in events
        if e["event_type"] == "source.accessed"
        and e["payload"].get("action") == "source_viewed"
    ]
    assert len(source_events) >= 1, (
        f"Expected at least one 'source.accessed'/'source_viewed' audit event; "
        f"got event types: {[e['event_type'] for e in events]}"
    )


def test_source_each_fetch_produces_separate_audit_event(client, auth):
    """Audit trail must grow by one 'source.accessed' event per fetch."""
    raw = _jpeg()
    job_id = _submit(client, auth, raw, "invoice.jpg", "image/jpeg")

    client.get(f"/v1/documents/{job_id}/source", headers=auth)
    client.get(f"/v1/documents/{job_id}/source", headers=auth)

    audit = client.get(f"/v1/documents/{job_id}/audit", headers=auth).json()
    source_events = [
        e for e in audit["events"]
        if e["event_type"] == "source.accessed"
    ]
    assert len(source_events) >= 2


# ---------------------------------------------------------------------------
# 3. Cache headers — must not be publicly cacheable (PII/PHI invariant §8)
# ---------------------------------------------------------------------------

def test_source_response_not_publicly_cacheable(client, auth):
    raw = _jpeg()
    job_id = _submit(client, auth, raw, "doc.jpg", "image/jpeg")

    resp = client.get(f"/v1/documents/{job_id}/source", headers=auth)
    assert resp.status_code == 200

    cache_control = resp.headers.get("cache-control", "")
    assert "no-store" in cache_control, f"Cache-Control missing no-store: {cache_control!r}"
    assert "private" in cache_control, f"Cache-Control missing private: {cache_control!r}"


# ---------------------------------------------------------------------------
# 4. Auth gate — unauthenticated requests must be rejected (401 = no header)
# ---------------------------------------------------------------------------

def test_source_missing_auth_header_is_401(client):
    resp = client.get("/v1/documents/doc_fake/source")
    assert resp.status_code == 401


def test_source_wrong_key_is_403(client):
    resp = client.get(
        "/v1/documents/doc_fake/source",
        headers={"X-FDP-Key": "wrong-key"},
    )
    assert resp.status_code == 403


# ---------------------------------------------------------------------------
# 5. Unknown job_id → 404
# ---------------------------------------------------------------------------

def test_source_unknown_job_is_404(client, auth):
    resp = client.get("/v1/documents/doc_doesnotexist/source", headers=auth)
    assert resp.status_code == 404
