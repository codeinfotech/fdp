"""
Phase 5 — chain of custody (§11, CLAUDE.md invariant #8) and the §6 callback.

Covers: hash-chain verification (and that tampering breaks it), PHI-safe
access logging, reviewer-verdict append, the signed terminal-state webhook
(success + failure paths), and that webhook failure never affects the job.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import uuid

import pytest
from PIL import Image, ImageDraw

from fdp.api import callbacks
from fdp.audit import log_access, verify_chain
from fdp.config import settings
from fdp.store.jobs import get_job_store

PHI_MARKER = "SECRET-PHI-MARKER-9981"


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from fdp.api.app import app

    return TestClient(app)


@pytest.fixture
def auth():
    return {"X-FDP-Key": settings.api_key}


def _unique_jpeg(label: str) -> bytes:
    img = Image.new("RGB", (320, 240), (250, 248, 244))
    ImageDraw.Draw(img).text((20, 100), f"{label} {uuid.uuid4().hex}", fill=(20, 20, 30))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _post(client, auth, data: bytes, filename: str, form: dict | None = None) -> str:
    response = client.post(
        "/v1/documents", headers=auth,
        files={"file": (filename, data, "application/octet-stream")},
        data=form or {},
    )
    assert response.status_code == 202
    return response.json()["job_id"]


# ---------------------------------------------------------------------------
# Hash chain
# ---------------------------------------------------------------------------

def test_audit_chain_valid_for_completed_job(client, auth):
    job_id = _post(client, auth, _unique_jpeg("chain probe"), "claim.jpg")
    audit = client.get(f"/v1/documents/{job_id}/audit", headers=auth).json()

    assert audit["chain_valid"] is True
    assert audit["audit_ref"] == f"audit_{job_id}_root"
    assert audit["chain_verification"]["broken_at_seq"] is None
    event_types = [e["event_type"] for e in audit["events"]]
    assert event_types[0] == "job.created"
    assert "synthesis.completed" in event_types
    # genesis-rooted, contiguous chain
    assert audit["events"][0]["prev_hash"] == "genesis"
    assert [e["seq"] for e in audit["events"]] == list(range(len(audit["events"])))


def test_tampered_event_breaks_chain(client, auth):
    """Retroactively editing any persisted event must be detectable."""
    job_id = _post(client, auth, _unique_jpeg("tamper probe"), "claim.jpg")
    store = get_job_store()

    events = store.list_audit(job_id)
    assert verify_chain(events).valid

    # Simulate an attacker editing the stored record (memory store: the
    # objects in the audit log itself).
    store._audit[job_id][2].payload["forged"] = "yes"  # type: ignore[attr-defined]

    verification = verify_chain(store.list_audit(job_id))
    assert verification.valid is False
    assert verification.broken_at_seq == 2
    assert "recomputed" in verification.detail


def test_reviewer_verdict_appends_to_chain(client, auth):
    from fdp.store.jobs import JobRecord

    store = get_job_store()
    job_id = f"audit_rev_{uuid.uuid4().hex[:8]}"
    store.create_job(JobRecord(job_id=job_id, status="needs_review",
                               synthesis={"risk_score": 0.5, "risk_band": "review",
                                          "forced_review": True,
                                          "forced_review_reason": "t",
                                          "evidence_index": {}}))
    store.append_audit(job_id, "job.created", {})

    response = client.post(
        f"/v1/documents/{job_id}/review", headers=auth,
        json={"verdict": "cleared", "notes": "verified with provider"},
    )
    assert response.status_code == 200

    audit = client.get(f"/v1/documents/{job_id}/audit", headers=auth).json()
    assert audit["chain_valid"] is True
    event_types = [e["event_type"] for e in audit["events"]]
    assert "review.verdict" in event_types
    assert "review.completed" in event_types
    verdict_event = next(e for e in audit["events"] if e["event_type"] == "review.verdict")
    assert verdict_event["actor"].startswith("api-key:")


# ---------------------------------------------------------------------------
# PHI-safe access logging
# ---------------------------------------------------------------------------

def test_every_result_access_is_audited_with_caller(client, auth):
    job_id = _post(client, auth, _unique_jpeg("access probe"), "claim.jpg")
    client.get(f"/v1/documents/{job_id}", headers=auth)
    client.get(f"/v1/documents/{job_id}/modules", headers=auth)

    events = get_job_store().list_audit(job_id)
    accesses = [e for e in events if e.event_type == "result.accessed"]
    endpoints = {e.payload["endpoint"] for e in accesses}
    assert {"get_document", "get_module_results"} <= endpoints
    assert all(e.actor.startswith("api-key:") for e in accesses)


def test_log_access_rejects_content_keys():
    store = get_job_store()
    with pytest.raises(ValueError, match="document content"):
        log_access(store, "any", "get_document", "tester", {"raw_text": "leak"})


def test_audit_log_never_contains_document_content(client, auth):
    """Invariant #8 tripwire: a marker drawn INTO the document must never
    appear anywhere in the audit chain."""
    img = Image.new("RGB", (320, 240), (250, 248, 244))
    draw = ImageDraw.Draw(img)
    draw.text((20, 80), PHI_MARKER, fill=(20, 20, 30))
    draw.text((20, 140), uuid.uuid4().hex, fill=(20, 20, 30))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)

    job_id = _post(client, auth, buf.getvalue(), "phi.jpg")
    client.get(f"/v1/documents/{job_id}", headers=auth)

    dumped = json.dumps(
        [e.model_dump(mode="json") for e in get_job_store().list_audit(job_id)]
    )
    assert PHI_MARKER not in dumped


# ---------------------------------------------------------------------------
# §6 signed webhook on terminal state
# ---------------------------------------------------------------------------

def test_callback_fires_signed_on_terminal_state(client, auth, monkeypatch):
    delivered = []

    def capture(url, body, headers):
        delivered.append({"url": url, "body": body, "headers": headers})
        return 200

    monkeypatch.setattr(callbacks, "_post_once", capture)

    job_id = _post(client, auth, _unique_jpeg("callback probe"), "claim.jpg",
                   form={"callback_url": "https://client.example/hook"})

    assert len(delivered) == 1, "terminal state must fire exactly one webhook"
    hook = delivered[0]
    assert hook["url"] == "https://client.example/hook"

    payload = json.loads(hook["body"])
    assert payload["job_id"] == job_id
    assert payload["status"] in ("completed", "needs_review")
    assert payload["status_url"] == f"/v1/documents/{job_id}"

    # HMAC-SHA256 signature must verify against the delivered body.
    expected = "sha256=" + hmac.new(
        callbacks._SECRET.encode(), hook["body"], hashlib.sha256
    ).hexdigest()
    assert hook["headers"]["X-FDP-Signature"] == expected

    events = [e.event_type for e in get_job_store().list_audit(job_id)]
    assert "callback.delivered" in events


def test_callback_fires_once_even_after_review_transition(client, auth, monkeypatch):
    delivered = []
    monkeypatch.setattr(callbacks, "_post_once",
                        lambda url, body, headers: delivered.append(url) or 200)

    job_id = _post(client, auth, _unique_jpeg("callback once probe"), "claim.jpg",
                   form={"callback_url": "https://client.example/hook"})
    fired_after_post = len(delivered)

    result = client.get(f"/v1/documents/{job_id}", headers=auth).json()
    if result["status"] == "needs_review":
        client.post(f"/v1/documents/{job_id}/review", headers=auth,
                    json={"verdict": "cleared", "notes": None})
    assert len(delivered) == fired_after_post == 1


def test_callback_failure_never_affects_the_job(client, auth, monkeypatch):
    def explode(url, body, headers):
        raise ConnectionError("client endpoint is down")

    monkeypatch.setattr(callbacks, "_post_once", explode)
    monkeypatch.setattr(callbacks, "_BACKOFF_BASE_S", 0.0)  # don't sleep in tests

    job_id = _post(client, auth, _unique_jpeg("callback failure probe"), "claim.jpg",
                   form={"callback_url": "https://dead.example/hook"})

    # The job itself is unaffected and still pollable (§6).
    result = client.get(f"/v1/documents/{job_id}", headers=auth).json()
    assert result["status"] in ("completed", "needs_review")
    assert result["risk_score"] is not None

    events = {e.event_type for e in get_job_store().list_audit(job_id)}
    assert "callback.failed" in events
    assert "callback.delivered" not in events


def test_no_callback_url_means_no_webhook(client, auth, monkeypatch):
    delivered = []
    monkeypatch.setattr(callbacks, "_post_once",
                        lambda url, body, headers: delivered.append(url) or 200)
    _post(client, auth, _unique_jpeg("no callback probe"), "claim.jpg")
    assert delivered == []
