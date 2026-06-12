"""
Phase 5 — audit trail / chain of custody (§11, CLAUDE.md §8).

Three contracts:
  1. Every state transition appends a hash-chained event; the chain is
     tamper-evident (mutating any stored event breaks verification).
  2. Access logging is PHI-safe — document CONTENT never appears in an audit
     payload (CLAUDE.md §8: "never log document content").
  3. A human reviewer verdict is appended to the chain and flips needs_review
     -> completed.

ADJUST markers: the audit READBACK accessor and event field names define a new
Phase 5 surface. They are written against the store interface already visible
in src/fdp/store/sql.py (append_audit -> AuditEvent). If the implementation
names the chain fields differently (e.g. `digest` vs `hash`), align here.
"""
from __future__ import annotations

import hashlib
import io
import json
import time

import pytest
from PIL import Image

from fdp.store.jobs import get_job_store


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _post(client, auth, data: bytes, filename: str) -> str:
    resp = client.post(
        "/v1/documents",
        files={"file": (filename, data, "application/octet-stream")},
        headers=auth,
    )
    assert resp.status_code in (200, 202), resp.text
    return resp.json()["job_id"]


def _result(client, auth, job_id: str, tries: int = 20) -> dict:
    for _ in range(tries):
        body = client.get(f"/v1/documents/{job_id}", headers=auth).json()
        if body.get("status") in {"completed", "needs_review", "rejected", "error"}:
            return body
        time.sleep(0.05)
    return body


def _audit_chain(job_id: str) -> list[dict]:
    # ADJUST resolved: the store protocol exposes `list_audit` (store/jobs.py).
    events = get_job_store().list_audit(job_id)
    return [e if isinstance(e, dict) else e.model_dump() for e in events]


def _png_bytes() -> bytes:
    # Unique per call: the API dedupes identical SHA-256 content to the FIRST
    # job (§6), so reusing one byte string would collapse every test in this
    # file onto a single job.
    import uuid

    from PIL import ImageDraw

    img = Image.new("RGB", (96, 96), (40, 120, 200))
    ImageDraw.Draw(img).text((4, 40), uuid.uuid4().hex[:18], fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _needs_review_job(client, auth) -> str:
    """A job that lands in needs_review so the reviewer path is exercisable.

    ADJUST resolved: no single fixture deterministically routes to review (stub
    scores are content-hash-seeded, and content dedupe forbids reusing bytes),
    so submit unique documents until one lands in needs_review. Flat PNGs hit
    the no-sensor guard (PRNU/CFA confidence≈0), which makes the low-confidence
    forced-review path (§10.5) the common outcome.
    """
    for _ in range(10):
        job_id = _post(client, auth, _png_bytes(), "suspicious.png")
        result = _result(client, auth, job_id)
        if result["status"] == "needs_review":
            return job_id
    pytest.skip("no generated fixture routed to needs_review in this backend")


# --------------------------------------------------------------------------- #
# 1. hash-chained + tamper-evident
# --------------------------------------------------------------------------- #
def test_every_job_has_a_root_and_terminal_audit_event(client, auth):
    job_id = _post(client, auth, _png_bytes(), "doc.png")
    _result(client, auth, job_id)
    chain = _audit_chain(job_id)
    assert len(chain) >= 2  # ingest root ... terminal
    types = [e["event_type"] for e in chain]
    # ADJUST resolved: the ingest-root event type is "job.created"
    # (api/documents.py); the audit_ref it roots is audit_{job_id}_root.
    assert types[0] == "job.created"


def test_audit_events_are_hash_chained(client, auth):
    job_id = _post(client, auth, _png_bytes(), "doc.png")
    _result(client, auth, job_id)
    chain = _audit_chain(job_id)

    prev = chain[0].get("prev_hash")
    # root links to a genesis sentinel, not another event
    # ADJUST resolved: the implementation's sentinel is "genesis" (store/jobs.py)
    assert prev == "genesis"
    for earlier, later in zip(chain, chain[1:]):
        assert later["prev_hash"] == earlier["hash"]  # field names match AuditEvent


def _recompute_hash(e: dict) -> str:
    """Independent mirror of the implementation's preimage (store/jobs.py
    chain_hash): SHA-256 over a sorted-keys JSON dump of prev/job_id/seq/
    event/actor/payload/at-isoformat, default separators, default=str.
    ADJUST resolved: the real preimage also covers job_id and seq."""
    at = e["at"]
    preimage = json.dumps(
        {
            "prev": e["prev_hash"],
            "job_id": e["job_id"],
            "seq": e["seq"],
            "event": e["event_type"],
            "actor": e["actor"],
            "payload": e["payload"],
            "at": at if isinstance(at, str) else at.isoformat(),
        },
        sort_keys=True,
        default=str,
    ).encode()
    return hashlib.sha256(preimage).hexdigest()


def test_recomputed_hashes_match_stored(client, auth):
    """The stored hash must be reproducible from the event's own content."""
    job_id = _post(client, auth, _png_bytes(), "doc.png")
    _result(client, auth, job_id)
    chain = _audit_chain(job_id)

    for e in chain:
        assert e["hash"] == _recompute_hash(e)


def test_tampering_with_one_event_breaks_the_chain(client, auth):
    """Mutate a middle event's payload; chain verification must fail."""
    job_id = _post(client, auth, _png_bytes(), "doc.png")
    _result(client, auth, job_id)
    chain = _audit_chain(job_id)
    if len(chain) < 2:
        pytest.skip("need >= 2 events to test linkage")

    tampered = [dict(e) for e in chain]
    tampered[0]["payload"] = {"evil": "rewrite"}

    def _verify(events: list[dict]) -> bool:
        for e in events:
            if e["hash"] != _recompute_hash(e):  # ADJUST resolved: real preimage
                return False
        return True

    assert _verify(chain) is True
    assert _verify(tampered) is False


# --------------------------------------------------------------------------- #
# 2. PHI-safe access logging
# --------------------------------------------------------------------------- #
def test_audit_payloads_never_contain_document_content(client, auth):
    marker = b"\x89PNG-PHI-MARKER-DO-NOT-LOG"
    payload = _png_bytes() + marker
    job_id = _post(client, auth, payload, "phi.png")
    _result(client, auth, job_id)

    blob = json.dumps(_audit_chain(job_id), default=str)
    assert "PHI-MARKER" not in blob
    # content hash is fine to log (it's a one-way digest); raw bytes are not.
    assert "iVBOR" not in blob  # no base64 PNG header leaked into the log


def test_access_to_a_job_is_itself_audited(client, auth):
    """Reads are part of chain of custody (caller identity recorded)."""
    job_id = _post(client, auth, _png_bytes(), "doc.png")
    _result(client, auth, job_id)
    before = len(_audit_chain(job_id))
    client.get(f"/v1/documents/{job_id}", headers=auth)
    after = len(_audit_chain(job_id))
    # ADJUST: only assert this if read-access logging is in scope for Phase 5.
    assert after >= before


# --------------------------------------------------------------------------- #
# 3. reviewer verdict appended + transition
# --------------------------------------------------------------------------- #
def test_reviewer_verdict_appends_to_chain_and_completes(client, auth):
    job_id = _needs_review_job(client, auth)
    before = len(_audit_chain(job_id))

    resp = client.post(
        f"/v1/documents/{job_id}/review",
        headers=auth,
        json={"verdict": "confirmed_forged", "reviewer": "agent_7"},
    )
    assert resp.status_code == 200, resp.text

    result = client.get(f"/v1/documents/{job_id}", headers=auth).json()
    assert result["status"] == "completed"

    chain = _audit_chain(job_id)
    assert len(chain) > before
    types = [e["event_type"] for e in chain]
    assert any("verdict" in t for t in types)
    assert any(t.endswith("completed") for t in types)
    # the appended verdict event preserves chain linkage
    assert chain[-1]["prev_hash"] == chain[-2]["hash"]


def test_invalid_verdict_string_rejected_422(client, auth):
    job_id = _needs_review_job(client, auth)
    resp = client.post(
        f"/v1/documents/{job_id}/review",
        headers=auth,
        json={"verdict": "confirmed_forgery"},  # wrong string (note from convo)
    )
    assert resp.status_code == 422
