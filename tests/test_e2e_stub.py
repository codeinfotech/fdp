"""
Phase 5 — end-to-end (stub backend) + callback + idempotency/dedupe.

This is the spec's `tests/test_e2e_stub.py` (§14): POST -> poll -> full
DocumentResult envelope, every §5 field populated, across .pdf/.jpeg/.png in
stub mode. Plus the two remaining Phase 5 wires:
  - signed callback/webhook fired on terminal state (§6)
  - Idempotency-Key + SHA-256 content dedupe, resubmission recorded as
    cross-document reuse (§6, §9)

Uses the real fixtures on disk (the ones `ls tests/fixtures/` showed). Callback
testing monkeypatches the outbound sender — ADJUST the import to the real one.
"""
from __future__ import annotations

import hashlib
import pathlib
import time

import pytest

FIXTURES = pathlib.Path(__file__).parent / "fixtures"

# §5 evidence tags that must be representable in the envelope.
KNOWN_TAGS = {
    "PIXEL_MASK", "BYTE_OBJECT_RANGE", "METADATA_FLAG",
    "MASK_RATIONALE", "RISK_SCORE", "REVISION_CHAIN", "SIGNATURE_FLAG",
}
RISK_BANDS = {"clear", "review", "likely_forged"}  # matches §5 / calibration.py


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _post(client, auth, data: bytes, filename: str, form: dict | None = None) -> "object":
    return client.post(
        "/v1/documents",
        files={"file": (filename, data, "application/octet-stream")},
        headers=auth,
        data=form or {},
    )


def _job_id(resp) -> str:
    assert resp.status_code in (200, 202), resp.text
    return resp.json()["job_id"]


def _poll(client, auth, job_id: str, tries: int = 40) -> dict:
    for _ in range(tries):
        body = client.get(f"/v1/documents/{job_id}", headers=auth).json()
        if body.get("status") in {"completed", "needs_review", "rejected", "error"}:
            return body
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} never reached a terminal state")


# --------------------------------------------------------------------------- #
# full envelope across every format
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "fixture, filename",
    [
        ("sample.pdf", "claim.pdf"),
        ("clean.jpg", "receipt.jpg"),
        ("sample.png", "scan.png"),
    ],
)
def test_e2e_full_envelope_per_format(client, auth, fixture, filename):
    # _unique: edge/mismatch.pdf is a byte-copy of sample.png — posting the
    # raw fixture here would make later suites' posts dedupe onto this job.
    data = _unique((FIXTURES / fixture).read_bytes())
    result = _poll(client, auth, _job_id(_post(client, auth, data, filename)))

    # status + score band
    assert result["status"] in {"completed", "needs_review"}
    assert isinstance(result["risk_score"], (int, float))
    assert 0.0 <= float(result["risk_score"]) <= 1.0
    assert result["risk_band"] in RISK_BANDS

    # decision + review fields are present and correctly typed
    assert isinstance(result["forced_review"], bool)
    if result["forced_review"]:
        assert result["forced_review_reason"]

    # synthesis fields exist (§10)
    assert "fully_synthetic" in result
    assert "cross_document" in result

    # chain-of-custody handle is attached (§5)
    assert result.get("audit_ref")

    # evidence index is populated with recognised tags only
    # (§5: evidence_index is a dict of tag -> [evidence pointers])
    index = result["evidence_index"]
    assert isinstance(index, dict) and index
    assert set(index) <= KNOWN_TAGS


def test_e2e_score_is_serialisable_no_numpy_leak(client, auth):
    """Regression guard for the Phase-4 numpy.int64 serializer bug: the GET
    envelope must round-trip through JSON cleanly for an image-bearing doc."""
    import json

    data = _unique((FIXTURES / "tampered.jpg").read_bytes())
    result = _poll(client, auth, _job_id(_post(client, auth, data, "t.jpg")))
    json.dumps(result)  # raises if any numpy scalar slipped through


# --------------------------------------------------------------------------- #
# signed callback / webhook on terminal state (§6)
# --------------------------------------------------------------------------- #
def _unique(data: bytes) -> bytes:
    """Append a unique trailer so the content-hash dedupe (§6) doesn't fold
    this submission into an earlier test's job. PDF and PNG parsers both
    tolerate bytes after EOF / IEND."""
    import uuid

    return data + b"\n%" + uuid.uuid4().hex.encode()


def test_callback_fired_on_terminal_state(client, auth, monkeypatch):
    """ADJUST resolved: the outbound sender is fdp.api.callbacks._post_once
    (the transport seam split out for tests; the body arrives serialized with
    the signature in the X-FDP-Signature header). Contract unchanged: when the
    POST carries callback_url, a SIGNED webhook fires once the job is terminal."""
    import json

    from fdp.api import callbacks

    calls: list[dict] = []

    def _capture(url, body, headers):
        calls.append({"url": url, "payload": json.loads(body),
                      "signature": headers.get("X-FDP-Signature"), "body": body})
        return 200

    monkeypatch.setattr(callbacks, "_post_once", _capture)

    data = _unique((FIXTURES / "sample.pdf").read_bytes())
    job_id = _job_id(_post(
        client, auth, data, "cb.pdf",
        form={"callback_url": "https://example.test/hook"},
    ))
    _poll(client, auth, job_id)

    assert len(calls) == 1
    assert calls[0]["url"] == "https://example.test/hook"
    assert calls[0]["payload"]["job_id"] == job_id
    assert calls[0]["payload"]["status"] in {"completed", "needs_review", "rejected"}
    assert calls[0]["signature"]  # webhook is signed
    assert calls[0]["signature"] == callbacks.sign(calls[0]["body"])


def test_no_callback_when_url_absent(client, auth, monkeypatch):
    from fdp.api import callbacks

    calls: list = []
    monkeypatch.setattr(
        callbacks, "_post_once", lambda *a, **k: calls.append(1) or 200
    )
    data = _unique((FIXTURES / "sample.pdf").read_bytes())
    job_id = _job_id(_post(client, auth, data, "n.pdf"))
    _poll(client, auth, job_id)
    assert calls == []


# --------------------------------------------------------------------------- #
# idempotency + content-hash dedupe (§6, §9)
# --------------------------------------------------------------------------- #
def test_idempotency_key_returns_same_job(client, auth):
    # unique bytes so the KEY (not an earlier test's content hash) is what
    # dedupes; merged headers passed as the auth dict (passing headers= twice
    # was a TypeError in the original).
    data = _unique((FIXTURES / "sample.pdf").read_bytes())
    headers = {**auth, "Idempotency-Key": "fixed-key-abc"}

    first = _post(client, headers, data, "a.pdf")
    second = _post(client, headers, data, "a.pdf")

    assert _job_id(first) == _job_id(second)  # no second job created


def test_duplicate_content_recorded_as_cross_document_reuse(client, auth):
    """Same bytes resubmitted (no key) -> deduped by SHA-256 AND flagged as
    cross-document reuse (§9), not silently dropped."""
    data = _unique((FIXTURES / "sample.png").read_bytes())
    digest = hashlib.sha256(data).hexdigest()

    first = _poll(client, auth, _job_id(_post(client, auth, data, "first.png")))
    second = _poll(client, auth, _job_id(_post(client, auth, data, "second.png")))

    # ADJUST resolved: cross_document carries resubmissions[] (each with the
    # matched original's content_hash) + duplicate_submission=True, merged at
    # read time in api/documents.py.
    reuse = second.get("cross_document")
    assert reuse  # populated, not None/empty
    assert reuse.get("duplicate_submission") is True
    blob = str(reuse)
    assert digest[:16] in blob or first["job_id"] in blob
