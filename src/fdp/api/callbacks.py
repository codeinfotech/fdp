"""
Signed terminal-state webhooks (§6 "Callback option").

If the POST carried a `callback_url`, a signed webhook fires when the job
reaches a terminal state (completed / rejected / error / needs_review) instead
of requiring the client to poll. Invoked from the job store's update_job —
the single choke point every terminal transition passes through (triage
REJECTs, synthesis verdicts, reviewer completion).

Guarantees (§6): retries with backoff, failures logged, NEVER blocks or fails
the job. Delivery runs on a daemon thread in distributed mode; inline when
Celery is eager (single-process dev/tests) so behavior is deterministic.

Payload is metadata only (job_id, status, scores) — no document content, no
extracted text (invariant #8). The body is signed with HMAC-SHA256
(`X-FDP-Signature: sha256=<hex>`) using FDP_WEBHOOK_SECRET so the receiver
can authenticate the origin.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
import time

import httpx

from fdp.config import settings

TERMINAL_STATUSES = {"completed", "rejected", "error", "needs_review"}

_SECRET = os.environ.get("FDP_WEBHOOK_SECRET", "dev-webhook-secret-change-me")
_RETRIES = 3
_BACKOFF_BASE_S = 0.5
_TIMEOUT_S = 5.0


def sign(body: bytes, secret: str = _SECRET) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def _post_once(url: str, body: bytes, headers: dict) -> int:
    """One delivery attempt; returns the HTTP status. Split out so tests can
    monkeypatch the transport."""
    response = httpx.post(url, content=body, headers=headers, timeout=_TIMEOUT_S)
    return response.status_code


def _deliver(job_id: str, callback_url: str, payload: dict) -> None:
    from fdp.store.jobs import get_job_store  # late import — store calls us

    store = get_job_store()
    body = json.dumps(payload, sort_keys=True).encode()
    headers = {
        "Content-Type": "application/json",
        "X-FDP-Signature": sign(body),
        "X-FDP-Job-Id": job_id,
    }
    for attempt in range(1, _RETRIES + 1):
        try:
            status_code = _post_once(callback_url, body, headers)
            if 200 <= status_code < 300:
                store.append_audit(job_id, "callback.delivered", {
                    "status_code": status_code, "attempt": attempt,
                })
                return
            error = f"HTTP {status_code}"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        if attempt < _RETRIES:
            time.sleep(_BACKOFF_BASE_S * (2 ** (attempt - 1)))
    # Final failure: logged, never raised — the job result is unaffected and
    # remains pollable (§6).
    store.append_audit(job_id, "callback.failed", {
        "attempts": _RETRIES, "last_error": error,
    })


def fire_terminal_callback(job) -> None:
    """Fire-and-forget delivery for a job that just hit a terminal status.

    Idempotent per job: the store marks callback_fired before delivery starts,
    so review-time transitions (needs_review -> completed) don't double-fire.
    """
    payload = {
        "job_id": job.job_id,
        "status": job.status,
        "status_url": f"/v1/documents/{job.job_id}",
        "risk_score": (job.synthesis or {}).get("risk_score"),
        "risk_band": (job.synthesis or {}).get("risk_band"),
        "forced_review": (job.synthesis or {}).get("forced_review", False),
    }
    if settings.celery_eager:
        _deliver(job.job_id, job.callback_url, payload)
    else:
        threading.Thread(
            target=_deliver,
            args=(job.job_id, job.callback_url, payload),
            daemon=True,
        ).start()
