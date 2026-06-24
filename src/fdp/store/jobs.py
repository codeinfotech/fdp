"""
Job store — durable job state + hash-chained audit events.

Two backends behind one synchronous protocol (sync so Celery workers can use
it without an event loop):
  - MemoryJobStore: in-process dict (tests / eager single-process dev).
  - SqlJobStore (store/sql.py): PostgreSQL via SQLAlchemy — the spec's durable
    store (§3), used by docker-compose where API and workers are separate
    processes. Alembic migrations land in Phase 5; tables are created on first
    use for now.

Audit events are hash-chained at write time (chain of custody, §11/CLAUDE.md
invariant #8): each event's hash covers the previous event's hash, so any
retroactive edit breaks the chain. Phase 5 expands this into the full audit/
module; the chain format here is already tamper-evident.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from functools import lru_cache
from threading import Lock
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel, Field

from fdp.config import settings


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def np_fallback(value: Any) -> Any:
    """json.dumps default= hook: coerce types that json cannot serialize.

    Called by _jsonable which uses model_dump() (Python mode, not JSON mode).
    Python-mode dumps return datetime objects for datetime fields and leave
    numpy scalars in untyped dict fields untouched — both land here.
    """
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"Unable to serialize unknown type: {type(value)}")


class JobRecord(BaseModel):
    job_id: str
    status: str = "queued"  # queued | processing | completed | rejected | error | needs_review
    filename: str | None = None
    content_hash: str | None = None
    blob_uri: str | None = None
    true_format: str | None = None
    rejection: dict | None = None
    routing_plan: dict | None = None
    triage_flags: list[dict] = Field(default_factory=list)
    # Phase 3: per-module findings + per-page artifacts for Phase 4 synthesis.
    module_results: list[dict] = Field(default_factory=list)
    page_hashes: list[dict] = Field(default_factory=list)       # §10.1 cross-doc reuse
    extracted_content: list[dict] = Field(default_factory=list)  # §10.2 registry/arithmetic
    # Phase 4: SDiFL region-localization signals (§10.2.1 / §13 — the signal is
    # collected in the image pipelines; the fully-synthetic DECISION runs at
    # synthesis), fan-in counter, synthesis output, and the reviewer verdict.
    aigc_signals: list[dict] = Field(default_factory=list)
    pending_tasks: int = 0     # outstanding pipeline tasks; 0 → synthesis fires
    synthesis: dict | None = None   # DocumentResult fields computed by Node 5
    review: dict | None = None      # human reviewer verdict (§10.6)
    # Phase 5 (§6): signed webhook on terminal state + idempotency/dedupe.
    callback_url: str | None = None
    callback_fired: bool = False
    idempotency_key: str | None = None
    resubmissions: list[dict] = Field(default_factory=list)  # dedupe hits (§6/§9)
    created_at: datetime = Field(default_factory=_utcnow)
    completed_at: datetime | None = None
    # CARE: optional external policy master record — enables needs_reference rules.
    reference_record: dict | None = None


class AuditEvent(BaseModel):
    job_id: str
    seq: int
    event_type: str
    actor: str
    payload: dict
    prev_hash: str
    hash: str
    at: datetime


def chain_hash(prev_hash: str, job_id: str, seq: int, event_type: str,
               actor: str, payload: dict, at: datetime) -> str:
    body = json.dumps(
        {"prev": prev_hash, "job_id": job_id, "seq": seq, "event": event_type,
         "actor": actor, "payload": payload, "at": at.isoformat()},
        sort_keys=True, default=str,
    )
    return hashlib.sha256(body.encode()).hexdigest()


def maybe_fire_callback(store: "JobStore", job_id: str, fields: dict) -> None:
    """§6 webhook hook — call after every update_job, OUTSIDE any store lock.

    update_job is the single choke point every terminal transition passes
    through (triage REJECT, synthesis verdict, reviewer completion), so this
    is where the callback decision lives. Only a write that carries a `status`
    field can fire, which also makes the callback_fired marking update (no
    status key) recursion-safe. Fires at most once per job.
    """
    from fdp.api.callbacks import TERMINAL_STATUSES, fire_terminal_callback

    if fields.get("status") not in TERMINAL_STATUSES:
        return
    job = store.get_job(job_id)
    if job is None or not job.callback_url or job.callback_fired:
        return
    store.update_job(job_id, callback_fired=True)
    fire_terminal_callback(job)


class JobStore(Protocol):
    def create_job(self, job: JobRecord) -> None: ...
    def get_job(self, job_id: str) -> JobRecord | None: ...
    def update_job(self, job_id: str, **fields: Any) -> None: ...
    def find_job_by_content_hash(self, content_hash: str) -> JobRecord | None:
        """Dedupe lookup (§6 idempotency): earliest job with this SHA-256."""
        ...
    def find_job_by_idempotency_key(self, key: str) -> JobRecord | None:
        """Idempotency-Key lookup (§6): the job created under this key."""
        ...
    def append_list(self, job_id: str, field: str, items: list[dict]) -> None:
        """Atomically extend a list field (module_results, page_hashes, ...) —
        pipeline tasks for one job may run concurrently on different workers."""
        ...
    def adjust_pending(self, job_id: str, delta: int) -> int:
        """Atomically add `delta` to pending_tasks and return the new value.
        Fan-in primitive: the pipeline task that drives the counter to 0
        enqueues synthesis — exactly one task wins, even across workers."""
        ...
    def list_other_page_hashes(self, exclude_job_id: str) -> list[dict]:
        """Corpus view for §10.1 cross-document reuse: every page hash from
        every OTHER job, each dict carrying job_id/page_index/phash/dhash."""
        ...
    def list_jobs_by_status(
        self, status: str, offset: int = 0, limit: int = 50
    ) -> tuple[list[JobRecord], int]:
        """Page of jobs in `status` (oldest first) plus the total count —
        backs GET /v1/review/queue."""
        ...
    def append_audit(self, job_id: str, event_type: str, payload: dict,
                     actor: str = "system") -> AuditEvent: ...
    def list_audit(self, job_id: str) -> list[AuditEvent]: ...


def _jsonable(job: JobRecord) -> JobRecord:
    """JSON round-trip a record so stored state never carries numpy types.
    Gives MemoryJobStore the same semantics as the Postgres store (which
    round-trips through a JSON column) — backends must not differ in what
    survives a write, or bugs hide behind the backend choice.

    Uses model_dump() (Python mode, NOT mode='json') so pydantic-core never
    attempts to serialize untyped dict fields itself — it returns them as raw
    Python objects, and json.dumps handles the rest via np_fallback. mode='json'
    would crash on numpy scalars inside list[dict] fields before np_fallback
    ever runs, because pydantic-core's JSON serializer does not know numpy types.
    """
    return JobRecord.model_validate(json.loads(json.dumps(job.model_dump(), default=np_fallback)))


class MemoryJobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, JobRecord] = {}
        self._audit: dict[str, list[AuditEvent]] = {}
        self._lock = Lock()

    def create_job(self, job: JobRecord) -> None:
        with self._lock:
            self._jobs[job.job_id] = _jsonable(job)
            self._audit.setdefault(job.job_id, [])

    def get_job(self, job_id: str) -> JobRecord | None:
        job = self._jobs.get(job_id)
        return job.model_copy(deep=True) if job else None

    def update_job(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs[job_id]
            self._jobs[job_id] = _jsonable(job.model_copy(update=fields))
        # Outside the lock — the hook re-enters update_job to mark fired.
        maybe_fire_callback(self, job_id, fields)

    def find_job_by_content_hash(self, content_hash: str) -> JobRecord | None:
        with self._lock:
            matched = sorted(
                (j for j in self._jobs.values() if j.content_hash == content_hash),
                key=lambda j: j.created_at,
            )
            return matched[0].model_copy(deep=True) if matched else None

    def find_job_by_idempotency_key(self, key: str) -> JobRecord | None:
        with self._lock:
            for job in self._jobs.values():
                if job.idempotency_key == key:
                    return job.model_copy(deep=True)
            return None

    def append_list(self, job_id: str, field: str, items: list[dict]) -> None:
        with self._lock:
            job = self._jobs[job_id]
            merged = list(getattr(job, field)) + items
            self._jobs[job_id] = _jsonable(job.model_copy(update={field: merged}))

    def adjust_pending(self, job_id: str, delta: int) -> int:
        with self._lock:
            job = self._jobs[job_id]
            value = job.pending_tasks + delta
            self._jobs[job_id] = job.model_copy(update={"pending_tasks": value})
            return value

    def list_other_page_hashes(self, exclude_job_id: str) -> list[dict]:
        with self._lock:
            return [
                {"job_id": job.job_id, **entry}
                for job in self._jobs.values()
                if job.job_id != exclude_job_id
                for entry in job.page_hashes
            ]

    def list_jobs_by_status(
        self, status: str, offset: int = 0, limit: int = 50
    ) -> tuple[list[JobRecord], int]:
        with self._lock:
            matched = sorted(
                (j for j in self._jobs.values() if j.status == status),
                key=lambda j: j.created_at,
            )
            page = [j.model_copy(deep=True) for j in matched[offset : offset + limit]]
            return page, len(matched)

    def append_audit(self, job_id: str, event_type: str, payload: dict,
                     actor: str = "system") -> AuditEvent:
        with self._lock:
            chain = self._audit.setdefault(job_id, [])
            seq = len(chain)
            prev = chain[-1].hash if chain else "genesis"
            at = _utcnow()
            event = AuditEvent(
                job_id=job_id, seq=seq, event_type=event_type, actor=actor,
                payload=payload, prev_hash=prev, at=at,
                hash=chain_hash(prev, job_id, seq, event_type, actor, payload, at),
            )
            chain.append(event)
            return event

    def list_audit(self, job_id: str) -> list[AuditEvent]:
        return list(self._audit.get(job_id, []))


@lru_cache(maxsize=1)
def get_job_store() -> JobStore:
    if settings.store_backend == "postgres":
        from fdp.store.sql import SqlJobStore

        return SqlJobStore()
    return MemoryJobStore()
