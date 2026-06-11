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

from pydantic import BaseModel, Field

from fdp.config import settings


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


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
    created_at: datetime = Field(default_factory=_utcnow)
    completed_at: datetime | None = None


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


class JobStore(Protocol):
    def create_job(self, job: JobRecord) -> None: ...
    def get_job(self, job_id: str) -> JobRecord | None: ...
    def update_job(self, job_id: str, **fields: Any) -> None: ...
    def append_list(self, job_id: str, field: str, items: list[dict]) -> None:
        """Atomically extend a list field (module_results, page_hashes, ...) —
        pipeline tasks for one job may run concurrently on different workers."""
        ...
    def append_audit(self, job_id: str, event_type: str, payload: dict,
                     actor: str = "system") -> AuditEvent: ...
    def list_audit(self, job_id: str) -> list[AuditEvent]: ...


class MemoryJobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, JobRecord] = {}
        self._audit: dict[str, list[AuditEvent]] = {}
        self._lock = Lock()

    def create_job(self, job: JobRecord) -> None:
        with self._lock:
            self._jobs[job.job_id] = job
            self._audit.setdefault(job.job_id, [])

    def get_job(self, job_id: str) -> JobRecord | None:
        job = self._jobs.get(job_id)
        return job.model_copy(deep=True) if job else None

    def update_job(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs[job_id]
            self._jobs[job_id] = job.model_copy(update=fields)

    def append_list(self, job_id: str, field: str, items: list[dict]) -> None:
        with self._lock:
            job = self._jobs[job_id]
            merged = list(getattr(job, field)) + items
            self._jobs[job_id] = job.model_copy(update={field: merged})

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
