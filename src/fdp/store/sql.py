"""
PostgreSQL job store (ARCHITECTURE.md §3) — SQLAlchemy, synchronous engine.

Synchronous because Celery workers (the heaviest writers) are sync; the API's
calls are short row operations.

ROADMAP B11: schema is owned by Alembic (`alembic/`), not `create_all` —
migrations were deferred at schema creation and now land properly: an
initial migration reflecting the original create_all-era schema, then a
second lifting `content_hash`/`idempotency_key`/`status` out of the `data`
JSON blob into real indexed columns (with backfill), so the three lookups
below can query the columns directly instead of scanning every row in
Python. `SqlJobStore.__init__` runs `alembic upgrade head` programmatically
(idempotent — a no-op once the database is current) rather than calling
`create_all`, so there is one schema authority, not two competing ones.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from sqlalchemy import JSON, Column, DateTime, Integer, String, create_engine, select
from sqlalchemy.orm import Session, declarative_base

from fdp.config import settings
from fdp.store.jobs import (
    AuditEvent,
    JobRecord,
    _utcnow,
    chain_hash,
    maybe_fire_callback,
    np_fallback,
)

Base = declarative_base()

_REPO_ROOT = Path(__file__).resolve().parents[3]  # src/fdp/store/sql.py -> repo root


class JobRow(Base):
    __tablename__ = "jobs"

    job_id = Column(String, primary_key=True)
    data = Column(JSON, nullable=False)
    # ROADMAP B11: indexed projections of fields inside `data`, kept in sync by
    # create_job/update_job below. `data` remains the single source of truth
    # for everything else; these three columns exist purely so the hot lookups
    # can use an index scan instead of a full-table Python filter.
    content_hash = Column(String, index=True, nullable=True)
    idempotency_key = Column(String, index=True, nullable=True)
    status = Column(String, index=True, nullable=True)


class AuditRow(Base):
    __tablename__ = "audit_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String, index=True, nullable=False)
    seq = Column(Integer, nullable=False)
    event_type = Column(String, nullable=False)
    actor = Column(String, nullable=False)
    payload = Column(JSON, nullable=False)
    prev_hash = Column(String, nullable=False)
    hash = Column(String, nullable=False)
    at = Column(DateTime(timezone=True), nullable=False)


def _sync_dsn(url: str) -> str:
    # Settings carry the asyncpg form for the async API health check; the
    # store uses a sync driver. Swap whatever driver is specified for psycopg2.
    scheme, sep, rest = url.partition("://")
    return f"{scheme.split('+')[0]}+psycopg2{sep}{rest}"


def _run_migrations(dsn: str) -> None:
    """`alembic upgrade head` via the Python API — idempotent, a no-op once the
    database is current. Runs against the SAME dsn the engine below uses, so
    there is exactly one schema authority (ROADMAP B11)."""
    cfg = AlembicConfig(str(_REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(_REPO_ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", dsn)
    alembic_command.upgrade(cfg, "head")


class SqlJobStore:
    def __init__(self) -> None:
        dsn = _sync_dsn(settings.database_url)
        _run_migrations(dsn)
        self.engine = create_engine(dsn, pool_pre_ping=True)

    def create_job(self, job: JobRecord) -> None:
        with Session(self.engine) as s:
            s.add(JobRow(
                job_id=job.job_id,
                data=json.loads(job.model_dump_json(fallback=np_fallback)),
                content_hash=job.content_hash,
                idempotency_key=job.idempotency_key,
                status=job.status,
            ))
            s.commit()

    def get_job(self, job_id: str) -> JobRecord | None:
        with Session(self.engine) as s:
            row = s.get(JobRow, job_id)
            return JobRecord.model_validate(row.data) if row else None

    def update_job(self, job_id: str, **fields: Any) -> None:
        with Session(self.engine) as s:
            row = s.get(JobRow, job_id, with_for_update=True)
            if row is None:
                raise KeyError(job_id)
            job = JobRecord.model_validate(row.data).model_copy(update=fields)
            row.data = json.loads(job.model_dump_json(fallback=np_fallback))
            # Keep the indexed projections in sync with whatever changed.
            if "content_hash" in fields:
                row.content_hash = job.content_hash
            if "idempotency_key" in fields:
                row.idempotency_key = job.idempotency_key
            if "status" in fields:
                row.status = job.status
            s.commit()
        # After commit, outside the session — hook re-enters update_job.
        maybe_fire_callback(self, job_id, fields)

    def find_job_by_content_hash(self, content_hash: str) -> JobRecord | None:
        # ROADMAP B11: index scan on the indexed column, not a full-table
        # Python filter. Candidate set is now small (usually 0-1 rows) since
        # the WHERE clause does the filtering in the database; sorting the
        # (small) result by created_at in Python is cheap.
        with Session(self.engine) as s:
            rows = s.execute(
                select(JobRow).where(JobRow.content_hash == content_hash)
            ).scalars()
            matched = sorted(
                (JobRecord.model_validate(r.data) for r in rows),
                key=lambda j: j.created_at,
            )
            return matched[0] if matched else None

    def find_job_by_idempotency_key(self, key: str) -> JobRecord | None:
        # ROADMAP B11: index scan on the indexed column.
        with Session(self.engine) as s:
            row = s.execute(
                select(JobRow).where(JobRow.idempotency_key == key).limit(1)
            ).scalar_one_or_none()
            return JobRecord.model_validate(row.data) if row else None

    def append_list(self, job_id: str, field: str, items: list[dict]) -> None:
        with Session(self.engine) as s:
            row = s.get(JobRow, job_id, with_for_update=True)
            if row is None:
                raise KeyError(job_id)
            job = JobRecord.model_validate(row.data)
            merged = list(getattr(job, field)) + items
            row.data = json.loads(job.model_copy(update={field: merged}).model_dump_json(fallback=np_fallback))
            s.commit()

    def adjust_pending(self, job_id: str, delta: int) -> int:
        with Session(self.engine) as s:
            row = s.get(JobRow, job_id, with_for_update=True)
            if row is None:
                raise KeyError(job_id)
            job = JobRecord.model_validate(row.data)
            value = job.pending_tasks + delta
            row.data = json.loads(
                job.model_copy(update={"pending_tasks": value}).model_dump_json(fallback=np_fallback)
            )
            s.commit()
            return value

    def list_other_page_hashes(self, exclude_job_id: str) -> list[dict]:
        # Full scan of the jobs table — acceptable for v1 corpus sizes; Phase 5
        # promotes page hashes to their own indexed table (BK-tree / pg_trgm).
        with Session(self.engine) as s:
            rows = s.execute(
                select(JobRow).where(JobRow.job_id != exclude_job_id)
            ).scalars()
            return [
                {"job_id": r.job_id, **entry}
                for r in rows
                for entry in (r.data.get("page_hashes") or [])
            ]

    def list_jobs_by_status(
        self, status: str, offset: int = 0, limit: int = 50
    ) -> tuple[list[JobRecord], int]:
        # ROADMAP B11: index scan on the indexed column. created_at (the sort
        # key) lives inside the JSON document, not a column of its own, so
        # pagination still sorts in Python — but over the already-filtered,
        # typically-small candidate set, not the whole table.
        with Session(self.engine) as s:
            rows = s.execute(
                select(JobRow).where(JobRow.status == status)
            ).scalars()
            matched = sorted(
                (JobRecord.model_validate(r.data) for r in rows),
                key=lambda j: j.created_at,
            )
            return matched[offset : offset + limit], len(matched)

    def append_audit(self, job_id: str, event_type: str, payload: dict,
                     actor: str = "system") -> AuditEvent:
        with Session(self.engine) as s:
            # Serialize all concurrent appends for this job at the DB level.
            # hashtext() is Postgres-native (int4); cast to int8 satisfies
            # pg_advisory_xact_lock's signature. The lock is transaction-scoped
            # (released at commit) so no explicit unlock is needed. Two workers
            # appending to different jobs never contend.
            from sqlalchemy import text as _text
            s.execute(_text("SELECT pg_advisory_xact_lock(hashtext(:jid)::bigint)"), {"jid": job_id})
            last = s.execute(
                select(AuditRow)
                .where(AuditRow.job_id == job_id)
                .order_by(AuditRow.seq.desc())
                .limit(1)
            ).scalar_one_or_none()
            seq = (last.seq + 1) if last else 0
            prev = last.hash if last else "genesis"
            at = _utcnow()
            event = AuditEvent(
                job_id=job_id, seq=seq, event_type=event_type, actor=actor,
                payload=payload, prev_hash=prev, at=at,
                hash=chain_hash(prev, job_id, seq, event_type, actor, payload, at),
            )
            s.add(AuditRow(
                job_id=job_id, seq=seq, event_type=event_type, actor=actor,
                payload=payload, prev_hash=prev, hash=event.hash, at=at,
            ))
            s.commit()
            return event

    def list_audit(self, job_id: str) -> list[AuditEvent]:
        with Session(self.engine) as s:
            rows = s.execute(
                select(AuditRow).where(AuditRow.job_id == job_id).order_by(AuditRow.seq)
            ).scalars()
            return [
                AuditEvent(
                    job_id=r.job_id, seq=r.seq, event_type=r.event_type, actor=r.actor,
                    payload=r.payload, prev_hash=r.prev_hash, hash=r.hash, at=r.at,
                )
                for r in rows
            ]
