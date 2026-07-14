"""
ROADMAP B11 — SqlJobStore indexed lookups (Alembic migration).

find_job_by_content_hash / find_job_by_idempotency_key / list_jobs_by_status
used to full-table-scan and filter in Python. This module verifies, against a
REAL Postgres database (Alembic-migrated, not create_all), that:
  1. the three lookups still behave correctly, and
  2. EXPLAIN confirms each one is an index scan, not a sequential scan.

Skips cleanly (module-level) if no reachable Postgres is configured — this
suite is deliberately hermetic by default (conftest.py forces
FDP_STORE_BACKEND=memory), so this is opt-in, not part of the default run.
Point FDP_TEST_POSTGRES_URL at a scratch database to run it; never the
compose stack's real "fdp" database (this test drops/creates tables).
"""

from __future__ import annotations

import os
import uuid

import pytest
from sqlalchemy import create_engine, text

TEST_DSN = os.environ.get(
    "FDP_TEST_POSTGRES_URL", "postgresql+psycopg2://fdp:fdp@localhost:5432/fdp_test"
)


def _postgres_reachable() -> bool:
    try:
        engine = create_engine(TEST_DSN, pool_pre_ping=True)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        engine.dispose()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _postgres_reachable(),
    reason=f"no reachable Postgres at {TEST_DSN} (set FDP_TEST_POSTGRES_URL)",
)


@pytest.fixture(scope="module")
def store():
    from fdp.config import settings
    from fdp.store.sql import Base, SqlJobStore

    # Point the store at the scratch DB and start from a clean schema so
    # Alembic's own migration history is exercised from zero, not skipped
    # because tables already exist from a previous run.
    original = settings.database_url
    settings.database_url = TEST_DSN
    try:
        engine = create_engine(TEST_DSN)
        Base.metadata.drop_all(engine)
        # alembic_version isn't part of Base.metadata -- drop it too, or a
        # stale stamp claiming "already at head" survives the drop above and
        # the next upgrade silently no-ops against tables that no longer exist.
        with engine.begin() as conn:
            conn.execute(text("DROP TABLE IF EXISTS alembic_version"))
        engine.dispose()
        s = SqlJobStore()
        yield s
    finally:
        settings.database_url = original


def _job(store_module, **overrides):
    from fdp.store.jobs import JobRecord

    defaults = dict(
        job_id=f"job_{uuid.uuid4().hex[:12]}",
        content_hash=f"hash_{uuid.uuid4().hex[:12]}",
        idempotency_key=f"idem_{uuid.uuid4().hex[:12]}",
        status="queued",
    )
    defaults.update(overrides)
    return JobRecord(**defaults)


class TestIndexedLookupsCorrect:
    def test_find_by_content_hash_returns_oldest_match(self, store):
        shared_hash = f"shared_{uuid.uuid4().hex[:12]}"
        j1 = _job(store, content_hash=shared_hash)
        store.create_job(j1)
        j2 = _job(store, content_hash=shared_hash)
        store.create_job(j2)

        found = store.find_job_by_content_hash(shared_hash)
        assert found is not None
        assert found.job_id == j1.job_id  # oldest of the two

    def test_find_by_content_hash_no_match(self, store):
        assert store.find_job_by_content_hash("nonexistent-hash") is None

    def test_find_by_idempotency_key(self, store):
        j = _job(store)
        store.create_job(j)
        found = store.find_job_by_idempotency_key(j.idempotency_key)
        assert found is not None
        assert found.job_id == j.job_id

    def test_find_by_idempotency_key_no_match(self, store):
        assert store.find_job_by_idempotency_key("nonexistent-key") is None

    def test_list_jobs_by_status(self, store):
        marker = uuid.uuid4().hex[:8]
        completed_ids = set()
        for i in range(3):
            j = _job(store, job_id=f"status_test_{marker}_{i}", status="needs_review")
            store.create_job(j)
            completed_ids.add(j.job_id)

        jobs, total = store.list_jobs_by_status("needs_review")
        found_ids = {j.job_id for j in jobs}
        assert completed_ids <= found_ids
        assert total >= 3

    def test_update_job_keeps_indexed_status_in_sync(self, store):
        j = _job(store, status="queued")
        store.create_job(j)
        assert j.job_id not in {x.job_id for x in store.list_jobs_by_status("completed")[0]}

        store.update_job(j.job_id, status="completed")
        found_ids = {x.job_id for x in store.list_jobs_by_status("completed")[0]}
        assert j.job_id in found_ids


class TestIndexedLookupsUseIndexScan:
    """The acceptance bar: EXPLAIN must show an index scan, never a sequential
    scan, for all three queries."""

    def _explain(self, store, sql: str, params: dict) -> str:
        with store.engine.connect() as conn:
            rows = conn.execute(text(f"EXPLAIN {sql}"), params).fetchall()
        return "\n".join(r[0] for r in rows)

    def test_content_hash_lookup_uses_index(self, store):
        plan = self._explain(
            store, "SELECT * FROM jobs WHERE content_hash = :h", {"h": "whatever"}
        )
        assert "Seq Scan" not in plan
        assert "Index Scan" in plan or "Bitmap Index Scan" in plan

    def test_idempotency_key_lookup_uses_index(self, store):
        plan = self._explain(
            store, "SELECT * FROM jobs WHERE idempotency_key = :k LIMIT 1", {"k": "whatever"}
        )
        assert "Seq Scan" not in plan
        assert "Index Scan" in plan or "Bitmap Index Scan" in plan

    def test_status_lookup_uses_index(self, store):
        plan = self._explain(
            store, "SELECT * FROM jobs WHERE status = :s", {"s": "queued"}
        )
        assert "Seq Scan" not in plan
        assert "Index Scan" in plan or "Bitmap Index Scan" in plan


class TestMigrationIdempotent:
    def test_reinstantiating_store_is_a_noop_migration(self, store):
        """alembic upgrade head against an already-current database must not
        raise or re-run migrations that already applied."""
        from fdp.store.sql import SqlJobStore

        SqlJobStore()  # should not raise
