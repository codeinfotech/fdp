"""add indexed content_hash, idempotency_key, status columns with backfill

Revision ID: 5fe5b0094d3f
Revises: 6ac676e6646e
Create Date: 2026-07-14 18:56:12.368992

"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '5fe5b0094d3f'
down_revision: Union[str, None] = '6ac676e6646e'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # ROADMAP B11: content_hash/idempotency_key/status lived only inside the
    # `data` JSON blob, forcing find_job_by_content_hash / find_job_by_idempotency_key
    # / list_jobs_by_status to full-table-scan and filter in Python. Lift them
    # into real indexed columns, backfilled from existing rows, then query the
    # columns directly (store/sql.py).
    op.add_column("jobs", sa.Column("content_hash", sa.String(), nullable=True))
    op.add_column("jobs", sa.Column("idempotency_key", sa.String(), nullable=True))
    op.add_column("jobs", sa.Column("status", sa.String(), nullable=True))

    # Backfill existing rows from the JSON blob (Postgres ->> extracts as text;
    # works on json as well as jsonb, just without jsonb's binary indexing —
    # fine for a one-time backfill UPDATE).
    op.execute(
        "UPDATE jobs SET "
        "content_hash = data->>'content_hash', "
        "idempotency_key = data->>'idempotency_key', "
        "status = data->>'status'"
    )

    op.create_index("ix_jobs_content_hash", "jobs", ["content_hash"])
    op.create_index("ix_jobs_idempotency_key", "jobs", ["idempotency_key"])
    op.create_index("ix_jobs_status", "jobs", ["status"])


def downgrade() -> None:
    op.drop_index("ix_jobs_status", table_name="jobs")
    op.drop_index("ix_jobs_idempotency_key", table_name="jobs")
    op.drop_index("ix_jobs_content_hash", table_name="jobs")
    op.drop_column("jobs", "status")
    op.drop_column("jobs", "idempotency_key")
    op.drop_column("jobs", "content_hash")
