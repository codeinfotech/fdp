from __future__ import annotations

import asyncpg
import httpx
import redis.asyncio as aioredis
from fastapi import APIRouter, HTTPException

from fdp.config import settings

router = APIRouter(tags=["health"])


@router.get("/healthz")
async def liveness() -> dict:
    return {"status": "ok"}


@router.get("/readyz")
async def readiness() -> dict:
    """Readiness = every backend THIS deployment is configured to use answers.

    §6 says readyz "checks Redis, Postgres, MinIO" — true for the
    docker-compose deployment, where all three are in play. On a bare-metal
    demo host (memory store, local blobs, eager Celery — the M1 demo per
    SPRINT.md's Day-21 deliverable) none of those services exist, and probing
    them anyway made /readyz permanently 503 on a perfectly healthy demo.
    Each check now runs only when the corresponding backend is configured;
    skipped checks are reported as "skipped (<reason>)" so an operator can
    still see what was and wasn't probed.
    """
    checks: dict[str, str] = {}

    # Redis — the Celery broker. Irrelevant when tasks run eagerly in-process.
    if settings.celery_eager:
        checks["redis"] = "skipped (celery_eager)"
    else:
        try:
            r = aioredis.from_url(settings.redis_url, socket_connect_timeout=2)
            await r.ping()
            await r.aclose()
            checks["redis"] = "ok"
        except Exception as exc:
            checks["redis"] = f"error: {exc}"

    # Postgres (asyncpg direct — no SQLAlchemy overhead for a health ping)
    if settings.store_backend != "postgres":
        checks["postgres"] = f"skipped (store_backend={settings.store_backend})"
    else:
        try:
            dsn = settings.database_url.replace("postgresql+asyncpg://", "postgresql://")
            conn = await asyncpg.connect(dsn, timeout=3)
            await conn.execute("SELECT 1")
            await conn.close()
            checks["postgres"] = "ok"
        except Exception as exc:
            checks["postgres"] = f"error: {exc}"

    # S3/MinIO — endpoint check (MinIO: /minio/health/live; generic S3 probes
    # will fail this path, which is acceptable for cloud deployments).
    if settings.blob_backend != "s3":
        checks["s3"] = f"skipped (blob_backend={settings.blob_backend})"
    else:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                resp = await client.get(f"{settings.s3_endpoint_url}/minio/health/live")
                checks["s3"] = "ok" if resp.status_code == 200 else f"http {resp.status_code}"
        except Exception as exc:
            checks["s3"] = f"error: {exc}"

    failed = [k for k, v in checks.items()
              if v != "ok" and not v.startswith("skipped")]
    if failed:
        raise HTTPException(
            status_code=503,
            detail={"checks": checks, "failed": failed},
        )
    return {"status": "ready", "checks": checks}
