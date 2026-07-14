from __future__ import annotations

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="FDP_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Redis — single URL for local; split for cloud (e.g. Upstash broker +
    # separate result backend).  Both fall back to redis_url when unset.
    redis_url: str = "redis://redis:6379/0"
    celery_broker_url: str = ""
    celery_result_backend: str = ""

    database_url: str = "postgresql+asyncpg://fdp:fdp@postgres:5432/fdp"

    # S3-compatible blob store (MinIO locally, Cloudflare R2 / AWS S3 in cloud).
    s3_endpoint_url: str = "http://minio:9000"
    s3_access_key_id: str = "minioadmin"
    s3_secret_access_key: str = "minioadmin"
    s3_bucket: str = "fdp-documents"

    model_backend: str = "stub"  # stub | forensichub | mps
    max_bytes: int = 104_857_600  # 100 MB

    # Real model checkpoints for FDP_MODEL_BACKEND=mps (Apple Silicon, §7 /
    # Phase 6). Each adapter loads its weights from <weights_dir>/<key>/... —
    # see models/WEIGHTS.md. Empty → the package-local default
    # (src/fdp/models/weights). Git-ignored; never bundled.
    weights_dir: str = ""

    # Warm all neural models once at worker boot (ARCHITECTURE.md §7). Off by
    # default; enabled on the GPU worker so real ForensicHub weights load before
    # the first inference. Harmless in stub mode (StubForensicModel.warmup is a
    # no-op). Tests run eager (no worker boot), so the signal never fires.
    warmup_on_boot: bool = False

    # Resource-limit guards (§8.4 / §11 `resource_limit`)
    max_pdf_objects: int = 100_000
    max_pages: int = 500
    max_pixels: int = 100_000_000  # decoded-pixel cap per image

    # Backend selection. Compose sets postgres/s3; tests and bare-metal dev
    # default to in-process memory + local-dir blobs so no infra is required.
    store_backend: str = "memory"  # memory | postgres
    blob_backend: str = "local"    # local | s3
    blob_dir: str = ".fdp_blobs"

    # True → Celery tasks run inline in-process (tests / single-process dev).
    celery_eager: bool = False

    # Provider-registry lookup backend (§10.2): stub (deterministic, default)
    # or http (NPPES NPI Registry API). Thresholds/weights live in
    # synthesis/weights.yaml, not here — they are fusion tuning, not deploy config.
    registry_backend: str = "stub"  # stub | http

    # v1 API key auth (X-FDP-Key header)
    api_key: str = "dev-insecure-key-change-me"

    @model_validator(mode="after")
    def _celery_url_defaults(self) -> "Settings":
        """Fall back celery_broker_url / celery_result_backend to redis_url."""
        if not self.celery_broker_url:
            self.celery_broker_url = self.redis_url
        if not self.celery_result_backend:
            self.celery_result_backend = self.redis_url
        return self


settings = Settings()
