from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="FDP_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    redis_url: str = "redis://redis:6379/0"
    database_url: str = "postgresql+asyncpg://fdp:fdp@postgres:5432/fdp"
    minio_endpoint: str = "http://minio:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket: str = "fdp-documents"

    model_backend: str = "stub"
    max_bytes: int = 104_857_600  # 100 MB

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


settings = Settings()
