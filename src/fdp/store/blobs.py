"""
Blob store (ARCHITECTURE.md §3) — document bytes, extracted page payloads, masks.

Two backends behind one protocol:
  - LocalBlobStore: a directory on disk (tests / bare-metal dev).
  - S3BlobStore: MinIO/S3 (docker-compose and beyond). Bucket-level encryption
    at rest is MinIO/S3 configuration; access to blobs goes through the API and
    is audit-logged there (chain of custody).

URIs are `local://<relative-path>` or `s3://<bucket>/<key>` so a stored
RoutingPlan stays meaningful regardless of backend.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from fdp.config import settings

logger = logging.getLogger(__name__)


class BlobStore(Protocol):
    def put(self, key: str, data: bytes) -> str:
        """Store bytes under key; return the blob URI."""
        ...

    def get(self, uri: str) -> bytes:
        """Fetch bytes by the URI previously returned from put()."""
        ...


class LocalBlobStore:
    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root or settings.blob_dir)
        # Invariant #8 gap (see docs/audit/ENCRYPTION_AT_REST_DESIGN.md): this
        # backend writes plaintext PHI to disk. Not a crash — a loud warning so
        # the gap is visible instead of silent until the design is implemented.
        logger.warning(
            "LocalBlobStore writing UNENCRYPTED blobs to %s — invariant #8 "
            "(encrypt blobs at rest) is not enforced for the local backend. "
            "See docs/audit/ENCRYPTION_AT_REST_DESIGN.md.", self.root,
        )

    def put(self, key: str, data: bytes) -> str:
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return f"local://{key}"

    def get(self, uri: str) -> bytes:
        if not uri.startswith("local://"):
            raise ValueError(f"Not a local blob URI: {uri}")
        return (self.root / uri.removeprefix("local://")).read_bytes()


class S3BlobStore:
    def __init__(self) -> None:
        import boto3

        self.bucket = settings.s3_bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url,
            aws_access_key_id=settings.s3_access_key_id,
            aws_secret_access_key=settings.s3_secret_access_key,
        )
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except Exception:
            self.client.create_bucket(Bucket=self.bucket)

    def put(self, key: str, data: bytes) -> str:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data)
        return f"s3://{self.bucket}/{key}"

    def get(self, uri: str) -> bytes:
        if not uri.startswith("s3://"):
            raise ValueError(f"Not an s3 blob URI: {uri}")
        bucket, _, key = uri.removeprefix("s3://").partition("/")
        return self.client.get_object(Bucket=bucket, Key=key)["Body"].read()


@lru_cache(maxsize=1)
def get_blob_store() -> BlobStore:
    if settings.blob_backend == "s3":
        return S3BlobStore()
    return LocalBlobStore()
