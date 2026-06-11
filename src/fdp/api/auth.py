"""
v1 auth (ARCHITECTURE.md §6): API key in the X-FDP-Key header, pluggable to
OAuth later. Every authenticated call is audit-logged with a caller identity
derived from the key (never the key itself — chain of custody without leaking
credentials).
"""

from __future__ import annotations

import hashlib
import secrets

from fastapi import Header, HTTPException

from fdp.config import settings


def require_api_key(x_fdp_key: str | None = Header(default=None)) -> str:
    """Validate the API key; return the caller identity for audit logging."""
    if x_fdp_key is None:
        raise HTTPException(status_code=401, detail="Missing X-FDP-Key header")
    if not secrets.compare_digest(x_fdp_key, settings.api_key):
        raise HTTPException(status_code=403, detail="Invalid API key")
    return f"api-key:{hashlib.sha256(x_fdp_key.encode()).hexdigest()[:12]}"
