"""
Provider registry validation (§10.2.2) — NPI / Health Facility Registry lookup.

The Reference calls registry validation THE most reliable signal for fully
synthetic documents: a non-existent provider beats any pixel analysis. The
external HTTP call sits behind the ProviderRegistry interface; selection is
config-driven (FDP_REGISTRY_BACKEND=stub|http).

- StubProviderRegistry (default): deterministic, no network. Treats any
  Luhn-valid NPI as registered EXCEPT those starting with "999" — a reserved
  test prefix so fixtures can exercise the invalid-NPI risk floor.
- HttpNpiRegistry: the real NPPES NPI Registry API (CMS). Lookup failures
  (timeout, 5xx) return None = "unknown", never False — an outage must not
  push every in-flight claim to the 0.8 risk floor.
"""

from __future__ import annotations

from typing import Protocol

import httpx

from fdp.config import settings

_NPPES_URL = "https://npiregistry.cms.hhs.gov/api/"
_HTTP_TIMEOUT_S = 5.0


class ProviderRegistry(Protocol):
    def provider_exists(self, provider_id: str) -> bool | None:
        """True = registered, False = not found, None = lookup unavailable."""
        ...


class StubProviderRegistry:
    """Deterministic offline registry — the stub-mode acceptance target."""

    UNREGISTERED_PREFIX = "999"

    def provider_exists(self, provider_id: str) -> bool | None:
        return not provider_id.startswith(self.UNREGISTERED_PREFIX)


class HttpNpiRegistry:
    """NPPES NPI Registry API lookup (https://npiregistry.cms.hhs.gov)."""

    def provider_exists(self, provider_id: str) -> bool | None:
        try:
            resp = httpx.get(
                _NPPES_URL,
                params={"version": "2.1", "number": provider_id},
                timeout=_HTTP_TIMEOUT_S,
            )
            resp.raise_for_status()
            return int(resp.json().get("result_count", 0)) > 0
        except Exception:
            return None  # unknown, not invalid — see module docstring


def get_registry() -> ProviderRegistry:
    if settings.registry_backend == "http":
        return HttpNpiRegistry()
    return StubProviderRegistry()
