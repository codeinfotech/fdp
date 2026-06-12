"""
PHI-safe access logging (CLAUDE.md invariant #8: audit every access, never
log document content).

Single helper the API routes call for every read of a job's results or
evidence. The payload is metadata ONLY — endpoint name, optional evidence tag,
caller identity (recorded by the store as the event actor). Document content,
extracted text, filenames-as-content, and blob bytes never pass through here;
`_FORBIDDEN_KEYS` is a tripwire against future regressions.
"""

from __future__ import annotations

from fdp.store.jobs import AuditEvent, JobStore

# Keys that would indicate document content leaking into an access log entry.
_FORBIDDEN_KEYS = {"raw_text", "text", "content", "body", "data", "bytes"}


def log_access(
    store: JobStore,
    job_id: str,
    endpoint: str,
    actor: str,
    detail: dict | None = None,
) -> AuditEvent:
    payload = {"endpoint": endpoint, **(detail or {})}
    leaked = _FORBIDDEN_KEYS.intersection(payload)
    if leaked:
        raise ValueError(
            f"access-log payload may not carry document content keys: {sorted(leaked)}"
        )
    return store.append_audit(job_id, "result.accessed", payload, actor=actor)
