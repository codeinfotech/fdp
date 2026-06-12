"""
Chain-of-custody verification (§11 / CLAUDE.md invariant #8).

Audit events are hash-chained at WRITE time by the job store (store/jobs.py
`chain_hash`): each event's hash covers the previous event's hash, the
sequence number, the actor, and the payload — so any retroactive edit,
deletion, or reorder breaks every hash after it. This module is the READ
side: re-derive the chain from the stored events and report exactly where
(if anywhere) it breaks.

The chain is rooted at the job's audit root (`audit_{job_id}_root`,
prev_hash="genesis" at seq 0) created on ingest.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from fdp.store.jobs import AuditEvent, chain_hash

GENESIS = "genesis"


class ChainVerification(BaseModel):
    valid: bool
    events: int
    # Sequence number of the first event whose hash/linkage fails, else None.
    broken_at_seq: int | None = None
    detail: str | None = None
    failures: list[str] = Field(default_factory=list)


def verify_chain(events: list[AuditEvent]) -> ChainVerification:
    """Recompute every link of a job's audit chain.

    Checks, per event: sequence continuity (0..n-1, no gaps), prev_hash
    linkage to the previous event's stored hash, and the event's own hash
    recomputed over its contents.
    """
    prev = GENESIS
    failures: list[str] = []
    broken_at: int | None = None

    for position, event in enumerate(events):
        problems = []
        if event.seq != position:
            problems.append(f"seq {event.seq} != position {position}")
        if event.prev_hash != prev:
            problems.append("prev_hash does not match previous event's hash")
        recomputed = chain_hash(
            event.prev_hash, event.job_id, event.seq, event.event_type,
            event.actor, event.payload, event.at,
        )
        if recomputed != event.hash:
            problems.append("stored hash does not match recomputed hash")

        if problems:
            failures.append(f"seq {event.seq}: " + "; ".join(problems))
            if broken_at is None:
                broken_at = event.seq
        prev = event.hash

    return ChainVerification(
        valid=not failures,
        events=len(events),
        broken_at_seq=broken_at,
        detail=failures[0] if failures else None,
        failures=failures,
    )
