"""
Triage output contracts (ARCHITECTURE.md §8.5).

The Triage Node emits a RoutingPlan: an ordered list of
(page_index, source_kind, target_pipeline, payload_uri) entries. The router
enqueues one task per (page, pipeline) on the correct queue (cpu/gpu),
records the plan in the job, and writes a triage audit event.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from fdp.schemas.results import ModuleResult, RejectionReason


class RouteEntry(BaseModel):
    page_index: int
    source_kind: Literal[
        "native_text", "embedded_image", "scanned_image", "native_image"
    ]
    target_pipeline: Literal["pdf", "jpeg", "png"]
    # Queue split (§2): deterministic PDF structural work → cpu;
    # neural image pipelines → gpu. Enforced by Celery task_routes; this field
    # records the intent so tests and audit can verify the split.
    queue: Literal["cpu", "gpu"]
    payload_uri: str


class RoutingPlan(BaseModel):
    job_id: str
    entries: list[RouteEntry]
    # Human-readable routing notes for the audit trail, e.g. the scanned-PDF
    # loophole ("structural analysis bypassed — no structure to analyze").
    notes: list[str] = Field(default_factory=list)


class TriageOutcome(BaseModel):
    """Everything the Triage Node decided about one document.

    Exactly one of `rejection` / `plan` is set: a terminal REJECT ends the job
    (§11); otherwise the plan routes every page onward. `flags` carries the
    weak-signal ModuleResults raised during triage (extension mismatch,
    polyglot, active content, owner-locked) for synthesis to fuse later.
    """

    true_format: str | None = None
    rejection: RejectionReason | None = None
    plan: RoutingPlan | None = None
    flags: list[ModuleResult] = Field(default_factory=list)
