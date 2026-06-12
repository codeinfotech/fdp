"""
Human-review routes (§6, §10.5–10.6).

The review queue is the durable job store filtered by status="needs_review" —
every entry got there either by landing in the (intentionally wide) review
band or by forced routing (AI-inpainting suspected / low-confidence
aggregate). A reviewer verdict appends to the hash-chained audit trail with
the caller identity and transitions needs_review → completed; the verdict and
the machine evidence both stay on the record (chain of custody).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from fdp.api.auth import require_api_key
from fdp.store.jobs import get_job_store

router = APIRouter(prefix="/v1", tags=["review"])

_MAX_PAGE_SIZE = 100


class ReviewVerdict(BaseModel):
    verdict: Literal["confirmed_forged", "cleared", "inconclusive"]
    notes: str | None = Field(default=None, max_length=4000)


@router.post("/documents/{job_id}/review")
async def submit_review(
    job_id: str, body: ReviewVerdict, caller: str = Depends(require_api_key)
) -> dict:
    store = get_job_store()
    job = store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown job_id: {job_id}")
    if job.status != "needs_review":
        raise HTTPException(
            status_code=409,
            detail=f"job is {job.status!r}, not awaiting review",
        )

    review = {
        "verdict": body.verdict,
        "notes": body.notes,
        "reviewer": caller,
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
    }
    # Audit first, then transition: the verdict is part of the chain of
    # custody even if the status write were to fail.
    store.append_audit(job_id, "review.verdict", review, actor=caller)
    store.update_job(
        job_id,
        status="completed",
        review=review,
        completed_at=datetime.now(timezone.utc),
    )
    store.append_audit(job_id, "review.completed",
                       {"transition": "needs_review -> completed"}, actor=caller)
    return {"job_id": job_id, "status": "completed", "review": review}


@router.get("/review/queue")
async def review_queue(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=_MAX_PAGE_SIZE),
    caller: str = Depends(require_api_key),
) -> dict:
    """Paginated human-review queue: borderline band + forced-review (§10.5)."""
    store = get_job_store()
    jobs, total = store.list_jobs_by_status(
        "needs_review", offset=(page - 1) * page_size, limit=page_size
    )
    items = []
    for job in jobs:
        synthesis = job.synthesis or {}
        items.append({
            "job_id": job.job_id,
            "created_at": job.created_at,
            "risk_score": synthesis.get("risk_score"),
            "risk_band": synthesis.get("risk_band"),
            "forced_review": synthesis.get("forced_review", False),
            "forced_review_reason": synthesis.get("forced_review_reason"),
            "evidence_index": synthesis.get("evidence_index", {}),
            "status_url": f"/v1/documents/{job.job_id}",
        })
    return {"page": page, "page_size": page_size, "total": total, "items": items}
