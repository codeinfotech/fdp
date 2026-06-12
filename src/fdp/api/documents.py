"""
Document ingestion + polling routes (ARCHITECTURE.md §6).

POST /v1/documents NEVER blocks on inference (CLAUDE.md invariant #6): it
stores the blob, creates the job + audit root, enqueues triage on the cpu
queue, and returns 202 with a job_id and status URL. Results are polled via
GET. Every access is audit-logged with the caller identity (chain of custody).
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, UploadFile

from fdp.api.auth import require_api_key
from fdp.config import settings
from fdp.schemas.results import DocumentResult, RejectionReason
from fdp.store.blobs import get_blob_store
from fdp.store.jobs import JobRecord, get_job_store

router = APIRouter(prefix="/v1/documents", tags=["documents"])

_CHUNK = 1024 * 1024


def _new_job_id() -> str:
    return f"doc_{uuid.uuid4().hex[:16]}"


@router.post("", status_code=202)
async def submit_document(
    file: UploadFile, caller: str = Depends(require_api_key)
) -> dict:
    store = get_job_store()
    job_id = _new_job_id()

    # Stream the upload, stopping one chunk past the size cap so an oversize
    # body can't exhaust memory before we reject it.
    data = b""
    oversize = False
    while chunk := await file.read(_CHUNK):
        data += chunk
        if len(data) > settings.max_bytes:
            oversize = True
            break

    content_hash = hashlib.sha256(data).hexdigest() if not oversize else None

    if oversize:
        # Terminal REJECT (§11 file_too_large), still delivered async-style:
        # the client gets a normal 202 + job_id and reads the rejection on poll.
        job = JobRecord(job_id=job_id, status="rejected", filename=file.filename,
                        rejection={
                            "reason": "file_too_large",
                            "detail": f"upload exceeds FDP_MAX_BYTES={settings.max_bytes}",
                        },
                        completed_at=datetime.now(timezone.utc))
        store.create_job(job)
        store.append_audit(job_id, "job.created",
                           {"filename": file.filename, "oversize": True}, actor=caller)
        store.append_audit(job_id, "triage.rejected", job.rejection or {}, actor=caller)
        return {"job_id": job_id, "status_url": f"/v1/documents/{job_id}"}

    blob_uri = get_blob_store().put(f"jobs/{job_id}/original", data)
    store.create_job(JobRecord(
        job_id=job_id,
        filename=file.filename,
        content_hash=content_hash,
        blob_uri=blob_uri,
    ))
    store.append_audit(job_id, "job.created", {
        "filename": file.filename,
        "content_hash": content_hash,
        "size_bytes": len(data),
    }, actor=caller)

    # Enqueue triage on the cpu queue — the request returns immediately.
    from fdp.worker.tasks import triage_document

    triage_document.apply_async(args=[job_id], queue="cpu")

    return {"job_id": job_id, "status_url": f"/v1/documents/{job_id}"}


def _build_evidence_index(job: JobRecord) -> dict:
    """§5 evidence_index: tag → [evidence pointers], from triage flags and
    every persisted ModuleResult. RISK_SCORE joins at synthesis (Phase 4)."""
    index: dict[str, list] = {}

    def add(tag: str, pointer: object) -> None:
        if pointer is not None:
            index.setdefault(tag, []).append(pointer)

    for flag in job.triage_flags:
        add("METADATA_FLAG", flag.get("evidence", {}).get("metadata_flag"))

    for result in job.module_results:
        evidence = result.get("evidence", {})
        tag = evidence.get("tag")
        if tag == "PIXEL_MASK":
            add(tag, evidence.get("pixel_mask_uri"))
        elif tag == "BYTE_OBJECT_RANGE":
            for entry in evidence.get("byte_object_range") or []:
                add(tag, {"obj_id": entry.get("obj_id"), "page": entry.get("page")})
        elif tag == "METADATA_FLAG":
            add(tag, evidence.get("metadata_flag"))
        elif tag == "MASK_RATIONALE":
            add(tag, evidence.get("pixel_mask_uri"))
        elif tag == "REVISION_CHAIN":
            add(tag, evidence.get("revision_chain"))
        elif tag == "SIGNATURE_FLAG":
            add(tag, evidence.get("signature_flag"))
    return index


def _get_job_or_404(job_id: str) -> JobRecord:
    job = get_job_store().get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown job_id: {job_id}")
    return job


@router.get("/{job_id}")
async def get_document(job_id: str, caller: str = Depends(require_api_key)) -> DocumentResult:
    job = _get_job_or_404(job_id)
    store = get_job_store()
    store.append_audit(job_id, "result.accessed", {"endpoint": "get_document"}, actor=caller)

    # After the Synthesis Node ran, the full §5 envelope comes from its
    # persisted output; before that (queued/processing/rejected) the envelope
    # carries job state and whatever evidence has accumulated so far.
    synthesis = job.synthesis or {}

    return DocumentResult(
        job_id=job.job_id,
        status=job.status,  # type: ignore[arg-type]
        true_format=job.true_format,
        rejection=RejectionReason(**job.rejection) if job.rejection else None,
        pages=synthesis.get("pages", []),
        cross_document=synthesis.get("cross_document"),
        fully_synthetic=synthesis.get("fully_synthetic"),
        risk_score=synthesis.get("risk_score"),
        risk_band=synthesis.get("risk_band"),
        forced_review=synthesis.get("forced_review", False),
        forced_review_reason=synthesis.get("forced_review_reason"),
        evidence_index=synthesis.get("evidence_index") or _build_evidence_index(job),
        audit_ref=f"audit_{job.job_id}_root",
        created_at=job.created_at,
        completed_at=job.completed_at,
    )


@router.get("/{job_id}/audit")
async def get_audit_chain(job_id: str, caller: str = Depends(require_api_key)) -> dict:
    """Hash-chained audit trail for a job (chain of custody)."""
    _get_job_or_404(job_id)
    store = get_job_store()
    events = store.list_audit(job_id)
    store.append_audit(job_id, "audit.accessed", {"endpoint": "get_audit_chain"}, actor=caller)
    return {
        "job_id": job_id,
        "events": [event.model_dump(mode="json") for event in events],
    }


@router.get("/{job_id}/modules")
async def get_module_results(job_id: str, caller: str = Depends(require_api_key)) -> dict:
    """Raw per-module forensic findings (§9) — inspection/demo endpoint.

    Phase 4 synthesis folds these into pages[] with risk rollup; until then
    this is the direct view of what the pipelines found.
    """
    job = _get_job_or_404(job_id)
    get_job_store().append_audit(
        job_id, "result.accessed", {"endpoint": "get_module_results"}, actor=caller
    )
    return {"job_id": job_id, "module_results": job.module_results}


@router.get("/{job_id}/routing-plan")
async def get_routing_plan(job_id: str, caller: str = Depends(require_api_key)) -> dict:
    """The Triage Node's RoutingPlan (§8.5) — inspection/demo endpoint."""
    job = _get_job_or_404(job_id)
    get_job_store().append_audit(
        job_id, "result.accessed", {"endpoint": "get_routing_plan"}, actor=caller
    )
    if job.routing_plan is None:
        raise HTTPException(status_code=404, detail="no routing plan (rejected or still queued)")
    return job.routing_plan
