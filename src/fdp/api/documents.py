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

from fastapi import APIRouter, Depends, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response

from fdp.api.auth import require_api_key
from fdp.audit import log_access, verify_chain
from fdp.config import settings
from fdp.schemas.results import DocumentResult, RejectionReason
from fdp.store.blobs import get_blob_store
from fdp.store.jobs import JobRecord, get_job_store
from fdp.synthesis.overlay import OverlayManifest, build_overlay_manifest

router = APIRouter(prefix="/v1/documents", tags=["documents"])

_CHUNK = 1024 * 1024


def _new_job_id() -> str:
    return f"doc_{uuid.uuid4().hex[:16]}"


def _dedupe_hit(store, idempotency_key: str | None,
                content_hash: str | None) -> JobRecord | None:
    """§6 idempotency: an explicit Idempotency-Key wins; otherwise identical
    content (SHA-256) dedupes to the earliest job with those bytes."""
    if idempotency_key:
        existing = store.find_job_by_idempotency_key(idempotency_key)
        if existing is not None:
            return existing
    if content_hash:
        return store.find_job_by_content_hash(content_hash)
    return None


@router.post("", status_code=202)
async def submit_document(
    file: UploadFile,
    callback_url: str | None = Form(default=None),
    reference_record: str | None = Form(default=None),  # optional JSON blob for CARE needs_reference rules
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    caller: str = Depends(require_api_key),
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

    # §6 idempotency conflict: an Idempotency-Key is a promise that "this key
    # means this body". Reusing it for DIFFERENT content is a client error
    # (a retry whose payload changed), not a dedupe — we must neither serve the
    # old job nor mint a new one under a key that already means something else.
    # 409 forces the caller to fix the key, preserving idempotency's contract.
    if idempotency_key:
        keyed = store.find_job_by_idempotency_key(idempotency_key)
        if keyed is not None and keyed.content_hash != content_hash:
            store.append_audit(keyed.job_id, "idempotency.conflict", {
                "idempotency_key": idempotency_key,
                "existing_content_hash": keyed.content_hash,
                "submitted_content_hash": content_hash,
                "filename": file.filename,
            }, actor=caller)
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Idempotency-Key {idempotency_key!r} was already used for "
                    f"different content (job {keyed.job_id})"
                ),
            )

    # §6 idempotency/dedupe: identical key or content hash → return the
    # existing job_id AND record the resubmission as cross-document reuse
    # tracking (§9) — one receipt photo submitted under multiple claims is a
    # fraud signal in itself.
    existing = _dedupe_hit(store, idempotency_key, content_hash)
    if existing is not None:
        resubmission = {
            "at": datetime.now(timezone.utc).isoformat(),
            "caller": caller,
            "filename": file.filename,
            # Reference to the matched original: its SHA-256, so a reuse hit
            # in cross_document is traceable to the exact prior bytes.
            "content_hash": existing.content_hash,
            "idempotency_key": idempotency_key,
            "matched_by": "idempotency_key" if (
                idempotency_key and existing.idempotency_key == idempotency_key
            ) else "content_hash",
        }
        store.append_list(existing.job_id, "resubmissions", [resubmission])
        store.append_audit(existing.job_id, "job.resubmitted", resubmission, actor=caller)
        return {
            "job_id": existing.job_id,
            "status_url": f"/v1/documents/{existing.job_id}",
            "deduplicated": True,
        }

    # Parse optional reference_record JSON (CARE needs_reference rules).
    parsed_reference: dict | None = None
    if reference_record:
        import json as _json
        try:
            parsed_reference = _json.loads(reference_record)
            if not isinstance(parsed_reference, dict):
                parsed_reference = None
        except Exception:
            parsed_reference = None

    blob_uri = get_blob_store().put(f"jobs/{job_id}/original", data)
    store.create_job(JobRecord(
        job_id=job_id,
        filename=file.filename,
        content_hash=content_hash,
        blob_uri=blob_uri,
        callback_url=callback_url,
        idempotency_key=idempotency_key,
        reference_record=parsed_reference,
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


def _assemble_document_result(job: JobRecord) -> DocumentResult:
    """Build the §5 envelope from a job's persisted state — the single source
    used by both the poll route and the derived overlay read-model (§6)."""
    # After the Synthesis Node ran, the full §5 envelope comes from its
    # persisted output; before that (queued/processing/rejected) the envelope
    # carries job state and whatever evidence has accumulated so far.
    synthesis = job.synthesis or {}

    # §6/§9: resubmissions (dedupe hits) are cross-document reuse signals that
    # can arrive AFTER synthesis ran — merge them into the §5 block at read time.
    cross_document = synthesis.get("cross_document")
    if job.resubmissions:
        cross_document = {
            **(cross_document or {}),
            "resubmissions": job.resubmissions,
            "duplicate_submission": True,
        }

    return DocumentResult(
        job_id=job.job_id,
        status=job.status,  # type: ignore[arg-type]
        true_format=job.true_format,
        rejection=RejectionReason(**job.rejection) if job.rejection else None,
        pages=synthesis.get("pages", []),
        cross_document=cross_document,
        fully_synthetic=synthesis.get("fully_synthetic"),
        care_assessment=synthesis.get("care_assessment"),
        risk_score=synthesis.get("risk_score"),
        risk_band=synthesis.get("risk_band"),
        raw_soft=synthesis.get("raw_soft"),
        aggregate_confidence=synthesis.get("aggregate_confidence"),
        forced_review=synthesis.get("forced_review", False),
        forced_review_reason=synthesis.get("forced_review_reason"),
        coverage=synthesis.get("coverage"),
        evidence_index=synthesis.get("evidence_index") or _build_evidence_index(job),
        audit_ref=f"audit_{job.job_id}_root",
        created_at=job.created_at,
        completed_at=job.completed_at,
    )


@router.get("/{job_id}")
async def get_document(job_id: str, caller: str = Depends(require_api_key)) -> DocumentResult:
    job = _get_job_or_404(job_id)
    log_access(get_job_store(), job_id, "get_document", caller)
    return _assemble_document_result(job)


def _enrich_overlay_geometry(manifest: OverlayManifest) -> OverlayManifest:
    """Stamp raster dims AND derive tight bbox_norm for every mask overlay.

    The pure manifest builder has no blob access; here at the HTTP layer we open
    each mask PNG, record the page raster size, and compute tight bounding boxes
    around ALL significant hot regions (threshold 0.4, contours >= 0.3% of image
    area). The first region goes on the existing Overlay; each additional region
    gets a cloned Overlay entry so the frontend draws a labelled box per hotspot —
    this is what makes character-level detectors like DocTamper show individual
    boxes on each forged digit rather than one coarse rectangle. Best-effort —
    any failure leaves dims/bbox None without breaking the request.
    """
    import io as _io

    import cv2
    import numpy as np
    from PIL import Image

    from fdp.synthesis.overlay import Overlay as _Overlay

    # Minimum contour area as a fraction of total raster pixels.
    # 0.003 = 0.3% — on a 640×900 image that is ~1728 px, roughly a 40×43 box,
    # large enough to contain a single forged digit at normal receipt resolution.
    _MIN_AREA_FRAC = 0.003
    _MAX_REGIONS = 8  # cap to avoid noise spam on degraded images

    blob_store = get_blob_store()
    for page in manifest.pages:
        extra_overlays: list[_Overlay] = []
        for overlay in page.overlays:
            if overlay.kind != "mask" or not overlay.mask_url:
                continue
            try:
                raw = blob_store.get(overlay.mask_url)
                with Image.open(_io.BytesIO(raw)) as img:
                    rw, rh = img.size
                    if page.raster_w is None:
                        page.raster_w, page.raster_h = rw, rh
                    arr = np.array(img.convert("L"))

                # Derive tight bboxes from all significant hot regions.
                if overlay.bbox_norm is None:
                    thresh = int(arr.max() * 0.40) if arr.max() > 0 else 102
                    _, binary = cv2.threshold(arr, thresh, 255, cv2.THRESH_BINARY)
                    contours, _ = cv2.findContours(
                        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    min_area = rw * rh * _MIN_AREA_FRAC
                    sig = sorted(
                        [c for c in contours if cv2.contourArea(c) >= min_area],
                        key=cv2.contourArea,
                        reverse=True,
                    )[:_MAX_REGIONS]

                    boxes: list[list[float]] = []
                    for c in sig:
                        x, y, cw, ch = cv2.boundingRect(c)
                        # 1% padding — tighter than the old 2% so character-level
                        # boxes don't bleed into adjacent text.
                        pad_x = max(1, int(rw * 0.01))
                        pad_y = max(1, int(rh * 0.01))
                        boxes.append([
                            max(0, x - pad_x) / rw,
                            max(0, y - pad_y) / rh,
                            min(rw, x + cw + pad_x) / rw,
                            min(rh, y + ch + pad_y) / rh,
                        ])

                    if boxes:
                        overlay.bbox_norm = boxes[0]
                        for i, b in enumerate(boxes[1:], start=1):
                            dup = overlay.model_copy(deep=True)
                            dup.id = f"{overlay.id}.r{i}"
                            dup.bbox_norm = b
                            extra_overlays.append(dup)
            except Exception:
                continue
        page.overlays.extend(extra_overlays)
    return manifest


# Backwards-compat alias used by the overlay route below.
_enrich_raster_dims = _enrich_overlay_geometry


@router.get("/{job_id}/overlay")
async def get_overlay(job_id: str, caller: str = Depends(require_api_key)) -> OverlayManifest:
    """Derived overlay read-model (PHASE6_VISUAL_REVIEW.md §2) — render-ready
    geometry for the review UI. Read-only; access is audit-logged (§11)."""
    job = _get_job_or_404(job_id)
    log_access(get_job_store(), job_id, "get_overlay", caller)
    manifest = build_overlay_manifest(_assemble_document_result(job))
    return _enrich_raster_dims(manifest)


@router.get("/{job_id}/source")
async def get_source(job_id: str, caller: str = Depends(require_api_key)) -> Response:
    """Stream the original stored blob verbatim — never re-encoded (§7).

    Content-Type is the detected true_format (ARCHITECTURE.md §8.1).
    Cache headers prevent public caching (PII/PHI — CLAUDE.md invariant #8).
    Every fetch appends a chain-of-custody access event with the caller
    identity and action "source_viewed" (§11).
    """
    job = _get_job_or_404(job_id)
    if job.blob_uri is None:
        raise HTTPException(status_code=404, detail="no source blob (job rejected before storage)")

    data = get_blob_store().get(job.blob_uri)

    content_type = job.true_format or "application/octet-stream"
    store = get_job_store()
    store.append_audit(job_id, "source.accessed", {
        "action": "source_viewed",
        "endpoint": "get_source",
        "content_type": content_type,
        "size_bytes": len(data),
    }, actor=caller)

    return Response(
        content=data,
        media_type=content_type,
        headers={
            "Cache-Control": "no-store, private",
            "Pragma": "no-cache",
            "X-Content-Type-Options": "nosniff",
        },
    )


def _find_overlay(manifest: OverlayManifest, overlay_id: str):
    """Locate an overlay by its stable id across page overlays and doc flags."""
    for page in manifest.pages:
        for overlay in page.overlays:
            if overlay.id == overlay_id:
                return overlay
    for overlay in manifest.doc_flags:
        if overlay.id == overlay_id:
            return overlay
    return None


@router.get("/{job_id}/evidence/{overlay_id}")
async def get_evidence(
    job_id: str, overlay_id: str, caller: str = Depends(require_api_key)
) -> Response:
    """Stream a specific overlay's evidence artifact — the mask PNG addressed by
    its stable manifest id (PHASE6_VISUAL_REVIEW.md §2).

    Keyed by overlay id (not just tag) so multiple masks on one page are each
    fetchable. Read-only; access is audit-logged with caller identity (§11).
    Masks are derived artifacts (PNG), never the original document bytes, so the
    no-re-encode invariant (§7) does not apply to them.
    """
    job = _get_job_or_404(job_id)
    manifest = build_overlay_manifest(_assemble_document_result(job))
    overlay = _find_overlay(manifest, overlay_id)
    if overlay is None or overlay.kind != "mask" or not overlay.mask_url:
        raise HTTPException(
            status_code=404, detail=f"no mask artifact for overlay: {overlay_id}"
        )

    data = get_blob_store().get(overlay.mask_url)
    get_job_store().append_audit(job_id, "evidence.accessed", {
        "action": "mask_viewed",
        "endpoint": "get_evidence",
        "overlay_id": overlay_id,
        "tag": overlay.tag,
        "module": overlay.module,
        "size_bytes": len(data),
    }, actor=caller)

    return Response(
        content=data,
        media_type="image/png",
        headers={
            "Cache-Control": "no-store, private",
            "Pragma": "no-cache",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get("/{job_id}/page/{page_index}")
async def get_page_render(
    job_id: str, page_index: int, caller: str = Depends(require_api_key)
) -> Response:
    """Render a single PDF page to PNG for the review UI (display-only).

    The original PDF blob is opened in-memory and never mutated — forensic
    invariant #2 (CLAUDE.md §7) is preserved. PyMuPDF renders at 2× scale
    (144 DPI) so text is legible on screen. If PyMuPDF is unavailable the
    endpoint returns 501 and the frontend degrades to the findings list.
    """
    try:
        import fitz  # PyMuPDF — optional viewer dep
    except ImportError:
        raise HTTPException(
            status_code=501,
            detail="PDF page rendering requires PyMuPDF (pip install pymupdf)",
        )

    job = _get_job_or_404(job_id)
    if job.blob_uri is None:
        raise HTTPException(status_code=404, detail="no source blob for this job")
    if (job.true_format or "") != "application/pdf":
        raise HTTPException(
            status_code=400, detail="page rendering is only available for PDF documents"
        )

    raw = get_blob_store().get(job.blob_uri)
    try:
        pdf = fitz.open(stream=raw, filetype="pdf")
        if page_index < 0 or page_index >= pdf.page_count:
            raise HTTPException(
                status_code=404,
                detail=f"page {page_index} out of range (document has {pdf.page_count} page(s))",
            )
        page = pdf[page_index]
        # 2× matrix = 144 DPI — readable on screen, reasonable transfer size.
        pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), alpha=False)
        png_bytes = pix.tobytes("png")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF render failed: {exc}") from exc

    get_job_store().append_audit(job_id, "page.rendered", {
        "action": "page_rendered",
        "endpoint": "get_page_render",
        "page_index": page_index,
        "size_bytes": len(png_bytes),
    }, actor=caller)

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={
            "Cache-Control": "no-store, private",
            "Pragma": "no-cache",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get("/{job_id}/audit")
async def get_audit_chain(job_id: str, caller: str = Depends(require_api_key)) -> dict:
    """Hash-chained audit trail for a job (chain of custody), verified on read."""
    _get_job_or_404(job_id)
    store = get_job_store()
    events = store.list_audit(job_id)
    # Tamper-evidence: re-derive every link before returning the chain.
    verification = verify_chain(events)
    store.append_audit(job_id, "audit.accessed", {
        "endpoint": "get_audit_chain", "chain_valid": verification.valid,
    }, actor=caller)
    return {
        "job_id": job_id,
        "audit_ref": f"audit_{job_id}_root",
        "chain_valid": verification.valid,
        "chain_verification": verification.model_dump(),
        "events": [event.model_dump(mode="json") for event in events],
    }


@router.get("/{job_id}/modules")
async def get_module_results(job_id: str, caller: str = Depends(require_api_key)) -> dict:
    """Raw per-module forensic findings (§9) — inspection/demo endpoint.

    Phase 4 synthesis folds these into pages[] with risk rollup; until then
    this is the direct view of what the pipelines found.
    """
    job = _get_job_or_404(job_id)
    log_access(get_job_store(), job_id, "get_module_results", caller)
    return {"job_id": job_id, "module_results": job.module_results}


@router.get("/{job_id}/routing-plan")
async def get_routing_plan(job_id: str, caller: str = Depends(require_api_key)) -> dict:
    """The Triage Node's RoutingPlan (§8.5) — inspection/demo endpoint."""
    job = _get_job_or_404(job_id)
    log_access(get_job_store(), job_id, "get_routing_plan", caller)
    if job.routing_plan is None:
        raise HTTPException(status_code=404, detail="no routing plan (rejected or still queued)")
    return job.routing_plan
