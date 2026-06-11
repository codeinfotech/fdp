"""
Celery tasks (ARCHITECTURE.md §2, §8.5, §9).

`fdp.triage.run` executes the Triage Node on the cpu queue, persists the
RoutingPlan and audit events, then fans out one task per (page, pipeline)
entry on the queue the RoutingPlan assigned (cpu for PDF structural work,
gpu for image pipelines).

Phase 3: the pipeline tasks run the deterministic (CPU) modules for real —
PDF structural forensics, ELA, EXIF/chunk metadata, perceptual hashing, and
content extraction. ModuleResults persist on the job; each module is audit-
logged. The neural detectors join via the §7 adapter in Phase 4; synthesis
(fusion, rollup, bands) turns these results into a DocumentResult in Phase 4.
"""

from __future__ import annotations

from datetime import datetime, timezone

from fdp.pipelines.common.content_extract import extract_content
from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.common.perceptual_hash import compute_hashes
from fdp.pipelines.jpeg import run_jpeg_cpu
from fdp.pipelines.pdf_structural import run_pdf_structural
from fdp.pipelines.png import run_png_cpu
from fdp.schemas.results import ModuleResult
from fdp.store.blobs import get_blob_store
from fdp.store.jobs import get_job_store
from fdp.triage.router import run_triage
from fdp.worker.app import app


@app.task(name="fdp.triage.run")
def triage_document(job_id: str) -> None:
    store = get_job_store()
    blobs = get_blob_store()

    job = store.get_job(job_id)
    if job is None or job.blob_uri is None:
        return
    store.update_job(job_id, status="processing")
    store.append_audit(job_id, "triage.started", {"filename": job.filename})

    data = blobs.get(job.blob_uri)
    outcome = run_triage(job_id, data, job.filename, job.blob_uri, blobs)

    store.append_audit(job_id, "triage.format_detected", {
        "true_format": outcome.true_format,
        "detected_by": "magic bytes (extension never trusted)",
    })

    flags = [flag.model_dump(mode="json") for flag in outcome.flags]
    if flags:
        store.update_job(job_id, triage_flags=flags)
        for flag in flags:
            store.append_audit(job_id, "triage.flag", flag)

    if outcome.rejection is not None:
        store.update_job(
            job_id,
            status="rejected",
            true_format=outcome.true_format,
            rejection=outcome.rejection.model_dump(),
            completed_at=datetime.now(timezone.utc),
        )
        store.append_audit(job_id, "triage.rejected", outcome.rejection.model_dump())
        return

    plan = outcome.plan
    assert plan is not None
    store.update_job(
        job_id,
        true_format=outcome.true_format,
        routing_plan=plan.model_dump(),
    )
    store.append_audit(job_id, "triage.routed", plan.model_dump())

    for entry in plan.entries:
        task = _PIPELINE_TASKS[entry.target_pipeline]
        # Queue assignment comes from the RoutingPlan and matches task_routes;
        # passing it explicitly keeps the §2 split enforced even for ad-hoc sends.
        task.apply_async(args=[job_id, entry.model_dump()], queue=entry.queue)


def _persist_results(job_id: str, pipeline: str, results: list[ModuleResult]) -> None:
    store = get_job_store()
    dumped = [r.model_dump(mode="json") for r in results]
    store.append_list(job_id, "module_results", dumped)
    for result in dumped:
        store.append_audit(job_id, f"pipeline.{pipeline}.module", {
            "module": result["module"],
            "forgery_method": result["forgery_method"],
            "sub_score": result["sub_score"],
            "confidence": result["confidence"],
            "tag": result["evidence"]["tag"],
            "error": result["error"],
        })


def _extract_and_store_content(
    job_id: str, data: bytes, true_format: str, page_index: int | None
) -> None:
    """§10.2 inputs: amounts/dates/provider IDs for synthesis-time checks.

    raw_text is document content — PII/PHI. It stays OUT of the job record and
    audit log (invariant #8: never log document content); only the parsed
    field summary persists, in the encrypted-at-rest blob path if needed later.
    """
    store = get_job_store()
    try:
        content = extract_content(data, true_format, page_index)
    except Exception as exc:
        store.append_audit(job_id, "pipeline.content_extract.error", {
            "page_index": page_index, "error": f"{type(exc).__name__}: {exc}",
        })
        return
    store.append_list(job_id, "extracted_content", [{
        "page_index": page_index,
        "engine": content.engine,
        "amounts": content.amounts,
        "dates": content.dates,
        "provider_ids": content.provider_ids,
    }])


def _store_page_hashes(job_id: str, data: bytes, page_index: int | None,
                       source_kind: str) -> None:
    store = get_job_store()
    try:
        hashes = compute_hashes(data)
    except Exception as exc:
        store.append_audit(job_id, "pipeline.perceptual_hash.error", {
            "page_index": page_index, "error": f"{type(exc).__name__}: {exc}",
        })
        return
    store.append_list(job_id, "page_hashes", [{
        "page_index": page_index,
        "source_kind": source_kind,
        "phash": hashes.phash,
        "dhash": hashes.dhash,
    }])


def _is_document_level_entry(job_id: str, entry: dict) -> bool:
    """Document-level PDF modules run once — on the lowest native-text page."""
    job = get_job_store().get_job(job_id)
    if job is None or job.routing_plan is None:
        return entry["page_index"] == 0
    native_pages = [
        e["page_index"] for e in job.routing_plan["entries"]
        if e["target_pipeline"] == "pdf"
    ]
    return bool(native_pages) and entry["page_index"] == min(native_pages)


@app.task(name="fdp.pipeline.pdf")
def run_pdf_page(job_id: str, entry: dict) -> None:
    store = get_job_store()
    blobs = get_blob_store()
    data = blobs.get(entry["payload_uri"])
    page_index = entry["page_index"]
    document_level = _is_document_level_entry(job_id, entry)

    results, handoffs = run_pdf_structural(data, page_index, document_level)
    _persist_results(job_id, "pdf", results)

    if document_level:
        _extract_and_store_content(job_id, data, "application/pdf", None)

    # REQUIRED HANDOFF (§9.1.5): every embedded image — even in a native PDF —
    # goes to the image pipelines by codec. Structural forensics is completely
    # blind to print-and-rescan; only the image pipelines can see it.
    for handoff in handoffs:
        extension = "jpg" if handoff.codec == "jpeg" else "png"
        payload_uri = blobs.put(
            f"jobs/{job_id}/embedded/p{handoff.page_index}_obj{handoff.obj_id}.{extension}",
            handoff.payload,
        )
        store.append_audit(job_id, "pipeline.pdf.embedded_image_handoff", {
            "page_index": handoff.page_index,
            "obj_id": handoff.obj_id,
            "codec": handoff.codec,
            "payload_uri": payload_uri,
            "covers_methods": ["Embedded image tampering", "Print-and-rescan laundering"],
        })
        task = _PIPELINE_TASKS[handoff.codec]
        task.apply_async(args=[job_id, {
            "page_index": handoff.page_index,
            "source_kind": "embedded_image",
            "target_pipeline": handoff.codec,
            "queue": "gpu",
            "payload_uri": payload_uri,
        }], queue="gpu")


def _run_image_page(pipeline: str, job_id: str, entry: dict) -> None:
    blobs = get_blob_store()
    data = blobs.get(entry["payload_uri"])
    ctx = PipelineContext(
        job_id=job_id,
        page_index=entry["page_index"],
        source_kind=entry["source_kind"],
        blob_store=blobs,
    )
    runner = run_jpeg_cpu if pipeline == "jpeg" else run_png_cpu
    results = runner(data, ctx)
    _persist_results(job_id, pipeline, results)

    _store_page_hashes(job_id, data, entry["page_index"], entry["source_kind"])
    _extract_and_store_content(
        job_id, data, f"image/{pipeline}", entry["page_index"]
    )
    # Neural detectors for this page run via the §7 adapter in Phase 4.


@app.task(name="fdp.pipeline.jpeg")
def run_jpeg_page(job_id: str, entry: dict) -> None:
    _run_image_page("jpeg", job_id, entry)


@app.task(name="fdp.pipeline.png")
def run_png_page(job_id: str, entry: dict) -> None:
    _run_image_page("png", job_id, entry)


# Module-level so triage_document can dispatch without import cycles.
_PIPELINE_TASKS = {"pdf": run_pdf_page, "jpeg": run_jpeg_page, "png": run_png_page}
