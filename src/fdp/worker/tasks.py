"""
Celery tasks (ARCHITECTURE.md §2, §8.5).

`fdp.triage.run` executes the Triage Node on the cpu queue, persists the
RoutingPlan and audit events, then fans out one task per (page, pipeline)
entry on the queue the RoutingPlan assigned (cpu for PDF structural work,
gpu for image pipelines).

The pipeline tasks are Phase 3/4 work; the placeholders here record receipt in
the audit chain so the fan-out is observable end-to-end in Phase 2.
"""

from __future__ import annotations

from datetime import datetime, timezone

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


def _record_pipeline_receipt(pipeline: str, job_id: str, entry: dict) -> None:
    # Phase 3 replaces this placeholder with the real pipeline modules.
    get_job_store().append_audit(job_id, "pipeline.received", {
        "pipeline": pipeline, **entry,
    })


@app.task(name="fdp.pipeline.pdf")
def run_pdf_page(job_id: str, entry: dict) -> None:
    _record_pipeline_receipt("pdf", job_id, entry)


@app.task(name="fdp.pipeline.jpeg")
def run_jpeg_page(job_id: str, entry: dict) -> None:
    _record_pipeline_receipt("jpeg", job_id, entry)


@app.task(name="fdp.pipeline.png")
def run_png_page(job_id: str, entry: dict) -> None:
    _record_pipeline_receipt("png", job_id, entry)


# Module-level so triage_document can dispatch without import cycles.
_PIPELINE_TASKS = {"pdf": run_pdf_page, "jpeg": run_jpeg_page, "png": run_png_page}
