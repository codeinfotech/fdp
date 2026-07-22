"""
Celery tasks (ARCHITECTURE.md §2, §8.5, §9).

`fdp.triage.run` executes the Triage Node on the cpu queue, persists the
RoutingPlan and audit events, then fans out one task per (page, pipeline)
entry on the queue the RoutingPlan assigned (cpu for PDF structural work,
gpu for image pipelines).

Pipeline tasks run the deterministic (CPU) modules and — Phase 4 — the neural
detectors via the §7 adapter, all on the queue triage assigned. Fan-in: the
job carries a pending-task counter (set before dispatch, incremented per
embedded-image handoff, decremented as each task finishes); the task that
drives it to 0 enqueues `fdp.synthesis.run` on the cpu queue, which turns the
persisted ModuleResults into the final DocumentResult (§10).
"""

from __future__ import annotations

from datetime import datetime, timezone

from fdp.pipelines.common.barcode_decode import decode_symbols, parse_barcode_record
from fdp.pipelines.common.content_extract import extract_content
from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.common.insurance_fields import extract_insurance_fields
from fdp.pipelines.common.perceptual_hash import compute_hashes
from fdp.pipelines.jpeg import run_jpeg_cpu, run_jpeg_neural
from fdp.pipelines.pdf_structural import run_pdf_structural
from fdp.pipelines.png import run_png_cpu, run_png_neural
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

    try:
        _run_triage_body(job_id, job, store, blobs)
    except Exception as exc:  # noqa: BLE001
        # Triage runs before any pipeline, so a crash here has no per-module
        # error path to fall back on (invariant #7). Without this guard the job
        # is left stuck in "processing" forever and the client polls endlessly.
        # End it cleanly as "error" with the reason recorded for the audit trail.
        store.update_job(
            job_id,
            status="error",
            rejection={"reason": "triage_error", "detail": f"{type(exc).__name__}: {exc}"},
            completed_at=datetime.now(timezone.utc),
        )
        store.append_audit(job_id, "triage.error", {"error": f"{type(exc).__name__}: {exc}"})


def _run_triage_body(job_id: str, job, store, blobs) -> None:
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
    # Fan-in counter MUST be set before the first dispatch: in eager mode
    # apply_async runs the task inline, and in distributed mode a fast worker
    # could otherwise decrement past zero before the count exists.
    store.update_job(
        job_id,
        true_format=outcome.true_format,
        routing_plan=plan.model_dump(),
        pending_tasks=len(plan.entries),
    )
    store.append_audit(job_id, "triage.routed", plan.model_dump())

    for entry in plan.entries:
        task = _PIPELINE_TASKS[entry.target_pipeline]
        # Queue assignment comes from the RoutingPlan and matches task_routes;
        # passing it explicitly keeps the §2 split enforced even for ad-hoc sends.
        task.apply_async(args=[job_id, entry.model_dump()], queue=entry.queue)


def _finish_pipeline_task(job_id: str) -> None:
    """Fan-in: the task that drives the counter to 0 triggers synthesis (§10).
    Atomic adjust_pending guarantees exactly one winner across workers."""
    store = get_job_store()
    try:
        remaining = store.adjust_pending(job_id, -1)
    except KeyError:
        return
    if remaining == 0:
        synthesize_document.apply_async(args=[job_id], queue="cpu")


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
):
    """§10.2 inputs: amounts/dates/provider IDs for synthesis-time checks.
    Returns the ExtractedContent (or None on failure) so the caller can apply
    the §11 multilingual downweight before the text-tamper models run.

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
        return None
    # Extract insurance-specific structured fields while raw_text is available.
    # Stores only the parsed field summary, never the raw text (PII-safe).
    # pdf_docinfo is PDF metadata (Producer, CreationDate), not document content.
    ins_fields_dict: dict = {}
    try:
        ins_fields = extract_insurance_fields(
            content.raw_text, content.pdf_docinfo
        )
        # Barcode decode + parse (CARE `barcode` scope). Best-effort: a decode
        # failure must never affect the rest of the field extraction, so it
        # gets its own inner try/except (invariant #7 — no module failure
        # fails the job). data/true_format/page_index are exactly what
        # extract_content() above was called with.
        try:
            symbols = decode_symbols(data, true_format, page_index)
            record = parse_barcode_record(symbols)
            if record is not None:
                ins_fields.barcode_valid = record.valid
                ins_fields.qr_content = record.policy_number
                ins_fields.barcode_name = record.name
                ins_fields.barcode_dob = record.dob
                ins_fields.barcode_policy_number = record.policy_number
                ins_fields.barcode_amount = record.amount
                ins_fields.barcode_gender = record.gender
        except Exception:
            pass
        ins_fields_dict = ins_fields.model_dump(mode="json")
    except Exception:
        pass
    store.append_list(job_id, "extracted_content", [{
        "page_index": page_index,
        "engine": content.engine,
        "amounts": content.amounts,
        "dates": content.dates,
        "provider_ids": content.provider_ids,
        # Structured line-item rows for the §10.2.3 arithmetic check (7.1).
        # Cell text only — no raw paragraph content, no coordinates (PII-safe).
        "rows": [r.model_dump() for r in content.rows],
        "non_latin_ratio": content.non_latin_ratio,
        "locale_flagged": content.locale_flagged,
        # Insurance-specific structured fields for CARE rules (§10 CARE).
        # Parsed-summary only; raw_text never leaves this function (PII/PHI).
        "insurance_fields": ins_fields_dict,
        # PDF metadata (not document content) for CARE metadata rules.
        "pdf_docinfo": content.pdf_docinfo,
        # Numeric word bboxes from OCR (pixel space, top-left origin).
        # Numeric tokens only — no prose/PII stored. Feeds arithmetic-finding
        # box overlays so the review UI can draw boxes on the forged numbers.
        "word_bboxes": content.word_bboxes,
        "img_width": content.img_width,
        "img_height": content.img_height,
        # ROADMAP B8: OCR-confidence signal for the flat-amounts arithmetic
        # fallback's confidence gate (fully_synthetic.py). None on the
        # PDF-text-layer path.
        "amounts_confidence": content.amounts_confidence,
    }])
    if content.locale_flagged:
        # §11 multilingual row — ratio only, never the text itself (PHI-safe).
        store.append_audit(job_id, "pipeline.locale.flagged", {
            "page_index": page_index,
            "non_latin_ratio": round(content.non_latin_ratio, 3),
            "handling": "text-tamper model confidence downweighted",
        })
    return content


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
    try:
        _run_pdf_page(job_id, entry)
    except Exception as exc:
        # Invariant #7: a crashed pipeline task never strands the job — record
        # it and let fan-in proceed so synthesis runs on whatever signals exist.
        store.append_audit(job_id, "pipeline.pdf.task_error", {
            "page_index": entry.get("page_index"),
            "error": f"{type(exc).__name__}: {exc}",
        })
    finally:
        _finish_pipeline_task(job_id)


def _run_pdf_page(job_id: str, entry: dict) -> None:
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
        # Handoff spawns a task triage never counted — register it BEFORE
        # dispatch so the fan-in counter cannot reach 0 early.
        store.adjust_pending(job_id, 1)
        task = _PIPELINE_TASKS[handoff.codec]
        task.apply_async(args=[job_id, {
            "page_index": handoff.page_index,
            "source_kind": "embedded_image",
            "target_pipeline": handoff.codec,
            "queue": "gpu",
            "payload_uri": payload_uri,
        }], queue="gpu")


def _run_image_page(pipeline: str, job_id: str, entry: dict) -> None:
    store = get_job_store()
    blobs = get_blob_store()
    data = blobs.get(entry["payload_uri"])
    ctx = PipelineContext(
        job_id=job_id,
        page_index=entry["page_index"],
        source_kind=entry["source_kind"],
        blob_store=blobs,
    )
    cpu_runner = run_jpeg_cpu if pipeline == "jpeg" else run_png_cpu
    results = cpu_runner(data, ctx)
    _persist_results(job_id, pipeline, results)

    # Content extraction runs BEFORE the neural detectors so the §11
    # multilingual flag can downweight the text-tamper models for this page.
    content = _extract_and_store_content(
        job_id, data, f"image/{pipeline}", entry["page_index"]
    )
    if content is not None and content.locale_flagged:
        ctx.text_tamper_scale = 0.5

    # Neural detectors via the §7 adapter — this task already runs on the gpu
    # queue (§2 split), so warm in-process inference is the right place.
    neural_runner = run_jpeg_neural if pipeline == "jpeg" else run_png_neural
    neural_results, aigc_signal, aigc_confidence = neural_runner(data, ctx)
    _persist_results(job_id, pipeline, neural_results)
    # SDiFL region signal for the synthesis-time fully-synthetic decision
    # (§10.2 / §13: signal collected here, decision made at synthesis). Always
    # record the entry — signal=None / available=False means SDiFL was
    # UNAVAILABLE on this backend (e.g. mps), which synthesis must surface
    # rather than letting the absence read as a clean document.
    # confidence: SDiFL's own confidence (§10.5 aigc_trigger_conf gate) — under
    # the stub backend this is capped at 0.35, letting synthesis tell a stub
    # placeholder apart from a real model's detection at the same score range.
    # no_sensor_class (screenshot / born-digital: no camera sensor) is the
    # runtime signal the §10.5 inpainting-coverage policy keys on — recorded
    # here (format-agnostic flat-block heuristic) so synthesis need not re-read
    # the bytes. It is exactly the class where AI generation/inpainting is most
    # plausible and pixel forensics is weakest (PRNU/CFA already N/A).
    # source_class (ROADMAP B3): runtime source-provenance class the source-aware
    # module calibration keys on. Computed here (bytes in hand) by the SAME helper
    # the fit-pool collectors use, so fit and inference partition identically.
    from fdp.pipelines.common.source_class import source_class_for
    from fdp.pipelines.png.sensor_guard import is_no_sensor_class
    store.append_list(job_id, "aigc_signals", [{
        "page_index": entry["page_index"],
        "pipeline": pipeline,
        "signal": aigc_signal,
        "confidence": aigc_confidence,
        "available": aigc_signal is not None,
        "no_sensor_class": is_no_sensor_class(data),
        "source_class": source_class_for(data, pipeline),
    }])

    _store_page_hashes(job_id, data, entry["page_index"], entry["source_kind"])


def _image_page_task(pipeline: str, job_id: str, entry: dict) -> None:
    try:
        _run_image_page(pipeline, job_id, entry)
    except Exception as exc:
        # Invariant #7 — see run_pdf_page.
        get_job_store().append_audit(job_id, f"pipeline.{pipeline}.task_error", {
            "page_index": entry.get("page_index"),
            "error": f"{type(exc).__name__}: {exc}",
        })
    finally:
        _finish_pipeline_task(job_id)


@app.task(name="fdp.pipeline.jpeg")
def run_jpeg_page(job_id: str, entry: dict) -> None:
    _image_page_task("jpeg", job_id, entry)


@app.task(name="fdp.pipeline.png")
def run_png_page(job_id: str, entry: dict) -> None:
    _image_page_task("png", job_id, entry)


@app.task(name="fdp.synthesis.run")
def synthesize_document(job_id: str) -> None:
    """NODE 5 (§10) — runs once per job, on the cpu queue, after fan-in."""
    from fdp.synthesis import synthesize

    synthesize(job_id)


# Module-level so triage_document can dispatch without import cycles.
_PIPELINE_TASKS = {"pdf": run_pdf_page, "jpeg": run_jpeg_page, "png": run_png_page}
