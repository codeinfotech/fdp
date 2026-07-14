"""
Triage Node orchestrator (ARCHITECTURE.md §8) — runs on the CPU queue.

Order of operations, exactly as §8.4 demands (hard guards before any routing):
  1. zero-byte / oversize guards
  2. true-format detection (magic bytes — NEVER the extension)
  3. unsupported / unparseable → terminal REJECT (§11)
  4. extension-mismatch / polyglot flags (weak forgery signals)
  5. per-format classification and routing → RoutingPlan

Routing rules (§8.2–8.3):
  - Native PDF pages → PDF structural pipeline (cpu queue).
  - SCANNED-PDF LOOPHOLE: flat image-wrapper pages bypass structural analysis
    entirely (there is no structure to analyze); the embedded image stream is
    extracted and routed by codec — DCTDecode → JPEG, FlateDecode/lossless →
    PNG. Pages are tagged source_kind="scanned_image" so synthesis knows
    structural signals were never available.
  - MIXED-MEDIA SPLIT: per-page routing; each page becomes its own PageResult
    downstream and rolls up at synthesis.
  - Native .jpeg/.png files → their image pipeline (gpu queue), payload is the
    ORIGINAL blob (invariant #2: compression-history models need original bytes).
"""

from __future__ import annotations

import io

from PIL import Image

from fdp.config import settings
from fdp.schemas.methods import (
    FLAG_ACTIVE_CONTENT,
    FLAG_EXTENSION_MISMATCH,
    FLAG_OWNER_LOCKED_PDF,
    FLAG_POLYGLOT,
    FLAG_SCANNED_STRUCTURAL_BYPASS,
)
from fdp.schemas.results import Evidence, ModuleResult, RejectionReason
from fdp.schemas.triage import RouteEntry, RoutingPlan, TriageOutcome
from fdp.store.blobs import BlobStore
from fdp.triage.format_detect import detect_format
from fdp.triage.pdf_classify import classify_pdf

# We enforce our own decoded-pixel cap with an explicit REJECT (§11
# resource_limit) instead of PIL's exception-based bomb guard.
Image.MAX_IMAGE_PIXELS = None

_PIPELINE_FOR_FORMAT = {
    "application/pdf": "pdf",
    "image/jpeg": "jpeg",
    "image/png": "png",
}

SCANNED_PDF_LOOPHOLE_NOTE = (
    "SCANNED-PDF LOOPHOLE: flat image wrapper — structural analysis bypassed "
    "(no structure to analyze); embedded image stream extracted and routed by codec"
)
MIXED_MEDIA_SPLIT_NOTE = (
    "MIXED-MEDIA SPLIT: per-page routing — native-text pages to PDF pipeline, "
    "embedded-image pages to image pipelines by codec"
)


def _rejected(reason: str, detail: str, true_format: str | None = None) -> TriageOutcome:
    return TriageOutcome(
        true_format=true_format,
        rejection=RejectionReason(reason=reason, detail=detail),
    )


def _metadata_flag(
    module: str,
    forgery_method: str,
    pipeline: str,
    metadata: dict,
    sub_score: float,
    page_index: int | None = None,
) -> ModuleResult:
    return ModuleResult(
        module=module,
        forgery_method=forgery_method,
        pipeline=pipeline,  # type: ignore[arg-type]
        page_index=page_index,
        sub_score=sub_score,
        confidence=0.9,
        deterministic=True,
        evidence=Evidence(tag="METADATA_FLAG", metadata_flag=metadata),
    )


def run_triage(
    job_id: str,
    data: bytes,
    filename: str | None,
    blob_uri: str,
    blob_store: BlobStore,
) -> TriageOutcome:
    # ── Hard guards before any routing (§8.4) ──
    if len(data) == 0:
        return _rejected("corrupted_or_zero_byte", "zero-byte file")
    if len(data) > settings.max_bytes:
        return _rejected(
            "file_too_large", f"{len(data)} bytes exceeds FDP_MAX_BYTES={settings.max_bytes}"
        )

    detection = detect_format(data, filename)
    if detection.unsupported:
        # Terminal REJECT — no conversion attempt: re-encoding destroys
        # forensic signal and a silently-converted file breaks chain of custody.
        return _rejected(
            f"unsupported_format:{detection.unsupported}",
            f"plausible but unsupported format: {detection.unsupported}",
        )
    if detection.true_format is None:
        return _rejected("corrupted_or_zero_byte", "no recognizable magic bytes")

    true_format = detection.true_format
    pipeline = _PIPELINE_FOR_FORMAT[true_format]
    flags: list[ModuleResult] = []
    notes: list[str] = []

    if detection.extension_mismatch:
        # Routed by TRUE format; the mismatch is itself a weak forgery signal.
        flags.append(_metadata_flag(
            "triage.format_detect", FLAG_EXTENSION_MISMATCH, pipeline,
            {
                "field": "extension",
                "claimed": detection.claimed_extension,
                "observed": true_format,
                "coherent": False,
            },
            sub_score=0.3,
        ))
    if detection.polyglot:
        flags.append(_metadata_flag(
            "triage.format_detect", FLAG_POLYGLOT, pipeline,
            {
                "field": "magic_bytes",
                "claimed": true_format,
                "observed": detection.polyglot_detail,
                "coherent": False,
            },
            sub_score=0.5,
        ))

    if true_format == "application/pdf":
        return _triage_pdf(job_id, data, blob_uri, blob_store, flags, notes)
    return _triage_native_image(job_id, data, pipeline, blob_uri, flags, notes)


def _triage_native_image(
    job_id: str,
    data: bytes,
    pipeline: str,
    blob_uri: str,
    flags: list[ModuleResult],
    notes: list[str],
) -> TriageOutcome:
    true_format = "image/jpeg" if pipeline == "jpeg" else "image/png"
    try:
        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
            if width * height > settings.max_pixels:
                return _rejected(
                    "resource_limit",
                    f"decoded pixel count {width * height} exceeds cap {settings.max_pixels}",
                    true_format,
                )
            img.verify()
    except Exception as exc:
        return _rejected(
            "corrupted_or_zero_byte", f"truncated/unparseable image: {exc}", true_format
        )

    if pipeline == "png" and b"acTL" in data:
        # Animated PNG (§8.4): process the first frame, note the rest in audit.
        notes.append("animated PNG (acTL chunk): processing first frame only")

    # Payload is the ORIGINAL blob — compression-history detectors must receive
    # the original bytes (invariant #2).
    plan = RoutingPlan(
        job_id=job_id,
        notes=notes,
        entries=[RouteEntry(
            page_index=0,
            source_kind="native_image",
            target_pipeline=pipeline,  # type: ignore[arg-type]
            queue="gpu",
            payload_uri=blob_uri,
        )],
    )
    return TriageOutcome(true_format=true_format, plan=plan, flags=flags)


def _triage_pdf(
    job_id: str,
    data: bytes,
    blob_uri: str,
    blob_store: BlobStore,
    flags: list[ModuleResult],
    notes: list[str],
) -> TriageOutcome:
    classification = classify_pdf(data)
    if classification.rejection:
        return TriageOutcome(
            true_format="application/pdf", rejection=classification.rejection, flags=flags
        )

    if classification.owner_locked:
        flags.append(_metadata_flag(
            "triage.pdf_classify", FLAG_OWNER_LOCKED_PDF, "pdf",
            {
                "field": "encryption",
                "claimed": "unrestricted document",
                "observed": "owner-locked but readable with empty user password",
                "coherent": False,
            },
            sub_score=0.2,
        ))
    if classification.active_content:
        # Sandboxed and flagged, NEVER executed (invariant #4).
        flags.append(_metadata_flag(
            "triage.pdf_classify", FLAG_ACTIVE_CONTENT, "pdf",
            {
                "field": "active_content",
                "claimed": "static document",
                "observed": f"active content present: {classification.active_content}",
                "coherent": False,
            },
            sub_score=0.4,
        ))
        notes.append(
            f"active content {classification.active_content} sandboxed — never executed"
        )

    if classification.doc_kind == "scanned":
        notes.append(SCANNED_PDF_LOOPHOLE_NOTE)
    elif classification.doc_kind == "mixed":
        notes.append(MIXED_MEDIA_SPLIT_NOTE)
        notes.append(SCANNED_PDF_LOOPHOLE_NOTE)

    entries: list[RouteEntry] = []
    for page in classification.pages:
        if page.kind == "native_text":
            # Structural forensics needs the whole file (xref chain, object
            # tree); the payload is the original PDF blob, scoped by page_index.
            entries.append(RouteEntry(
                page_index=page.page_index,
                source_kind="native_text",
                target_pipeline="pdf",
                queue="cpu",
                payload_uri=blob_uri,
            ))
        else:
            extension = "jpg" if page.codec == "jpeg" else "png"
            if page.payload is not None:
                payload_uri = blob_store.put(
                    f"jobs/{job_id}/extracted/page_{page.page_index}.{extension}",
                    page.payload,
                )
            else:
                payload_uri = blob_uri  # extraction failed; pipeline re-extracts
            entries.append(RouteEntry(
                page_index=page.page_index,
                source_kind="scanned_image",
                target_pipeline=page.codec or "png",
                queue="gpu",
                payload_uri=payload_uri,
            ))
            # ROADMAP A3: this page bypassed PDF structural forensics entirely
            # (the scanned-PDF loophole — a flat image wrapper, no object tree
            # to analyze). Fusion must see that explicitly rather than infer
            # "structure was clean" from the mere absence of PDF modules.
            flags.append(_metadata_flag(
                "triage.router", FLAG_SCANNED_STRUCTURAL_BYPASS, "pdf",
                {
                    "field": "structural_analysis",
                    "claimed": "PDF structural forensics available",
                    "observed": "page routed via the scanned-PDF loophole — "
                                 "flat image wrapper, no object tree to analyze",
                    "coherent": False,
                },
                sub_score=0.15,
                page_index=page.page_index,
            ))

    plan = RoutingPlan(job_id=job_id, entries=entries, notes=notes)
    return TriageOutcome(true_format="application/pdf", plan=plan, flags=flags)
