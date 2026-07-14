"""
PDF Pipeline — Structural Forensics orchestrator (§9.1, deterministic, CPU).

Runs the four structural modules plus the embedded-image handoff. Per
invariant #7, a module error never fails the job: the exception is caught,
recorded on a ModuleResult with confidence 0, and the remaining modules run.

Document-level modules (xref_revisions, metadata_regex, signature, and the
object_tree revision diff) read the whole file once; the worker invokes them
on the first native page of a job only, so a 50-page PDF doesn't produce 50
identical revision-chain results.
"""

from __future__ import annotations

from collections.abc import Callable

from fdp.pipelines.pdf_structural import (
    embedded_images,
    font_analysis,
    metadata_regex,
    object_tree,
    signature,
    text_ocr_crosscheck,
    xref_revisions,
)
from fdp.pipelines.pdf_structural.embedded_images import ImageHandoff
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import Evidence, ModuleResult


def _errored(module: str, forgery_method: str, tag: str, exc: Exception) -> ModuleResult:
    # Invariant #7: the module ran and failed gracefully — record it, score
    # nothing, and let the rest of the pipeline continue.
    return ModuleResult(
        module=module,
        forgery_method=forgery_method,
        pipeline="pdf",
        page_index=None,
        sub_score=0.0,
        confidence=0.0,
        deterministic=True,
        error=f"{type(exc).__name__}: {exc}",
        evidence=Evidence(tag=tag),  # type: ignore[arg-type]
    )


def _guarded(
    results: list[ModuleResult],
    fn: Callable[[], ModuleResult | list[ModuleResult] | None],
    module: str,
    forgery_method: str,
    tag: str,
) -> None:
    try:
        out = fn()
        if out is None:
            return  # explicit no-op (e.g. text_ocr_crosscheck: nothing to compare)
        results.extend(out if isinstance(out, list) else [out])
    except Exception as exc:
        results.append(_errored(module, forgery_method, tag, exc))


def run_pdf_structural(
    data: bytes, page_index: int, document_level: bool
) -> tuple[list[ModuleResult], list[ImageHandoff]]:
    """Run structural forensics for one routed page.

    Returns (module results, embedded-image handoffs for this page).
    """
    results: list[ModuleResult] = []

    if document_level:
        _guarded(results, lambda: object_tree.run(data),
                 "pdf.object_tree", ForgeryMethod.DIRECT_OBJECT_EDITING,
                 "BYTE_OBJECT_RANGE")
        _guarded(results, lambda: xref_revisions.run(data),
                 "pdf.xref_revisions", ForgeryMethod.INCREMENTAL_UPDATE_ATTACKS,
                 "REVISION_CHAIN")
        _guarded(results, lambda: metadata_regex.run(data),
                 "pdf.metadata_regex", ForgeryMethod.METADATA_MANIPULATION,
                 "METADATA_FLAG")
        _guarded(results, lambda: signature.run(data),
                 "pdf.signature", ForgeryMethod.DIGITAL_SIGNATURE_BYPASS,
                 "SIGNATURE_FLAG")
        _guarded(results, lambda: font_analysis.run(data),
                 "pdf.font_analysis", ForgeryMethod.FONT_RESOURCE_TAMPERING,
                 "METADATA_FLAG")

    # ROADMAP B5: per-page, not document-level -- each page has its own text
    # layer and its own rendered raster to cross-check, same as the embedded-
    # image handoff below.
    _guarded(results, lambda: text_ocr_crosscheck.run(data, page_index),
             "pdf.text_ocr_crosscheck", ForgeryMethod.DIRECT_OBJECT_EDITING,
             "METADATA_FLAG")

    try:
        handoffs = embedded_images.extract_page_images(data, page_index)
    except Exception as exc:
        results.append(_errored(
            "pdf.embedded_images", ForgeryMethod.EMBEDDED_IMAGE_TAMPERING,
            "METADATA_FLAG", exc,
        ))
        handoffs = []

    return results, handoffs
