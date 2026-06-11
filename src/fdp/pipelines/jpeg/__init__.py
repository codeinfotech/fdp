"""
JPEG Pipeline — deterministic CPU half (§9.2).

Phase 3 ships the two CPU modules: ELA (PIXEL_MASK) and the EXIF cross-check
(METADATA_FLAG). The neural detectors (CAT-Net, DocTamper, ManTraNet, TruFor,
MLLM rationale) run through the §7 model adapter on the gpu queue — Phase 4.

Invariant #2: every module here receives the ORIGINAL JPEG bytes. ELA's
internal re-save is a throwaway differencing copy (see ela.py docstring);
nothing re-encoded ever replaces the original buffer.
"""

from __future__ import annotations

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.jpeg import ela, exif_metadata
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import Evidence, ModuleResult


def _errored(module: str, forgery_method: str, tag: str,
             ctx: PipelineContext, exc: Exception) -> ModuleResult:
    # Invariant #7: catch, record, continue — never fail the job for one module.
    return ModuleResult(
        module=module,
        forgery_method=forgery_method,
        pipeline="jpeg",
        page_index=ctx.page_index,
        sub_score=0.0,
        confidence=0.0,
        deterministic=True,
        error=f"{type(exc).__name__}: {exc}",
        evidence=Evidence(tag=tag),  # type: ignore[arg-type]
    )


def run_jpeg_cpu(data: bytes, ctx: PipelineContext) -> list[ModuleResult]:
    results: list[ModuleResult] = []
    try:
        results.append(ela.run(data, ctx))
    except Exception as exc:
        results.append(_errored(
            "jpeg.ela", ForgeryMethod.DIRECT_PIXEL_EDIT_RESAVE, "PIXEL_MASK", ctx, exc,
        ))
    try:
        results.append(exif_metadata.run(data, ctx))
    except Exception as exc:
        results.append(_errored(
            "jpeg.exif_metadata", ForgeryMethod.EXIF_METADATA_FORGERY,
            "METADATA_FLAG", ctx, exc,
        ))
    return results
