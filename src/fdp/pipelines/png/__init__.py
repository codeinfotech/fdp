"""
PNG Pipeline — deterministic CPU half (§9.3).

Phase 3 ships chunk_metadata (METADATA_FLAG). The neural detectors
(PRNU/Noiseprint++, IML-ViT, ManTraNet, CFA/TruFor, DTD+TextSleuth) run
through the §7 model adapter on the gpu queue — Phase 4. No DCT, no ELA:
JPEG-specific signals do not apply to lossless PNG and are never instantiated
here (§9.3).
"""

from __future__ import annotations

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.png import chunk_metadata
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import Evidence, ModuleResult


def run_png_cpu(data: bytes, ctx: PipelineContext) -> list[ModuleResult]:
    try:
        return [chunk_metadata.run(data, ctx)]
    except Exception as exc:
        # Invariant #7: catch, record, continue.
        return [ModuleResult(
            module="png.chunk_metadata",
            forgery_method=ForgeryMethod.PNG_CHUNK_TAMPERING,
            pipeline="png",
            page_index=ctx.page_index,
            sub_score=0.0,
            confidence=0.0,
            deterministic=True,
            error=f"{type(exc).__name__}: {exc}",
            evidence=Evidence(tag="METADATA_FLAG"),
        )]
