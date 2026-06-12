"""
DocTamper/DTD — tampered text in document JPEG → PIXEL_MASK (§9.2).

The Frequency Perception Head reads the 8×8 JPEG block-artifact grid at
character level — tampered characters break block continuity. Registered with
reads_compression_history=True: receives ORIGINAL bytes (invariant #2).
"""

from __future__ import annotations

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.common.neural import run_neural_module
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import ModuleResult

MODULE = "jpeg.doctamper"
MODEL = "DocTamper/DTD"


def run(data: bytes, ctx: PipelineContext, confidence_scale: float = 1.0) -> ModuleResult:
    return run_neural_module(
        module=MODULE,
        model_name=MODEL,
        forgery_method=ForgeryMethod.TAMPERED_TEXT_JPEG,
        tag="PIXEL_MASK",
        pipeline="jpeg",
        data=data,
        ctx=ctx,
        confidence_scale=confidence_scale,
    )
