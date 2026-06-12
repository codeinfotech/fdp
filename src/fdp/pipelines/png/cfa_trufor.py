"""
CFA / Bayer pattern disruption via TruFor multi-signal fusion → PIXEL_MASK (§9.3).

Genuine camera PNGs carry a predictable inter-channel color correlation from
Bayer demosaicing; a pasted/edited region breaks it at the boundary. Subject
to the no-sensor guard: a screenshot was never demosaiced, so confidence ≈ 0.
"""

from __future__ import annotations

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.common.neural import run_neural_module
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import ModuleResult

MODULE = "png.cfa_trufor"
MODEL = "TruFor/Noiseprint++"


def run(data: bytes, ctx: PipelineContext, confidence_scale: float = 1.0) -> ModuleResult:
    return run_neural_module(
        module=MODULE,
        model_name=MODEL,
        forgery_method=ForgeryMethod.CFA_BAYER_DISRUPTION,
        tag="PIXEL_MASK",
        pipeline="png",
        data=data,
        ctx=ctx,
        confidence_scale=confidence_scale,
    )
