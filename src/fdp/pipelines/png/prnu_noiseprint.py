"""
PRNU / Noiseprint++ — splicing via sensor-noise analysis → PIXEL_MASK (§9.3).

Every camera/scanner leaves a unique PRNU pattern in pixel noise; a spliced
region has the wrong PRNU for its surroundings. More sensitive on lossless PNG
than JPEG (no compression degrades the noise). Subject to the no-sensor guard:
on born-digital input there is no PRNU to read, so confidence ≈ 0.
"""

from __future__ import annotations

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.common.neural import run_neural_module
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import ModuleResult

MODULE = "png.prnu_noiseprint"
MODEL = "TruFor/Noiseprint++"


def run(data: bytes, ctx: PipelineContext, confidence_scale: float = 1.0) -> ModuleResult:
    return run_neural_module(
        module=MODULE,
        model_name=MODEL,
        forgery_method=ForgeryMethod.SPLICING,
        tag="PIXEL_MASK",
        pipeline="png",
        data=data,
        ctx=ctx,
        confidence_scale=confidence_scale,
    )
