"""
TruFor / Noiseprint++ — recompression laundering → PIXEL_MASK (§9.2).

Multi-scale noise analysis: the device-linked noise fingerprint persists
through moderate recompression, making this the most robust detector against
WhatsApp-style 2–4× re-saves — the pipeline leans on it exactly when the
DCT-based detectors (CAT-Net/ELA) have been downweighted.
"""

from __future__ import annotations

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.common.neural import run_neural_module
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import ModuleResult

MODULE = "jpeg.trufor"
MODEL = "TruFor/Noiseprint++"


def run(data: bytes, ctx: PipelineContext) -> ModuleResult:
    return run_neural_module(
        module=MODULE,
        model_name=MODEL,
        forgery_method=ForgeryMethod.RECOMPRESSION_LAUNDERING,
        tag="PIXEL_MASK",
        pipeline="jpeg",
        data=data,
        ctx=ctx,
    )
