"""
CAT-Net — double-JPEG / DCT artifact detection → PIXEL_MASK (§9.2).

CAT-Net reads DCT coefficients directly from the JPEG bitstream: edited pixels
carry a different quantization history than untouched surroundings. INVARIANT
#2: this model is registered with reads_compression_history=True, so the
shared runner hands it the ORIGINAL bytes with no normalization step — a
re-encoded copy would have exactly one (fresh) quantization history and
nothing to detect.
"""

from __future__ import annotations

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.common.neural import run_neural_module
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import ModuleResult

MODULE = "jpeg.catnet"
MODEL = "CAT-Net"


def run(data: bytes, ctx: PipelineContext, confidence_scale: float = 1.0) -> ModuleResult:
    # confidence_scale < 1 when recompression laundering is suspected (§9.2:
    # WhatsApp-style 2–4× re-saves degrade the double-JPEG signal CAT-Net reads).
    return run_neural_module(
        module=MODULE,
        model_name=MODEL,
        forgery_method=ForgeryMethod.DIRECT_PIXEL_EDIT_RESAVE,
        tag="PIXEL_MASK",
        pipeline="jpeg",
        data=data,
        ctx=ctx,
        confidence_scale=confidence_scale,
    )
