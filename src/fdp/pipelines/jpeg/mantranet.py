"""
ManTraNet — copy-move detection → PIXEL_MASK (§9.2).

End-to-end manipulation tracing (385 manipulation types); here it covers the
DCT-domain block-matching role: near-identical coefficient blocks at source
and destination of a duplicated region.
"""

from __future__ import annotations

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.common.neural import run_neural_module
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import ModuleResult

MODULE = "jpeg.mantranet"
MODEL = "ManTraNet"


def run(data: bytes, ctx: PipelineContext) -> ModuleResult:
    return run_neural_module(
        module=MODULE,
        model_name=MODEL,
        forgery_method=ForgeryMethod.COPY_MOVE,
        tag="PIXEL_MASK",
        pipeline="jpeg",
        data=data,
        ctx=ctx,
    )
