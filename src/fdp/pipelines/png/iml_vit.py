"""
IML-ViT — copy-move via long-range contextual inconsistency → PIXEL_MASK (§9.3).

First transformer-based IML model: captures the spatial repetition between
source and destination of a duplicated region that CNN-based methods miss.
"""

from __future__ import annotations

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.common.neural import run_neural_module
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import ModuleResult

MODULE = "png.iml_vit"
MODEL = "IML-ViT"


def run(data: bytes, ctx: PipelineContext) -> ModuleResult:
    return run_neural_module(
        module=MODULE,
        model_name=MODEL,
        forgery_method=ForgeryMethod.COPY_MOVE,
        tag="PIXEL_MASK",
        pipeline="png",
        data=data,
        ctx=ctx,
    )
