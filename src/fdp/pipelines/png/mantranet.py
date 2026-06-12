"""
ManTraNet — object removal + background cloning → PIXEL_MASK (§9.3).

Anomaly catch alongside IML-ViT: removal artifacts deviate from expected
pixel statistics even when the cloned fill looks visually seamless.
"""

from __future__ import annotations

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.common.neural import run_neural_module
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import ModuleResult

MODULE = "png.mantranet"
MODEL = "ManTraNet"


def run(data: bytes, ctx: PipelineContext) -> ModuleResult:
    return run_neural_module(
        module=MODULE,
        model_name=MODEL,
        forgery_method=ForgeryMethod.OBJECT_REMOVAL_BG_CLONING,
        tag="PIXEL_MASK",
        pipeline="png",
        data=data,
        ctx=ctx,
    )
