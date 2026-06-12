"""
DTD + TextSleuth — tampered text in document PNG → MASK_RATIONALE (§9.3).

DTD applies its frequency-aware approach reading noise inconsistency (PNG has
no JPEG artifacts); TextSleuth adds the explainable MLLM layer — a written
description of which text appears tampered and why, alongside the pixel mask.
TextSleuth shares the MLLM serving instance with jpeg/mllm_rationale.py via
the registry (§9.4): one warm model, two pipeline entry points.
"""

from __future__ import annotations

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.common.neural import infer_model, run_neural_module
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import ModuleResult

MODULE = "png.doctamper_textsleuth"
DTD_MODEL = "DocTamper/DTD"
MLLM_MODEL = "TextSleuth"


def run(data: bytes, ctx: PipelineContext) -> ModuleResult:
    # DTD localizes; TextSleuth explains. The mask comes from DTD, the written
    # rationale from the MLLM — combined under one Reference method name.
    explanation = infer_model(MLLM_MODEL, data, ctx, "png")
    result = run_neural_module(
        module=MODULE,
        model_name=DTD_MODEL,
        forgery_method=ForgeryMethod.TAMPERED_TEXT_PNG,
        tag="MASK_RATIONALE",
        pipeline="png",
        data=data,
        ctx=ctx,
        rationale=explanation.rationale,
    )
    return result
