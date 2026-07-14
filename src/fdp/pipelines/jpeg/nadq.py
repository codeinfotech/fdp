"""
NADQ — Non-Aligned Double Quantization → PIXEL_MASK (§9.2, deterministic, CPU).

Detects a secondary 8×8 blocking grid at a phase offset from the host grid —
the trace of a region pasted from a JPEG whose block grid did not line up.
Complements ADQ (which assumes an aligned grid). Abstains when no coherent
secondary phase stands out. Math in _classical.nadq_map.
"""

from __future__ import annotations

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.jpeg import _classical
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import ModuleResult

MODULE = "jpeg.nadq"


def run(data: bytes, ctx: PipelineContext) -> ModuleResult:
    return _classical.build_result(
        MODULE, ForgeryMethod.SPLICING, "nadq", ctx, _classical.nadq_map(data)
    )
