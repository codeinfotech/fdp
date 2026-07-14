"""
Inpainting / erasure detection → PIXEL_MASK (§9.3, deterministic, CPU).

Flags INTERIOR regions abnormally smoother than their surroundings — the trace
of erased-then-filled content. Suppresses legitimate whitespace by requiring the
smooth patch to be surrounded by content (not touching the page margin).
Math in png/_classical.inpainting_map.
"""

from __future__ import annotations

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.png import _classical
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import ModuleResult

MODULE = "png.inpainting"


def run(data: bytes, ctx: PipelineContext) -> ModuleResult:
    return _classical.build_result(
        MODULE, ForgeryMethod.OBJECT_REMOVAL_BG_CLONING, "inpainting", ctx,
        _classical.inpainting_map(data),
    )
