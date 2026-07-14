"""
Copy-move (clone) detection → PIXEL_MASK (§9.3, deterministic, CPU).

ORB keypoint matching with a DOCUMENT-AWARE suppression of legitimate repeats
(glyphs, ruled lines): only a dominant single-offset cluster spanning a real
area counts. Abstains otherwise. Math in png/_classical.copy_move_map.
"""

from __future__ import annotations

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.png import _classical
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import ModuleResult

MODULE = "png.copy_move"


def run(data: bytes, ctx: PipelineContext) -> ModuleResult:
    return _classical.build_result(
        MODULE, ForgeryMethod.COPY_MOVE, "copy_move", ctx,
        _classical.copy_move_map(data),
    )
