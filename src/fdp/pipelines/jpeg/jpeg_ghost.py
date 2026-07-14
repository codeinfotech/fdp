"""
JPEG ghost (Farid 2009) → PIXEL_MASK (§9.2, deterministic, CPU).

Recompresses the decoded image across a quality sweep and localizes regions that
'ghost' (bottom out) at a different quality than the rest — evidence the image
mixes compression histories (splice / paste-then-resave). The sweep re-saves are
THROWAWAY differencing copies; the original buffer is never replaced
(invariant #2). Math in _classical.ghost_map.
"""

from __future__ import annotations

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.jpeg import _classical
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import ModuleResult

MODULE = "jpeg.jpeg_ghost"


def run(data: bytes, ctx: PipelineContext) -> ModuleResult:
    return _classical.build_result(
        MODULE, ForgeryMethod.DIRECT_PIXEL_EDIT_RESAVE, "jpeg_ghost", ctx,
        _classical.ghost_map(data),
    )
