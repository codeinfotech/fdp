"""
BAG — Blocking-Artifact-Grid integrity → PIXEL_MASK (§9.2, deterministic, CPU).

Genuine JPEG imprints 8-pixel-grid edge discontinuities everywhere; a paste,
crop, or resize weakens or shifts that grid locally. Flags blocks whose local
grid strength departs from the image median. Math in _classical.bag_map.
"""

from __future__ import annotations

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.jpeg import _classical
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import ModuleResult

MODULE = "jpeg.bag"


def run(data: bytes, ctx: PipelineContext) -> ModuleResult:
    return _classical.build_result(
        MODULE, ForgeryMethod.SPLICING, "bag", ctx, _classical.bag_map(data)
    )
