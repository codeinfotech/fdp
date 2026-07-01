"""
ADQ — Aligned Double Quantization → PIXEL_MASK (§9.2, deterministic, CPU).

Reads the luma DCT coefficient histograms from the ORIGINAL JPEG bitstream
(invariant #2) and localizes regions that fall OFF the double-quantization comb
— the signature of content spliced from a differently-compressed source into an
aligned doubly-compressed host. Abstains when no comb is present (single
compression). Math in _classical.adq_map.
"""

from __future__ import annotations

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.jpeg import _classical
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import ModuleResult

MODULE = "jpeg.adq"


def run(data: bytes, ctx: PipelineContext) -> ModuleResult:
    return _classical.build_result(
        MODULE, ForgeryMethod.SPLICING, "adq", ctx, _classical.adq_map(data)
    )
