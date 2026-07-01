"""
Noise-residual splicing → PIXEL_MASK (§9.3, deterministic, CPU).

Localizes regions whose local noise level departs from the host — a spliced
patch carries its source's noise floor. Deterministic cross-check on the learned
PRNU/Noiseprint++ model (kept INDEPENDENT for co-location). Downweighted to ≈N/A
on no-sensor inputs via sensor_scale. Math in png/_classical.noise_residual_map.
"""

from __future__ import annotations

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.png import _classical
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import ModuleResult

MODULE = "png.noise_residual"


def run(data: bytes, ctx: PipelineContext, sensor_scale: float = 1.0) -> ModuleResult:
    return _classical.build_result(
        MODULE, ForgeryMethod.SPLICING, "noise_residual", ctx,
        _classical.noise_residual_map(data, sensor_scale),
    )
