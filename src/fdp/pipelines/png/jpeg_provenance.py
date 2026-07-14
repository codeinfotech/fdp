"""
"JPEG-was-here" DCT-ghost provenance detector for PNG (ROADMAP B6, Gap #1 / D5).

PNG is lossless, so a genuinely born-digital PNG has no reason to show any
periodic structure at an 8-pixel period -- there is no block-based
quantization step in its history. But if the SAME pixel content was ever
JPEG-compressed and later decoded and re-saved as PNG (a format-shift that
routes the file straight past every JPEG-specific detector -- CAT-Net, ELA,
ADQ, NADQ, BAG never even run, since triage routes by true format), the 8x8
blocking-artifact comb JPEG's quantization imprints on pixel VALUES survives
that single lossless re-encode. That comb is the "ghost": residual evidence
of a compression history the file's own format claims not to have.

Reuses the classical DCT/blocking-grid machinery in
pipelines/jpeg/_classical.py -- specifically `decoded_luma`, which is pure
PIL decode-to-grayscale with no JPEG-bitstream dependency (it works on any
format PIL can open, PNG included), and the same edge-discontinuity-at-each-
of-8-phases technique `bag_map` uses to find its own image's blocking grid.
bag_map itself measures LOCAL deviation from an established grid (tampering
localization inside a known-JPEG image); this module measures the GLOBAL
grid-strength ratio itself -- the "was this ever JPEG-quantized at all"
question, calibrated against the same no-grid threshold (ratio < 1.25)
bag_map already uses for its own abstention.

Ships INERT (ROADMAP B6, same discipline as B5): forgery_method reuses the
verbatim frozen RECOMPRESSION_LAUNDERING string (FORGERY_METHODS.md) --
this is the same compression-history-laundering theme (evading
format-specific forensics by shifting formats), just observed from the
"trace survived, so we caught the laundering attempt" angle rather than
RECOMPRESSION_LAUNDERING's usual "trace was wiped" angle. No
synthesis/weights.yaml entry, so this cannot affect fusion yet; no
synthesis/co_location.py family entry either (co_location.py is under
synthesis/, out of scope for this branch -- see PR description).
"""

from __future__ import annotations

import numpy as np

from fdp.pipelines.common.context import PipelineContext
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import Evidence, ModuleResult

_MODULE = "png.jpeg_provenance"
_MIN_GRID_BLOCKS = 4          # too small to measure an 8-pixel-periodic grid at all
_NO_GRID_RATIO = 1.25         # matches jpeg._classical.bag_map's own abstain threshold
_SCALE = 0.35                 # ratio-above-threshold -> sub_score scaling
_SUB_SCORE_CAP = 0.9


def _grid_strength(gray: np.ndarray) -> tuple[float, tuple[int, int]]:
    """Global 8-pixel-periodic edge-discontinuity ratio (on-grid / off-grid).

    ~1.0 = no periodicity (consistent with a never-JPEG-compressed image).
    Materially above 1.0 = a dominant blocking grid is present -- the
    comb JPEG's quantization imprints, surviving in the pixel values.
    """
    dh = np.abs(2 * gray[:, 1:-1] - gray[:, :-2] - gray[:, 2:])
    dv = np.abs(2 * gray[1:-1, :] - gray[:-2, :] - gray[2:, :])
    col_phase = np.array([dh[:, p::8].mean() for p in range(8)])
    row_phase = np.array([dv[p::8, :].mean() for p in range(8)])
    g_on = 0.5 * (float(col_phase.max()) + float(row_phase.max()))
    g_off = 0.5 * (float(np.median(col_phase)) + float(np.median(row_phase)))
    ratio = g_on / (g_off + 1e-6)
    phase = (int(np.argmax(col_phase)), int(np.argmax(row_phase)))
    return ratio, phase


def run(data: bytes, ctx: PipelineContext) -> ModuleResult:
    from fdp.pipelines.jpeg._classical import decoded_luma

    try:
        gray = decoded_luma(data)
    except Exception as exc:
        return ModuleResult(
            module=_MODULE, forgery_method=ForgeryMethod.RECOMPRESSION_LAUNDERING,
            pipeline="png", page_index=ctx.page_index,
            sub_score=0.0, confidence=0.0, deterministic=True,
            error=f"{type(exc).__name__}: {exc}",
            evidence=Evidence(tag="METADATA_FLAG"),
        )

    h, w = gray.shape
    if h // 8 < _MIN_GRID_BLOCKS or w // 8 < _MIN_GRID_BLOCKS:
        return ModuleResult(
            module=_MODULE, forgery_method=ForgeryMethod.RECOMPRESSION_LAUNDERING,
            pipeline="png", page_index=ctx.page_index,
            sub_score=0.0, confidence=0.2, deterministic=True,
            evidence=Evidence(tag="METADATA_FLAG", metadata_flag={
                "field": "compression_provenance",
                "claimed": "lossless (PNG)",
                "observed": "abstain: image too small to measure an 8-pixel grid",
                "coherent": None,
            }),
        )

    ratio, phase = _grid_strength(gray)
    has_grid = ratio >= _NO_GRID_RATIO
    sub_score = round(
        float(np.clip((ratio - _NO_GRID_RATIO) / _SCALE, 0.0, _SUB_SCORE_CAP)), 4
    ) if has_grid else 0.0
    observed = (
        f"residual 8x8 blocking-grid comb detected (on/off-grid edge ratio "
        f"{ratio:.3f}) -- consistent with prior JPEG compression, despite the "
        f"lossless PNG container" if has_grid else
        f"no residual blocking-grid comb (ratio {ratio:.3f}) -- consistent "
        f"with a genuinely born-digital / never-JPEG-compressed image"
    )
    return ModuleResult(
        module=_MODULE,
        forgery_method=ForgeryMethod.RECOMPRESSION_LAUNDERING,
        pipeline="png",
        page_index=ctx.page_index,
        sub_score=sub_score,
        confidence=0.55 if has_grid else 0.4,
        deterministic=True,
        evidence=Evidence(tag="METADATA_FLAG", metadata_flag={
            "field": "compression_provenance",
            "claimed": "lossless (PNG)",
            "observed": observed,
            "coherent": not has_grid,
            "grid_ratio": round(float(ratio), 4),
            "grid_phase": list(phase),
        }),
    )
