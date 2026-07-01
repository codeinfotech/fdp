"""
ELA — Error Level Analysis → PIXEL_MASK (§9.2, deterministic, CPU).

The classic visual form of double-JPEG detection: re-save the image once at a
known quality and difference it against the original decode. Regions that
were edited and re-saved compress differently from their surroundings and
appear brighter in the error map.

INVARIANT #2 NOTE: ELA *is* a controlled re-encode — of a THROWAWAY COPY in a
separate buffer, used only for differencing. The original bytes are decoded,
never modified, never re-saved over, and the buffer handed onward is always
the original. (What invariant #2 forbids is feeding a re-encoded copy to
compression-history detectors as if it were the original.)

Recompression reality (§9.2): WhatsApp-style 2–4× recompression wipes the
double-JPEG signal. We estimate the original's quality from its quantization
tables and DOWNWEIGHT confidence as quality drops, so laundered inputs
self-downweight in fusion rather than emitting confident noise.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from fdp.pipelines.common.context import PipelineContext
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import Evidence, ModuleResult

_RESAVE_QUALITY = 90
_BLOCK = 16

# Luminance quantization table for JPEG quality 50 (ITU-T T.81 Annex K) —
# baseline for estimating the quality that produced an observed table.
_STD_LUMA_Q50 = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
], dtype=np.float64)


def estimate_jpeg_quality(img: Image.Image) -> int | None:
    """Approximate the save quality from the luminance quantization table."""
    tables = getattr(img, "quantization", None)
    if not tables:
        return None
    table = np.array(tables[min(tables)], dtype=np.float64)
    scale = float(np.mean(table / _STD_LUMA_Q50)) * 100.0
    # Invert the libjpeg scaling law: scale = 5000/Q for Q<50, 200-2Q for Q>=50.
    quality = 5000.0 / scale if scale > 100.0 else (200.0 - scale) / 2.0
    return int(np.clip(round(quality), 1, 100))


def run(data: bytes, ctx: PipelineContext) -> ModuleResult:
    original = Image.open(io.BytesIO(data))
    original.load()
    quality = estimate_jpeg_quality(original)
    rgb = original.convert("RGB")

    # Controlled re-save of a throwaway copy — the differencing step of ELA.
    resave_buffer = io.BytesIO()
    rgb.save(resave_buffer, format="JPEG", quality=_RESAVE_QUALITY)
    resaved = Image.open(resave_buffer).convert("RGB")

    a = np.asarray(rgb, dtype=np.float32)
    b = np.asarray(resaved, dtype=np.float32)
    error = np.abs(a - b).max(axis=2)  # HxW, max channel error
    peak = float(error.max())
    mask = error / peak if peak > 0 else error

    # Localization heuristic: ELA fires when error is CONCENTRATED — a few
    # blocks compressing very differently from the bulk of the image. Score
    # the hottest blocks against a robust scale (p75 of non-zero blocks):
    # uniform recompression gives ratio ≈ 1, a localized fresh-pixel edit
    # pushes the outlier blocks to a multiple of the bulk.
    #
    # Guard: document JPEGs already at or above the resave quality produce
    # near-zero error throughout (98%+ zero blocks). In that case p95 = 0,
    # causing division-by-near-zero → spurious ratio → false 0.9 score.
    # We require at least 5% of blocks to have non-negligible error before
    # computing a ratio; fewer than that → no usable bulk reference → score=0.
    h, w = error.shape
    bh, bw = max(h // _BLOCK, 1), max(w // _BLOCK, 1)
    blocks = error[: bh * _BLOCK, : bw * _BLOCK].reshape(bh, _BLOCK, bw, _BLOCK)
    block_means = blocks.mean(axis=(1, 3))
    nonzero = block_means[block_means > 0.5]  # threshold: ignore near-white-background
    n_total = block_means.size
    if len(nonzero) < max(3, int(n_total * 0.05)):
        # < 5% of blocks have real signal — image at/near resave quality or
        # sparse-texture document: ELA has no meaningful bulk reference.
        sub_score = 0.0
    else:
        bulk = float(np.percentile(nonzero, 50))  # median of content blocks
        hottest = float(np.sort(block_means.ravel())[-3:].mean())
        ratio = hottest / max(bulk, 1e-3)
        sub_score = float(np.clip((ratio - 1.6) / 1.5, 0.0, 0.9))

    # Quality-aware confidence (§9.2): each generation of recompression below
    # the resave quality erodes the signal ELA reads.
    if quality is None:
        confidence = 0.5
    elif quality >= 90:
        confidence = 0.75
    elif quality >= 75:
        confidence = 0.55
    else:
        confidence = 0.35  # laundered territory — lean on Noiseprint++ instead

    mask_uri = ctx.save_mask("ela", mask)

    return ModuleResult(
        module="jpeg.ela",
        forgery_method=ForgeryMethod.DIRECT_PIXEL_EDIT_RESAVE,
        pipeline="jpeg",
        page_index=ctx.page_index,
        sub_score=sub_score,
        confidence=confidence,
        deterministic=True,
        evidence=Evidence(tag="PIXEL_MASK", pixel_mask_uri=mask_uri),
    )
