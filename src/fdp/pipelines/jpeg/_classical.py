"""
Shared math for the classical (deterministic, weight-free) JPEG coefficient- and
pixel-domain detectors: ADQ, NADQ, JPEG-ghost, BAG.

WHY this exists: on the default stub backend the neural JPEG detectors are
seeded placeholders, so the only real coefficient signal was ELA. These methods
are genuine, citeable forensics that run on CPU with no weights — they read the
double-quantization / blocking-grid history straight from the ORIGINAL bytes
(invariant #2: decode-only, the bitstream is never re-encoded before analysis).

Each public ``*_map`` function returns ``(sub_score, mask, confidence, meta)``:
- sub_score : float 0..1, the image-level tamper likelihood from this signal
- mask      : HxW float 0..1 localization map (None when the method abstained)
- confidence: float 0..1, quality-aware reliability (laundering erodes these
  signals — we downweight rather than emit confident noise, §9.2)
- meta      : small dict for the evidence/metadata_flag (method params, abstain
  reason) — never PII.

Abstention is first-class (Bhavya "abstain over guess"): a method that cannot
establish its precondition (no double-compression comb, no secondary grid,
too-low quality) returns sub_score≈0 with low confidence and a meta reason,
rather than guessing.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from fdp.pipelines.common.localization import block_map_to_mask as _block_map_to_mask
from fdp.pipelines.common.localization import coherent_region_score as _coherent_region_score

# Zigzag order (DC first); we use the first few AC frequencies for ADQ.
_ZIGZAG = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
]


def decoded_luma(data: bytes) -> np.ndarray:
    """Grayscale float32 HxW from the original bytes — decode only, no re-save."""
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("L"), dtype=np.float32)


def luma_dct_blocks(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """(blocks, qtable) from original JPEG bytes via the crash-isolated reader.

    blocks: (nbh, nbw, 8, 8) integer-quantized luma DCT coefficients.
    qtable: (8, 8) luma quantization table.
    Raises JpegioReadError on any failure (caught by the §11 per-module path).
    """
    from fdp.models._jpegio_subprocess import read_jpeg_dct

    jpeg = read_jpeg_dct(data)
    coef = np.asarray(jpeg["coef_arrays"][0], dtype=np.float32)  # (R, C)
    qno = int(jpeg["quant_tbl_no"][0])
    qtable = np.asarray(jpeg["quant_tables"][qno], dtype=np.float32).reshape(8, 8)
    r, c = coef.shape
    nbh, nbw = r // 8, c // 8
    blocks = (
        coef[: nbh * 8, : nbw * 8]
        .reshape(nbh, 8, nbw, 8)
        .transpose(0, 2, 1, 3)
    )  # (nbh, nbw, 8, 8)
    return blocks, qtable


# --------------------------------------------------------------------------- #
# ADQ — Aligned Double Quantization (coefficient domain)
# --------------------------------------------------------------------------- #
def adq_map(data: bytes, n_freq: int = 6) -> tuple[float, np.ndarray | None, float, dict]:
    """Aligned double-JPEG localization via the coefficient-histogram comb.

    For each low AC frequency, the histogram of quantized coefficients in a
    doubly (aligned) compressed image shows a periodic comb (peaks/empty bins)
    set by the primary quantization step. Authentic doubly-compressed blocks sit
    ON the comb; a region spliced from a singly-compressed source fills the
    forbidden bins. Per block we accumulate, over frequencies, how far its
    coefficients fall OFF the comb → tamper evidence. No clear comb on any
    frequency → abstain (the image was likely only singly compressed).
    """
    blocks, _qtable = luma_dct_blocks(data)
    nbh, nbw = blocks.shape[:2]
    off_comb = np.zeros((nbh, nbw), dtype=np.float32)
    used_freqs = 0

    for zz in _ZIGZAG[1 : 1 + n_freq]:
        fy, fx = divmod(zz, 8)
        coeffs = blocks[:, :, fy, fx]  # (nbh, nbw) integer coeffs at this freq
        vals = coeffs.ravel()
        vmax = int(np.abs(vals).max())
        if vmax < 3:
            continue  # no energy at this frequency
        hist = np.bincount(np.abs(vals).astype(np.int64), minlength=vmax + 1).astype(
            np.float64
        )
        # Detect periodicity in the |coeff| histogram via its DFT (drop DC term).
        spec = np.abs(np.fft.rfft(hist - hist.mean()))
        if spec.size < 3:
            continue
        k = 1 + int(np.argmax(spec[1:]))
        period = (len(hist)) / k
        strength = float(spec[k] / (spec[1:].sum() + 1e-9))
        if period < 2.0 or period > vmax or strength < 0.12:
            continue  # no convincing comb at this frequency → skip it
        period_i = max(2, int(round(period)))
        # Off-comb distance per coefficient value: 0 on a comb tooth, →1 between.
        resid = np.abs(coeffs) % period_i
        dist = np.minimum(resid, period_i - resid) / (period_i / 2.0)
        off_comb += dist.astype(np.float32) * strength
        used_freqs += 1

    if used_freqs == 0:
        return 0.0, None, 0.2, {"abstain": "no aligned double-quant comb detected"}

    off_comb /= used_freqs
    sub_score = _coherent_region_score(off_comb)
    gray = decoded_luma(data)
    mask = _block_map_to_mask(off_comb, gray.shape[0], gray.shape[1])
    confidence = _quality_confidence(data, base=0.6)
    return sub_score, mask, confidence, {"freqs_used": used_freqs}


# --------------------------------------------------------------------------- #
# NADQ — Non-Aligned Double Quantization (secondary blocking grid)
# --------------------------------------------------------------------------- #
def nadq_map(data: bytes) -> tuple[float, np.ndarray | None, float, dict]:
    """Non-aligned double-JPEG localization via a secondary blocking grid.

    A region pasted from a JPEG whose 8×8 grid is offset from the host carries
    its own block boundaries at a different phase. We measure block-edge energy
    and find the dominant grid phase; regions whose LOCAL phase disagrees with
    the global phase reveal a non-aligned paste. Abstains when no coherent
    secondary phase stands out.
    """
    gray = decoded_luma(data)
    h, w = gray.shape
    # Per-pixel block-edge energy (second difference) in each direction.
    dh = np.abs(2 * gray[:, 1:-1] - gray[:, :-2] - gray[:, 2:])  # H x (W-2)
    dv = np.abs(2 * gray[1:-1, :] - gray[:-2, :] - gray[2:, :])  # (H-2) x W

    # Column/row mean edge profiles, folded mod 8 → strength per phase 0..7.
    col_prof = dh.mean(axis=0)
    row_prof = dv.mean(axis=1)
    col_phase = np.array([col_prof[p::8].mean() for p in range(8)])
    row_phase = np.array([row_prof[p::8].mean() for p in range(8)])
    gx = int(np.argmax(col_phase))
    gy = int(np.argmax(row_phase))

    def _phase_contrast(phase_strength: np.ndarray) -> float:
        peak = float(phase_strength.max())
        bulk = float(np.median(phase_strength))
        return peak / max(bulk, 1e-6)

    # If even the PRIMARY grid is weak, the image is not block-structured enough.
    if _phase_contrast(col_phase) < 1.15 and _phase_contrast(row_phase) < 1.15:
        return 0.0, None, 0.2, {"abstain": "no coherent blocking grid"}

    # Local map: per 8×8 block, the phase of its strongest column edge vs the
    # GLOBAL phase. CRITICAL for low false-positives: the local phase is only
    # meaningful where a real, prominent block edge exists. Flat or smoothly
    # textured blocks have no edge and their argmax phase is pure noise — scoring
    # them would light up clean images. We gate on edge prominence (the strongest
    # column edge must clearly exceed the block's own mean) and only anomaly-score
    # those validated blocks.
    bh, bw = h // 8, w // 8
    if bh < 2 or bw < 2:
        return 0.0, None, 0.25, {"abstain": "image too small for grid analysis"}
    block_anom = np.zeros((bh, bw), dtype=np.float32)
    valid = 0
    for by in range(bh):
        ys = slice(by * 8, by * 8 + 8)
        for bx in range(bw):
            cols = dh[ys, max(bx * 8 - 1, 0) : bx * 8 + 7].mean(axis=0)
            if cols.size < 8:
                continue
            cols = cols[:8]
            peak = float(cols.max())
            mean = float(cols.mean())
            # Edge-prominence gate: no clear edge → undefined phase → skip.
            if peak < 1.5 * mean + 1e-6 or peak < 1.0:
                continue
            local_phase = int(np.argmax(cols))
            d = abs(local_phase - gx)
            block_anom[by, bx] = min(d, 8 - d) / 4.0
            valid += 1
    _ = gy  # row phase reserved for a symmetric extension; columns drive the map

    if valid < max(8, (bh * bw) // 20):
        return 0.0, None, 0.3, {"abstain": "too few edged blocks for phase analysis"}

    sub_score = _coherent_region_score(block_anom)
    mask = _block_map_to_mask(block_anom, h, w)
    confidence = _quality_confidence(data, base=0.5)
    return sub_score, mask, confidence, {"global_phase": [gx, gy], "valid_blocks": valid}


# --------------------------------------------------------------------------- #
# JPEG ghost (Farid 2009) — quality-sweep recompression minima
# --------------------------------------------------------------------------- #
def ghost_map(
    data: bytes, q_lo: int = 50, q_hi: int = 95, step: int = 5
) -> tuple[float, np.ndarray | None, float, dict]:
    """Localize spliced regions by the quality at which they 'ghost'.

    Recompress the decoded image across a quality sweep; a region originally
    saved at quality q' shows a local minimum of the recompression difference at
    q≈q'. If different regions bottom out at different qualities, the image mixes
    compression histories → splice. The re-saves here are THROWAWAY differencing
    copies (like ELA); the original buffer is never replaced (invariant #2).
    """
    with Image.open(io.BytesIO(data)) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    h, w = rgb.shape[:2]
    qualities = list(range(q_lo, q_hi + 1, step))
    block = 16
    bh, bw = max(h // block, 1), max(w // block, 1)
    # diff_cube[q] = per-block mean abs difference between image and its q-resave.
    diff_cube = np.zeros((len(qualities), bh, bw), dtype=np.float32)
    pil = Image.fromarray(rgb.astype(np.uint8))
    for qi, q in enumerate(qualities):
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=q)
        with Image.open(buf) as resaved:
            r = np.asarray(resaved.convert("RGB"), dtype=np.float32)
        d = np.abs(rgb - r).mean(axis=2)  # HxW
        trimmed = d[: bh * block, : bw * block].reshape(bh, block, bw, block)
        diff_cube[qi] = trimmed.mean(axis=(1, 3))

    # The ghost is the quality index that minimizes a block's difference. CRITICAL
    # for low false-positives: the argmin is only meaningful where the difference
    # curve has real dynamic range. Flat blocks differ by ~0 at every quality, so
    # their argmin is noise — scoring them lights up clean images. Gate on curve
    # contrast (max−min over the sweep) relative to the global median contrast,
    # and take the consensus quality from validated blocks only.
    contrast = diff_cube.max(axis=0) - diff_cube.min(axis=0)  # (bh, bw)
    med_contrast = float(np.median(contrast))
    valid = contrast > max(med_contrast, 0.5)
    if valid.sum() < max(8, (bh * bw) // 20):
        return 0.0, None, 0.4, {"abstain": "too few textured blocks for ghost analysis"}

    argmin_q = diff_cube.argmin(axis=0).astype(np.float32)  # (bh, bw)
    mode_q = float(np.median(argmin_q[valid]))
    anom = np.zeros((bh, bw), dtype=np.float32)
    anom[valid] = np.abs(argmin_q[valid] - mode_q) / max(len(qualities) - 1, 1)
    sub_score = _coherent_region_score(anom)
    mask = _block_map_to_mask(anom, h, w)
    confidence = _quality_confidence(data, base=0.55)
    return sub_score, mask, confidence, {
        "qualities": [qualities[0], qualities[-1], step],
        "mode_quality": qualities[int(round(mode_q))] if qualities else None,
    }


# --------------------------------------------------------------------------- #
# BAG — Blocking-Artifact-Grid integrity
# --------------------------------------------------------------------------- #
def bag_map(data: bytes) -> tuple[float, np.ndarray | None, float, dict]:
    """Localize where the global 8×8 blocking grid is broken (paste/crop/resize).

    Genuine JPEG imprints edge discontinuities ON the 8-pixel grid far stronger
    than between grid lines. The discriminative signal is therefore the RATIO of
    on-grid to off-grid edge energy, measured per block: high everywhere on an
    authentic image, collapsing only where a paste/resize destroyed or shifted
    the grid. (Raw on-grid energy alone is content-dependent and fires on every
    image — the off-grid normalization is what makes this discriminative.)
    Abstains when the global grid contrast is too weak to be a JPEG at all.
    """
    gray = decoded_luma(data)
    h, w = gray.shape
    dh = np.abs(2 * gray[:, 1:-1] - gray[:, :-2] - gray[:, 2:])  # H x (W-2), col edges
    dv = np.abs(2 * gray[1:-1, :] - gray[:-2, :] - gray[2:, :])  # (H-2) x W, row edges

    bh, bw = h // 8, w // 8
    if bh < 4 or bw < 4:
        return 0.0, None, 0.25, {"abstain": "image too small for grid analysis"}

    # Global check: on-grid edges must dominate off-grid, or this isn't a coherent
    # JPEG grid (e.g. a resaved screenshot) → abstain rather than guess.
    col_phase = np.array([dh[:, p::8].mean() for p in range(8)])
    row_phase = np.array([dv[p::8, :].mean() for p in range(8)])
    g_on = 0.5 * (col_phase.max() + row_phase.max())
    g_off = 0.5 * (np.median(col_phase) + np.median(row_phase))
    if g_on < 1.25 * g_off + 1e-6:
        return 0.0, None, 0.3, {"abstain": "no dominant blocking grid"}
    gx = int(np.argmax(col_phase))
    gy = int(np.argmax(row_phase))

    # Per-block on/off-grid ratio from the block's own edge submatrix. Within an
    # 8-wide span exactly one column sits on the grid (phase gx); the rest are
    # off-grid. Ratio = on-grid edge energy / off-grid edge energy. Authentic
    # JPEG → ratio high everywhere; a broken/shifted grid → ratio collapses.
    col_on_phase = (np.arange(dh.shape[1]) % 8) == gx
    row_on_phase = (np.arange(dv.shape[0]) % 8) == gy
    ratio = np.zeros((bh, bw), dtype=np.float32)
    for by in range(bh):
        ys = slice(by * 8, min(by * 8 + 8, dh.shape[0]))
        ys2 = slice(by * 8, min(by * 8 + 8, dv.shape[0]))
        rmask = row_on_phase[ys2]
        for bx in range(bw):
            xs = slice(bx * 8, min(bx * 8 + 8, dh.shape[1]))
            xs2 = slice(bx * 8, min(bx * 8 + 8, dv.shape[1]))
            cmask = col_on_phase[xs]
            block_dh = dh[ys, xs]
            block_dv = dv[ys2, xs2]
            on = []
            off = []
            if cmask.any() and (~cmask).any():
                on.append(block_dh[:, cmask].mean())
                off.append(block_dh[:, ~cmask].mean())
            if rmask.any() and (~rmask).any():
                on.append(block_dv[rmask, :].mean())
                off.append(block_dv[~rmask, :].mean())
            on_e = float(np.mean(on)) if on else 0.0
            off_e = float(np.mean(off)) if off else 1e-3
            ratio[by, bx] = on_e / (off_e + 1e-3)

    # Anomaly = blocks whose on/off-grid ratio is far BELOW the image median (grid
    # locally broken). Robust z-score via MAD; only the low tail is suspicious.
    median = float(np.median(ratio))
    mad = float(np.median(np.abs(ratio - median))) + 1e-6
    anom = np.clip((median - ratio) / (4.0 * mad), 0.0, 1.0).astype(np.float32)
    sub_score = _coherent_region_score(anom, thresh=0.6)
    mask = _block_map_to_mask(anom, h, w)
    confidence = _quality_confidence(data, base=0.5)
    return sub_score, mask, confidence, {"grid": 8, "phase": [gx, gy]}


def build_result(
    module: str,
    method: str,
    name: str,
    ctx,
    result: tuple[float, np.ndarray | None, float, dict],
):
    """Turn a ``*_map`` output into a PIXEL_MASK ModuleResult (regions populated)."""
    from fdp.pipelines.common.context import regions_from_mask
    from fdp.schemas.results import Evidence, ModuleResult

    sub_score, mask, confidence, _meta = result
    mask_uri = ctx.save_mask(name, mask) if mask is not None else None
    regions = regions_from_mask(mask) if mask is not None else None
    return ModuleResult(
        module=module,
        forgery_method=method,
        pipeline="jpeg",
        page_index=ctx.page_index,
        sub_score=float(sub_score),
        confidence=float(confidence),
        deterministic=True,
        evidence=Evidence(tag="PIXEL_MASK", pixel_mask_uri=mask_uri, regions=regions),
    )


def _quality_confidence(data: bytes, base: float) -> float:
    """Quality-aware confidence: recompression erodes every signal here (§9.2)."""
    from fdp.pipelines.jpeg import ela

    try:
        with Image.open(io.BytesIO(data)) as im:
            quality = ela.estimate_jpeg_quality(im)
    except Exception:
        return base * 0.7
    if quality is None:
        return base * 0.7
    if quality >= 90:
        return base
    if quality >= 75:
        return base * 0.75
    return base * 0.5  # laundered territory
