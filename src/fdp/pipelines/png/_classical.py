"""
Shared math for the classical (deterministic, weight-free) PNG pixel-domain
detectors: noise-residual splicing, copy-move, and inpainting/erasure.

PNG is lossless, so there is no DCT/double-quant history (Layer-2 abstains, §9.3).
Detection rests on pixel-domain statistics: foreign sensor noise (splice), near-
duplicate regions (copy-move), and abnormally smooth filled areas (erasure).

Dependability discipline (Bhavya): every method ABSTAINS outside its competence
and scores by the largest CONTIGUOUS anomaly (common.localization), so benign
documents — full of whitespace and repeated glyphs, the dominant false-positive
sources — stay quiet. Screenshots/born-digital PNGs have no sensor noise; the
caller passes a low ``sensor_scale`` (png/sensor_guard.py) to downweight the
noise-based methods to ≈N/A rather than let them guess.

Each ``*_map`` returns ``(sub_score, mask, confidence, meta)`` like the JPEG side.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from fdp.pipelines.common.localization import block_map_to_mask, coherent_region_score

_BLOCK = 16


def _decoded_gray(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("L"), dtype=np.float32)


def _block_grid(h: int, w: int) -> tuple[int, int]:
    return max(h // _BLOCK, 1), max(w // _BLOCK, 1)


def _residual(gray: np.ndarray) -> np.ndarray:
    """High-pass noise residual = image − median-filtered image.

    The median filter removes structure/edges far better than Gaussian, leaving
    sensor/processing noise. Texture leaks in at edges, which is why downstream
    scoring uses robust per-block statistics and coherence, not raw residual.
    """
    import cv2

    med = cv2.medianBlur(gray.astype(np.uint8), 3).astype(np.float32)
    return gray - med


# --------------------------------------------------------------------------- #
# Noise-residual splicing
# --------------------------------------------------------------------------- #
def noise_residual_map(
    data: bytes, sensor_scale: float = 1.0
) -> tuple[float, np.ndarray | None, float, dict]:
    """Localize regions whose local noise level departs from the image norm.

    A spliced region carries the noise floor of its source, not the host. We map
    per-block residual standard deviation and flag a CONTIGUOUS region whose
    noise sits far from the robust image median (either too high or too low).
    Abstains on near-uniform-noise images (nothing to compare against).
    """
    gray = _decoded_gray(data)
    h, w = gray.shape
    bh, bw = _block_grid(h, w)
    if bh < 4 or bw < 4:
        return 0.0, None, 0.3, {"abstain": "image too small for noise analysis"}
    res = _residual(gray)
    trimmed = res[: bh * _BLOCK, : bw * _BLOCK].reshape(bh, _BLOCK, bw, _BLOCK)
    local_std = trimmed.std(axis=(1, 3))  # (bh, bw)

    median = float(np.median(local_std))
    mad = float(np.median(np.abs(local_std - median))) + 1e-6
    if median < 0.3:
        # Essentially noiseless (screenshot / vector render) → no sensor signal.
        return 0.0, None, 0.2 * sensor_scale, {"abstain": "no sensor noise present"}
    # Two-sided robust deviation; a spliced patch differs from the host either way.
    z = np.abs(local_std - median) / (4.0 * mad)
    anom = np.clip(z, 0.0, 1.0).astype(np.float32)
    sub_score = coherent_region_score(anom, thresh=0.6)
    mask = block_map_to_mask(anom, h, w)
    confidence = 0.5 * sensor_scale
    return sub_score, mask, confidence, {"median_noise": round(median, 3)}


# --------------------------------------------------------------------------- #
# Copy-move (block + keypoint), document-aware
# --------------------------------------------------------------------------- #
def copy_move_map(data: bytes) -> tuple[float, np.ndarray | None, float, dict]:
    """Detect a region duplicated elsewhere in the SAME image (clone).

    ORB keypoints + mutual descriptor matching; matches that share a consistent
    translation offset and span a contiguous area are a clone. DOCUMENT-AWARE
    suppression (the dominant false-positive source): repeated glyphs / ruled
    lines produce many tiny matches at MANY different small offsets — we keep
    only the single dominant large offset supported by a spatial cluster, and
    require the matched span to exceed a minimum area. Abstains when matches are
    few or no offset dominates.
    """
    import cv2

    gray = _decoded_gray(data)
    h, w = gray.shape
    g8 = gray.astype(np.uint8)
    orb = cv2.ORB_create(nfeatures=2000)
    kps, desc = orb.detectAndCompute(g8, None)
    if desc is None or len(kps) < 20:
        return 0.0, None, 0.3, {"abstain": "too few keypoints"}

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(desc, desc)
    # Drop self-matches and near-neighbours (must be a real displacement).
    min_dist = 0.05 * (h + w)
    offsets: list[tuple[float, float]] = []
    pts: list[tuple[tuple, tuple]] = []
    for m in matches:
        if m.queryIdx == m.trainIdx:
            continue
        p1 = kps[m.queryIdx].pt
        p2 = kps[m.trainIdx].pt
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        if (dx * dx + dy * dy) ** 0.5 < min_dist:
            continue
        offsets.append((round(dx / 8) * 8, round(dy / 8) * 8))  # quantize offset
        pts.append((p1, p2))
    if len(offsets) < 8:
        return 0.0, None, 0.35, {"abstain": "no displaced matches"}

    # Dominant offset cluster: the clone's source→dest translation is consistent.
    uniq, counts = np.unique(np.array(offsets), axis=0, return_counts=True)
    best = int(np.argmax(counts))
    support = int(counts[best])
    # Document suppression: a true clone yields strong support at ONE offset; a
    # repeated-glyph field smears weak support across many offsets.
    if support < 8 or support < 0.25 * len(offsets):
        return 0.0, None, 0.4, {"abstain": "no dominant clone offset"}

    bx, by = uniq[best]
    mask = np.zeros((h, w), dtype=np.float32)
    for p1, p2 in pts:
        if round((p2[0] - p1[0]) / 8) * 8 == bx and round((p2[1] - p1[1]) / 8) * 8 == by:
            for (px, py) in (p1, p2):
                x, y = int(px), int(py)
                cv2.circle(mask, (x, y), 12, 1.0, -1)
    area_frac = float((mask > 0).mean())
    if area_frac < 0.002:
        return 0.0, None, 0.4, {"abstain": "clone area below floor"}
    sub_score = float(np.clip(0.4 + support / 40.0, 0.0, 0.9))
    confidence = 0.55
    return sub_score, mask, confidence, {"offset": [int(bx), int(by)], "support": support}


# --------------------------------------------------------------------------- #
# Inpainting / erasure
# --------------------------------------------------------------------------- #
def inpainting_map(data: bytes) -> tuple[float, np.ndarray | None, float, dict]:
    """Localize INTERIOR regions abnormally smoother than their surroundings.

    Erasing content and filling with cloned/synthesized background leaves a
    patch whose noise floor is well below the local norm. The hard part on
    documents is that legitimate whitespace is also smooth — so we require the
    smooth patch to be SURROUNDED by content (an interior hole), not connected to
    the page margin, and contiguous. Abstains on near-uniform pages.
    """
    gray = _decoded_gray(data)
    h, w = gray.shape
    bh, bw = _block_grid(h, w)
    if bh < 5 or bw < 5:
        return 0.0, None, 0.3, {"abstain": "image too small for erasure analysis"}
    res = _residual(gray)
    trimmed = res[: bh * _BLOCK, : bw * _BLOCK].reshape(bh, _BLOCK, bw, _BLOCK)
    local_std = trimmed.std(axis=(1, 3))
    median = float(np.median(local_std))
    if median < 0.3:
        return 0.0, None, 0.25, {"abstain": "page essentially noiseless"}

    # "Smooth" blocks: noise well below the page norm.
    smooth = (local_std < 0.4 * median).astype(np.uint8)
    if not smooth.any():
        return 0.0, None, 0.4, {"abstain": "no abnormally smooth region"}

    import cv2

    # Drop smooth components that touch the border (margins / background), keeping
    # only INTERIOR holes — the erasure signature.
    n_labels, labels = cv2.connectedComponents(smooth, connectivity=8)
    anom = np.zeros((bh, bw), dtype=np.float32)
    interior_area = 0
    for label in range(1, n_labels):
        sel = labels == label
        ys, xs = np.where(sel)
        if ys.min() == 0 or xs.min() == 0 or ys.max() == bh - 1 or xs.max() == bw - 1:
            continue  # touches the page edge → background, not an erasure
        if sel.sum() < 2:
            continue
        anom[sel] = 1.0 - (local_std[sel] / max(median, 1e-6))
        interior_area += int(sel.sum())
    if interior_area == 0:
        return 0.0, None, 0.4, {"abstain": "smooth regions are all background"}

    sub_score = coherent_region_score(anom, thresh=0.5)
    mask = block_map_to_mask(anom, h, w)
    confidence = 0.45
    return sub_score, mask, confidence, {"interior_blocks": interior_area}


def build_result(module: str, method: str, name: str, ctx, result):
    """Turn a ``*_map`` output into a PIXEL_MASK ModuleResult (regions populated)."""
    from fdp.pipelines.common.context import regions_from_mask
    from fdp.schemas.results import Evidence, ModuleResult

    sub_score, mask, confidence, _meta = result
    mask_uri = ctx.save_mask(name, mask) if mask is not None else None
    regions = regions_from_mask(mask) if mask is not None else None
    return ModuleResult(
        module=module,
        forgery_method=method,
        pipeline="png",
        page_index=ctx.page_index,
        sub_score=float(sub_score),
        confidence=float(confidence),
        deterministic=True,
        evidence=Evidence(tag="PIXEL_MASK", pixel_mask_uri=mask_uri, regions=regions),
    )
