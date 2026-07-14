"""
Generic localization-map scoring shared by the classical detectors (JPEG
coefficient/pixel and PNG pixel domains).

The dependability idea, used everywhere: a genuine local tamper lights up a
CONTIGUOUS cluster of blocks; clean-image content noise lights up isolated
blocks scattered across the image. Scoring by the largest connected component —
not by raw peak or mean — is what separates the two and keeps false-positives
low on benign documents.
"""

from __future__ import annotations

import numpy as np


def block_map_to_mask(block_map: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Upsample a per-block (nbh, nbw) score map to an HxW [0,1] pixel mask."""
    import cv2

    bm = np.asarray(block_map, dtype=np.float32)
    peak = float(bm.max())
    if peak > 0:
        bm = bm / peak
    return cv2.resize(bm, (out_w, out_h), interpolation=cv2.INTER_NEAREST)


def coherent_region_score(
    block_map: np.ndarray, thresh: float = 0.5, area_norm: float = 0.15
) -> float:
    """Score by the largest contiguous anomalous region (0..1).

    ``thresh`` is the fraction of the map's own peak that counts as hot;
    ``area_norm`` is the region-area fraction that saturates the score. Returns 0
    when the only hot pixels are isolated specks (< 2 connected blocks).
    """
    import cv2

    bm = np.asarray(block_map, dtype=np.float32)
    peak = float(bm.max())
    if peak <= 0 or bm.size < 4:
        return 0.0
    hot = (bm >= thresh * peak).astype(np.uint8)
    if not hot.any():
        return 0.0
    n_labels, labels = cv2.connectedComponents(hot, connectivity=8)
    best = 0.0
    total = bm.size
    for label in range(1, n_labels):
        sel = labels == label
        if sel.sum() < 2:
            continue
        area_frac = float(sel.sum()) / total
        strength = float(bm[sel].mean())
        best = max(best, strength * float(np.clip(area_frac / area_norm, 0.0, 1.0)))
    return float(np.clip(best, 0.0, 0.95))
