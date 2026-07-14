"""
Pixel-mask evaluation (ROADMAP training-plan §3.3 "Pixel-F1").

Pure, dependency-light IoU/F1 math over binary masks, plus the loading glue
`scripts/run_benchmark.py` uses to compare a document's UNION of predicted
PIXEL_MASK evidence against B2's genuine pixel-accurate ground truth.

Deliberately real-backend-only: under FDP_MODEL_BACKEND=stub, masks are
content-hash-seeded synthetic boxes with no relationship to the actual
tampered region, so mask-level F1 would just be noise dressed up as a
number. Callers must gate on backend != "stub" themselves — this module has
no opinion on backend, it only scores whatever arrays it's given.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image


def mask_iou_f1(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """IoU and F1 between two same-shape boolean (or 0/1) arrays.

    Convention, matching set-based IoU/F1: an all-empty prediction against an
    all-empty ground truth is a perfect match (1.0/1.0) -- there was nothing
    to find and nothing was claimed. Any other empty/non-empty mismatch is a
    total miss (0.0/0.0), since intersection is necessarily 0 there.
    """
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch: pred={pred.shape} gt={gt.shape}")
    p = pred.astype(bool)
    g = gt.astype(bool)
    intersection = int(np.logical_and(p, g).sum())
    union = int(np.logical_or(p, g).sum())
    if union == 0:
        return 1.0, 1.0  # both empty
    iou = intersection / union
    denom = int(p.sum()) + int(g.sum())
    f1 = (2 * intersection / denom) if denom > 0 else 1.0
    return iou, f1


def load_binary_mask(data: bytes, threshold: int = 127) -> np.ndarray:
    """Decode a grayscale PNG's bytes into a boolean HxW array (value > threshold)."""
    with Image.open(io.BytesIO(data)) as im:
        arr = np.array(im.convert("L"))
    return arr > threshold


def resize_mask_to(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Resize a boolean/uint8 HxW array to `shape` (H, W) via nearest-neighbor
    (masks are region indicators, not continuous imagery -- nearest avoids
    inventing soft edge values a real detector never produced)."""
    if arr.shape == shape:
        return arr
    h, w = shape
    img = Image.fromarray((arr.astype(np.uint8) * 255))
    resized = img.resize((w, h), Image.NEAREST)
    return np.array(resized) > 127


def union_predicted_masks(mask_bytes_list: list[bytes], shape: tuple[int, int],
                           threshold: int = 127) -> np.ndarray:
    """Combine every PIXEL_MASK evidence blob for a document into one boolean
    HxW prediction (logical OR across modules/pages) -- the same "any detector
    flagged this pixel" view an investigator sees via evidence_index."""
    combined = np.zeros(shape, dtype=bool)
    for data in mask_bytes_list:
        try:
            mask = load_binary_mask(data, threshold=threshold)
        except Exception:
            continue
        mask = resize_mask_to(mask, shape)
        combined |= mask
    return combined
