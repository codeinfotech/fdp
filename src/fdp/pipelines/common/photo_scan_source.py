"""
Photo-vs-scan runtime classifier for JPEG source-aware calibration.

Unblocks ROADMAP B3's Case-1 finding / the C-tier item gated behind explicit
user approval (2026-07-14): B7's corrected `jpeg_ghost`/`jpeg.bag` curves are
genuinely correct but were parked because no RUNTIME signal reproduced the
photo/scan split their fix needs — the old qtable-based `jpeg_editor`/
`jpeg_camera` axis (`compression_context.classify_source`) has ZERO variance on
this corpus (677/677 fit-pool JPEGs are `standard_ijg`; confirmed independently
twice, see `docs/audit/B3_SOURCE_AWARE_CALIBRATION.md` and
`docs/audit/ELA_HAIRTRIGGER_SOURCE_DIAGNOSTIC.md`).

**The signal: radial vignetting.** A camera photo has real lens vignetting
(corners measurably darker than center); a flatbed-scanned or born-digital-
rendered page has uniform illumination (no vignetting). This is physically
real, not a corpus-fingerprint proxy — measured directly on the two fully
independent, non-synthetic fit-pool origins (mean corner/center luma ratio):

    cord_images   (real camera photos): 0.640
    doctamper_fcd (real scanned docs):  1.065

and confirmed on every origin in the fit pool (`photo` means 0.640-0.723,
`scan` means 0.974-1.065, no overlap in the group means). A single threshold
swept over the full fit pool (630 JPEGs, all origins) achieves 96.98% accuracy
(photo 94.2%, scan 99.4%), with misclassifications spread across every origin
rather than concentrated on one dataset — i.e. this is not the same trap as
using image resolution (DocTamper FCD's fixed 512x512 export would give ~90%
"accuracy" on this corpus alone while being completely uninformative on real
submitted documents; explicitly rejected during scoping for that reason).

Deliberately NOT a trained model: a single interpretable classical feature,
same style as the existing ADQ/NADQ/BAG/jpeg_ghost detectors, no new weights.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

# Swept on the full fit-pool JPEG population (630 docs, all origins) —
# accuracy-maximizing threshold; see module docstring and
# docs/audit/PHOTO_SCAN_CLASSIFIER_FINDINGS.md for the sweep table.
VIGNETTE_THRESHOLD = 0.88

# Below this edge length the corner/center windows are too small to be a
# meaningful vignetting estimate (degenerate on tiny masks/crops).
_MIN_EDGE = 64


def vignette_ratio(data: bytes) -> float | None:
    """Mean corner-luma / mean-center-luma for a JPEG's decoded grayscale image.

    < 1.0 means the corners are darker than the center (vignetting present,
    typical of a camera photo); ~1.0 means uniform illumination (typical of a
    scan or a born-digital render). Returns None if the image can't be decoded
    or is too small for a meaningful estimate.
    """
    try:
        im = Image.open(io.BytesIO(data)).convert("L")
        if im.width < _MIN_EDGE or im.height < _MIN_EDGE:
            return None
        arr = np.asarray(im).astype(np.float32)
        h, w = arr.shape
        cy0, cy1 = int(h * 0.4), int(h * 0.6)
        cx0, cx1 = int(w * 0.4), int(w * 0.6)
        center = arr[cy0:cy1, cx0:cx1].mean()
        ch, cw = int(h * 0.15), int(w * 0.15)
        corners = np.concatenate([
            arr[:ch, :cw].ravel(),
            arr[:ch, -cw:].ravel() if cw else arr[:ch, :0].ravel(),
            arr[-ch:, :cw].ravel() if ch else arr[:0, :cw].ravel(),
            arr[-ch:, -cw:].ravel() if (ch and cw) else np.array([], dtype=np.float32),
        ])
        if corners.size == 0:
            return None
        return float(corners.mean() / (center + 1e-6))
    except Exception:
        return None


def classify_photo_or_scan(data: bytes) -> str | None:
    """Return "photo", "scan", or None (indeterminate -> global-curve fallback).

    Never raises (invariant #7) — any decode/measurement failure returns None,
    which callers treat as "no source class available."
    """
    ratio = vignette_ratio(data)
    if ratio is None:
        return None
    return "photo" if ratio < VIGNETTE_THRESHOLD else "scan"
