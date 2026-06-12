"""
Screenshot / born-digital PNG guard (§9.3).

A screenshot or born-digital PNG has NO sensor: no PRNU fingerprint and no
Bayer demosaicing pattern. Running PRNU/CFA detectors on it produces
meaningless output that can false-positive — punishing legitimate screenshots.
Detection heuristic: born-digital images have large perfectly-flat regions
(zero local noise variance) that a sensor never produces. When the flat
fraction crosses the threshold the input is classed "no-sensor" and the
PRNU/CFA modules run with confidence ≈ 0 (N/A) instead of emitting a spurious
high sub_score.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

# Fraction of 4x4 blocks with (near-)zero variance above which the image is
# treated as born-digital. Real sensor output has noise in essentially every
# block; screenshots/renders are majority-flat.
_FLAT_FRACTION_THRESHOLD = 0.35
_BLOCK = 4
_VAR_EPSILON = 0.5  # 8-bit DN² — below this a block counts as perfectly flat

NO_SENSOR_CONFIDENCE_SCALE = 0.02  # confidence ≈ 0 → N/A, self-removes in fusion


def is_no_sensor_class(data: bytes) -> bool:
    try:
        with Image.open(io.BytesIO(data)) as img:
            gray = np.asarray(img.convert("L"), dtype=np.float32)
    except Exception:
        return False  # undecodable here — let the module's own guard handle it

    h, w = gray.shape
    bh, bw = h // _BLOCK, w // _BLOCK
    if bh == 0 or bw == 0:
        return True  # tiny image — no meaningful noise statistics either way
    blocks = gray[: bh * _BLOCK, : bw * _BLOCK].reshape(bh, _BLOCK, bw, _BLOCK)
    variances = blocks.var(axis=(1, 3))
    flat_fraction = float((variances < _VAR_EPSILON).mean())
    return flat_fraction >= _FLAT_FRACTION_THRESHOLD
