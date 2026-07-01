"""
JPEG quantization-table fingerprinting — source-encoder classification.

The cheap, high-precision provenance signal the design calls for: a JPEG's
luminance quantization table betrays the encoder that wrote it. Standard
camera/scanner pipelines and libjpeg-class encoders use the IJG tables (derived
from the ITU-T T.81 Annex K Q50 baseline by the libjpeg scaling law); image
EDITORS (Photoshop "Save for Web", GIMP, etc.) write *non-standard* custom
tables. So a document that claims to be a camera photo or a flatbed scan but
carries a non-standard editor table is a flag — without needing pixels.

We do NOT ship a large hand-curated fingerprint database (which would rot);
instead we COMPUTE the standard IJG table for every quality and measure how far
the observed table sits from the nearest standard one. "Far from any standard
table" = editor/non-standard class. A small NAMED-signature dict adds specific
attribution where a table is a well-known constant; expand it over time
(starter set + TODO, like pdf_structural/coding_style_rules.py).
"""

from __future__ import annotations

import numpy as np

# ITU-T T.81 Annex K luminance quantization table at quality 50 — the baseline
# the libjpeg/IJG scaling law derives every other quality from.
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

# Distance (mean abs per-entry difference) under which an observed table is
# considered a match for the standard IJG table at some quality.
_STD_MATCH_TOL = 1.5


def _ijg_table_for_quality(quality: int) -> np.ndarray:
    """Standard IJG luma quantization table for a given quality (1..100)."""
    quality = int(np.clip(quality, 1, 100))
    scale = 5000.0 / quality if quality < 50 else 200.0 - 2.0 * quality
    table = np.floor((_STD_LUMA_Q50 * scale + 50.0) / 100.0)
    return np.clip(table, 1, 255)


def nearest_standard(qtable: np.ndarray) -> tuple[int, float]:
    """Return (best_quality, mean_abs_distance) to the nearest standard IJG table."""
    obs = np.asarray(qtable, dtype=np.float64).reshape(-1)[:64]
    best_q, best_d = 50, float("inf")
    for q in range(1, 101):
        d = float(np.mean(np.abs(obs - _ijg_table_for_quality(q))))
        if d < best_d:
            best_q, best_d = q, d
    return best_q, best_d


def classify_source(qtable: np.ndarray) -> dict:
    """Classify the encoder class of a luma quantization table.

    Returns {source_class, nearest_quality, distance, note}:
      - "standard_ijg"  : matches a libjpeg/IJG table (cameras, scanners, most
                          standard encoders) — unremarkable.
      - "non_standard"  : a custom table — image-editor class (Photoshop/GIMP/…).
                          On a doc that claims to be a scan/photo this is a flag.
    """
    best_q, dist = nearest_standard(qtable)
    if dist <= _STD_MATCH_TOL:
        return {
            "source_class": "standard_ijg",
            "nearest_quality": best_q,
            "distance": round(dist, 3),
            "note": "standard libjpeg/IJG quantization table",
        }
    return {
        "source_class": "non_standard",
        "nearest_quality": best_q,
        "distance": round(dist, 3),
        "note": "non-standard (image-editor class) quantization table",
    }
