"""
Recapture / screen-photo detection (deterministic, CPU, format-agnostic).

A photo of a screen showing a doctored document launders the pixel- and
coefficient-domain artifacts the other detectors rely on — a named blind spot.
But screen recapture leaves its OWN signature: the display's regular pixel grid
(and the beat against the camera sensor grid) imprints sharp PERIODIC peaks in
the Fourier spectrum — moiré / screen-door. A genuine scan or single capture has
a smooth, peak-free spectrum.

So this serves two roles:
  1. A weak forgery flag (recapture is an evasion technique) — emitted as a
     ModuleResult under the frozen `Print-and-rescan laundering` method (screen
     recapture is the same laundering class as print-and-rescan).
  2. A CONFIDENCE context: when recapture is likely, the pixel/coefficient
     detectors are reading laundered data, so their confidence is downweighted
     (mirrors the §9.2 recompression behaviour). The likelihood is stored on the
     PipelineContext for the neural runners to read.

Detection is FFT periodic-peak prominence in a mid-frequency annulus; abstains
(likelihood 0) on images too small for a meaningful spectrum.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

# Peak-prominence (robust z-score of the strongest annulus peak) above which we
# call it recapture; tuned so clean scans/photos sit well below.
_PEAK_Z = 8.0
_MIN_DIM = 128


def detect_recapture(data: bytes) -> tuple[float, dict]:
    """Return (likelihood 0..1, meta) for screen-recapture / moiré."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            gray = np.asarray(im.convert("L"), dtype=np.float32)
    except Exception:
        return 0.0, {"abstain": "undecodable"}
    h, w = gray.shape
    if min(h, w) < _MIN_DIM:
        return 0.0, {"abstain": "image too small for spectral analysis"}

    # Hann window kills edge-leakage spectral cross (which would mimic a grid).
    wy = np.hanning(h)[:, None]
    wx = np.hanning(w)[None, :]
    windowed = (gray - gray.mean()) * (wy * wx)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(windowed)))
    mag = np.log1p(mag)

    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rmax = min(cy, cx)
    # Mid-frequency annulus: skip the DC/low-freq bulk and the noisy extreme high.
    annulus = (r >= 0.15 * rmax) & (r <= 0.45 * rmax)
    vals = mag[annulus]
    if vals.size < 64:
        return 0.0, {"abstain": "annulus too small"}

    median = float(np.median(vals))
    mad = float(np.median(np.abs(vals - median))) + 1e-6
    peak = float(vals.max())
    z = (peak - median) / (1.4826 * mad)  # robust z-score of the strongest peak
    likelihood = float(np.clip((z - _PEAK_Z) / 8.0, 0.0, 0.9))
    return likelihood, {"peak_z": round(z, 2), "threshold_z": _PEAK_Z}


MODULE = "common.recapture"


def confidence_scale(data: bytes) -> float:
    """Multiplier (≤1.0) for pixel/coefficient detector confidence under recapture.

    Recapture launders the artifacts those detectors read, so the more likely a
    screen recapture, the less we trust them — down to 0.5 at full likelihood."""
    likelihood, _ = detect_recapture(data)
    return float(1.0 - 0.5 * likelihood)


def run(data: bytes, ctx, pipeline: str):
    """Emit the recapture ModuleResult and record the likelihood on the context.

    Mapped to the frozen `Print-and-rescan laundering` method — screen recapture
    is the same laundering class. METADATA_FLAG (a global property, no localization).
    """
    from fdp.schemas.methods import ForgeryMethod
    from fdp.schemas.results import Evidence, ModuleResult

    likelihood, meta = detect_recapture(data)
    try:
        ctx.recapture_likelihood = likelihood
    except Exception:
        pass
    return ModuleResult(
        module=MODULE,
        forgery_method=ForgeryMethod.PRINT_AND_RESCAN_LAUNDERING,
        pipeline=pipeline,  # type: ignore[arg-type]
        page_index=ctx.page_index,
        sub_score=likelihood,
        confidence=0.5 if "abstain" not in meta else 0.2,
        deterministic=True,
        evidence=Evidence(tag="METADATA_FLAG", metadata_flag={
            "field": "capture_path",
            "observed": "screen recapture / moiré" if likelihood >= 0.1 else "no recapture signature",
            "coherent": likelihood < 0.1,
            **meta,
        }),
    )
