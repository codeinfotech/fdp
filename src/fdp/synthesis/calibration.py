"""
Conservative monotone calibration (§10.4.3, §10.5).

WHY THIS EXISTS — the DocForge-Bench calibration gap: detectors that score
AUC > 0.90 on benchmarks drop to Pixel-F1 < 0.05 on real out-of-distribution
documents (arXiv:2603.01433). A model's "0.9" therefore says "ranks above most
other inputs", NOT "90% probability of forgery" — raw scores are treated as
RANKING SIGNALS, never probabilities. This layer maps the raw aggregate through
a conservative monotone curve whose control points are meant to be fit on
held-out REAL documents (not benchmark data); the shipped curve compresses the
mid-range and never reaches 1.0, so no point estimate can present itself as
certainty. The deliberately wide `review` band and the §10.5 forced-review
routing absorb the residual miscalibration.
"""

from __future__ import annotations


def calibrate(raw: float, curve: list[list[float]]) -> float:
    """Piecewise-linear interpolation through monotone [raw, calibrated] points.

    The curve must be sorted by raw value and monotone non-decreasing in both
    coordinates — monotonicity preserves the ranking the raw scores encode,
    which is the only thing we trust them for.
    """
    if not curve:
        return max(0.0, min(1.0, raw))
    points = sorted((float(x), float(y)) for x, y in curve)
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if y1 < y0:
            raise ValueError(f"calibration curve not monotone at raw={x1}")

    if raw <= points[0][0]:
        return points[0][1]
    if raw >= points[-1][0]:
        return points[-1][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= raw <= x1:
            if x1 == x0:
                return y1
            t = (raw - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return points[-1][1]  # unreachable; keeps type checkers satisfied


def band_for(risk: float, tau_low: float, tau_high: float) -> str:
    """Decision bands (§10.4.4): clear / review / likely_forged."""
    if risk < tau_low:
        return "clear"
    if risk <= tau_high:
        return "review"
    return "likely_forged"
