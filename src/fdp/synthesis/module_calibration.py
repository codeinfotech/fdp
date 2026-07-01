"""
Per-module isotonic calibration (Phase B accuracy improvement).

Maps each module's raw sub_score → P(forged | sub_score) using piecewise-linear
interpolation through control points fitted by scripts/fit_module_calibration.py.

A module that fires 0.90 on both forged and authentic docs (DocForge-Bench
calibration gap) maps to the base rate (~0.5 for balanced sets) instead of
poisoning the confidence-weighted aggregate with a spuriously high score.
A module that genuinely discriminates sharpens into a proper probability.

The calibration is APPLIED BEFORE soft_aggregate() — each module's sub_score is
replaced by its calibrated value before the confidence-weighted mean is computed.
Confidence values are not touched (they encode data quality, not scale).

Integration:
    from fdp.synthesis.module_calibration import apply_module_calibration
    calibrated_modules = apply_module_calibration(modules, cfg.module_calibration)

Where `cfg.module_calibration` is a dict[str, list[list[float]]] loaded from
synthesis/module_calibration.yaml (None = identity / no calibration applied).
"""

from __future__ import annotations


def _interp(x: float, points: list[list[float]]) -> float:
    """Piecewise-linear interpolation through sorted [raw, calibrated] control points."""
    if not points:
        return x
    pts = sorted((float(p[0]), float(p[1])) for p in points)
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            if x1 == x0:
                return y1
            t = (x - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return pts[-1][1]


def apply_module_calibration(
    modules: list[dict],
    calibration: dict[str, list[list[float]]] | None,
) -> list[dict]:
    """Return a copy of modules with sub_scores remapped through per-module curves.

    If calibration is None or a module has no curve, its sub_score passes through
    unchanged — this is the identity / no-op behaviour that keeps existing tests
    green and is the default when no module_calibration.yaml is configured.
    """
    if not calibration:
        return modules

    out: list[dict] = []
    for m in modules:
        name = m.get("module", "")
        curve = calibration.get(name)
        if curve is None:
            out.append(m)
        else:
            raw = float(m.get("sub_score") or 0.0)
            calibrated = _interp(raw, curve)
            out.append({**m, "sub_score": calibrated})
    return out
