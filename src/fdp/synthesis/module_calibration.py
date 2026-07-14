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
    source_curves: dict[str, dict[str, list[list[float]]]] | None = None,
    page_source_class: dict[int | None, str | None] | None = None,
) -> list[dict]:
    """Return a copy of modules with sub_scores remapped through per-module curves.

    Curve selection per module, most-specific first (ROADMAP B3):
      1. `source_curves[source_class][module]` — the source-conditioned curve,
         when the module's page has a runtime source_class and one is fitted for
         that (source_class, module) pair.
      2. `calibration[module]` — the global per-module curve (pre-B3 behaviour).
      3. identity — sub_score passes through unchanged.

    `page_source_class` maps a module's `page_index` to the runtime source class
    (see pipelines/common/source_class.py). A module whose page has no source
    class (PDF-structural pages, triage flags, unknown formats) falls straight
    through to the global curve, so this is ADDITIVE: with `source_curves` empty
    or absent, output is byte-identical to the pre-B3 global-only path.
    """
    if not calibration and not source_curves:
        return modules

    calibration = calibration or {}
    source_curves = source_curves or {}
    page_source_class = page_source_class or {}

    out: list[dict] = []
    for m in modules:
        name = m.get("module", "")
        curve = None
        if source_curves:
            src = page_source_class.get(m.get("page_index"))
            if src is not None:
                curve = source_curves.get(src, {}).get(name)
        if curve is None:
            curve = calibration.get(name)
        if curve is None:
            out.append(m)
        else:
            raw = float(m.get("sub_score") or 0.0)
            calibrated = _interp(raw, curve)
            out.append({**m, "sub_score": calibrated})
    return out
