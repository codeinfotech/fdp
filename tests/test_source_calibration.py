"""
ROADMAP B3 — source-conditioned module calibration ({module × source_class}).

A detector's raw→P(forged) relationship is source-dependent; B3 lets a module be
calibrated differently per runtime source_class. These pins guard the two load-
bearing properties:

  1. ADDITIVITY. With no source_curves defined, apply_module_calibration is
     byte-identical to the pre-B3 global-only path — the whole point of the
     "build the plumbing first, prove it changed nothing, then add curves"
     sequencing. If this breaks, the additivity fingerprint proof is invalid.

  2. PRECEDENCE. When a source curve exists for (source_class, module) it wins
     over the global curve; when it does not, the module falls back to the global
     curve; a module whose page has no source_class always uses the global curve.
"""

from __future__ import annotations

from fdp.synthesis.module_calibration import apply_module_calibration


def _mods():
    return [
        {"module": "png.chunk_metadata", "sub_score": 0.6, "page_index": 0},
        {"module": "png.noise_residual", "sub_score": 0.5, "page_index": 0},
        {"module": "pdf.object_tree", "sub_score": 0.8, "page_index": 1},  # no source
    ]


GLOBAL = {
    "png.chunk_metadata": [[0.0, 0.0], [1.0, 0.9]],
    "png.noise_residual": [[0.0, 0.0], [1.0, 0.2]],
}


def test_no_source_curves_is_byte_identical_to_global_only():
    """Additivity: source_curves empty/None ⇒ same output as the global-only call."""
    mods = _mods()
    global_only = apply_module_calibration(mods, GLOBAL)
    additive = apply_module_calibration(
        mods, GLOBAL, source_curves={}, page_source_class={0: "png_sensor"}
    )
    assert additive == global_only
    additive_none = apply_module_calibration(
        mods, GLOBAL, source_curves=None, page_source_class=None
    )
    assert additive_none == global_only


def test_empty_calibration_and_curves_is_pure_identity():
    mods = _mods()
    assert apply_module_calibration(mods, None) is mods
    assert apply_module_calibration(mods, {}, source_curves={}) is mods


def test_source_curve_overrides_global_when_present():
    source_curves = {
        # On no_sensor pages, chunk_metadata is neutralized toward base rate.
        "png_no_sensor": {"png.chunk_metadata": [[0.0, 0.15], [1.0, 0.15]]},
    }
    out = apply_module_calibration(
        _mods(), GLOBAL, source_curves=source_curves,
        page_source_class={0: "png_no_sensor"},
    )
    by = {m["module"]: m["sub_score"] for m in out}
    # chunk_metadata used the SOURCE curve (flat 0.15), not the global (→0.54).
    assert by["png.chunk_metadata"] == 0.15
    # noise_residual had no source curve for no_sensor → global curve (0.5→0.1).
    assert abs(by["png.noise_residual"] - 0.1) < 1e-9


def test_falls_back_to_global_when_source_class_absent_or_unmatched():
    source_curves = {"png_no_sensor": {"png.chunk_metadata": [[0.0, 0.15], [1.0, 0.15]]}}
    # page 0 is png_sensor: no source curve for that class → global curve applies.
    out = apply_module_calibration(
        _mods(), GLOBAL, source_curves=source_curves,
        page_source_class={0: "png_sensor"},
    )
    by = {m["module"]: m["sub_score"] for m in out}
    assert abs(by["png.chunk_metadata"] - 0.54) < 1e-9  # global 0.6→0.54, not 0.15
    # A module whose page has no source_class always uses the global path.
    out2 = apply_module_calibration(
        _mods(), GLOBAL, source_curves=source_curves, page_source_class={}
    )
    by2 = {m["module"]: m["sub_score"] for m in out2}
    assert abs(by2["png.chunk_metadata"] - 0.54) < 1e-9
