"""
Runtime source-provenance class for source-aware module calibration (ROADMAP B3).

A detector's raw→P(forged) relationship is source-dependent: a signal that is
evidence of forgery on editor-touched photos can be near-inert (or an
authenticity tell) on benign camera/scan re-saves. A single global per-module
calibration curve cannot represent that; B3 keys calibration on
`{module × source_class}` so a detector can be calibrated differently per source.

The scan/photo/born_digital/screenshot taxonomy the locked benchmark uses is a
GROUND-TRUTH manifest label — it is NOT computed at runtime and is NOT available
where synthesis looks up a calibration curve. So B3 keys on a class we CAN derive
from the bytes at pipeline time (the user-authorized "proxy on existing runtime
signals" decision, 2026-07-07), computed by exactly the same function at fit time
(the fit-pool collectors) and at inference (worker/tasks._run_image_page persists
it into aigc_signals) so there is no train/serve skew:

  * PNG  → "png_no_sensor" | "png_sensor"
      is_no_sensor_class (png/sensor_guard.py): a flat-noise heuristic that
      separates born-digital/screenshot (no camera sensor) from scan/photo.
      This is the axis the PNG below-chance Simpson's paradox turns on — the
      forged pool is born-digital-heavy (→ no_sensor) and the authentic pool is
      scan-heavy (→ sensor), so pooling one curve across both inverts the AUC
      (docs/audit/PNG_BELOW_CHANCE_DIAGNOSIS.md).

  * JPEG → "jpeg_editor" | "jpeg_camera"
      the luma quantization-table encoder class (qtable_fingerprints.classify_source
      via build_compression_context): non-standard (image-editor) tables vs
      standard libjpeg/IJG (camera/scanner/standard encoder). This is the axis
      the jpeg_ghost case turns on — ghost fires on benign standard-encoder
      re-saves (more common among the camera-class authentics than the
      forgeries), so "ghost fires → authentic" is a per-source relationship a
      global non-negative head cannot express (docs/audit/ROADMAP.md B3/B7).

  * anything else / undecodable → None → the lookup falls back to the global
    per-module curve (byte-identical to pre-B3 behaviour).

Never raises: any failure returns None (→ global-curve fallback), invariant #7.
"""

from __future__ import annotations


def source_class_for(data: bytes, pipeline_or_format: str | None) -> str | None:
    """Runtime source-provenance class for source-aware calibration, or None.

    `pipeline_or_format` is the image pipeline name ("jpeg"/"png") or an
    equivalent format token; anything else returns None (global-curve fallback).
    """
    fmt = (pipeline_or_format or "").lower()
    if "png" in fmt:
        try:
            from fdp.pipelines.png.sensor_guard import is_no_sensor_class
            return "png_no_sensor" if is_no_sensor_class(data) else "png_sensor"
        except Exception:
            return None
    if "jpeg" in fmt or "jpg" in fmt:
        try:
            from fdp.pipelines.common.compression_context import (
                build_compression_context,
            )
            ctx = build_compression_context(data, "jpeg")
            if ctx.source_class == "non_standard":
                return "jpeg_editor"
            if ctx.source_class == "standard_ijg":
                return "jpeg_camera"
            return None  # qtable unreadable → global-curve fallback
        except Exception:
            return None
    return None
