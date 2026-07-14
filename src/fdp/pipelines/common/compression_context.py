"""
Compression-context triage (the dependability hinge, Bhavya Layer 1).

Cheap, runs first, sets the per-image context that calibrates every downstream
threshold instead of fixing constants globally. Built ONCE per image at pipeline
entry from the ORIGINAL bytes (invariant #2: decode-only, never re-encoded) and
attached to the PipelineContext so every detector can read it.

It answers three questions:
  1. What was the original save quality?  (ela.estimate_jpeg_quality)
  2. Single- or double-compressed?        (global DCT-histogram comb strength)
  3. What encoder wrote it?               (qtable_fingerprints.classify_source)

The third is the new high-precision provenance signal: a doc that claims to be a
scan/photo but carries a non-standard (image-editor) quantization table is a flag
on its own — surfaced as a METADATA_FLAG by the pipeline (see context wiring).
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image

# Aggregate comb strength above which an image reads as doubly compressed.
_DOUBLE_JPEG_STRENGTH = 0.12


@dataclass
class CompressionContext:
    true_format: str                       # "jpeg" | "png" | other
    estimated_quality: int | None = None   # JPEG save quality, if estimable
    compression_class: str = "unknown"     # "single" | "double" | "unknown" | "n/a"
    double_jpeg_strength: float = 0.0       # 0..1 aggregate histogram-comb evidence
    source_class: str | None = None        # "standard_ijg" | "non_standard"
    source_note: str | None = None
    editor_table: bool = False             # non-standard (editor-class) quant table

    @property
    def benign_double_compression(self) -> bool:
        """Doubly compressed by a standard encoder — the normal mobile/email case.

        Detectors that key on double-quantization should read this as the prior
        (a global comb is expected here), so only LOCALIZED inconsistencies count.
        """
        return self.compression_class == "double" and not self.editor_table


def _global_double_jpeg_strength(blocks: np.ndarray) -> float:
    """Aggregate DCT-histogram comb strength over low AC frequencies (0..1).

    Reuses the same periodicity signal as jpeg/_classical.adq_map but at the
    whole-image level: a strong comb on several frequencies → doubly compressed.
    """
    # First low AC frequencies in zigzag (skip DC at (0,0)).
    freqs = [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (1, 2)]
    strengths: list[float] = []
    for fy, fx in freqs:
        vals = np.abs(blocks[:, :, fy, fx].ravel())
        vmax = int(vals.max()) if vals.size else 0
        if vmax < 3:
            continue
        hist = np.bincount(vals.astype(np.int64), minlength=vmax + 1).astype(np.float64)
        spec = np.abs(np.fft.rfft(hist - hist.mean()))
        if spec.size < 3:
            continue
        k = 1 + int(np.argmax(spec[1:]))
        period = len(hist) / k
        if 2.0 <= period <= vmax:
            strengths.append(float(spec[k] / (spec[1:].sum() + 1e-9)))
    return float(np.mean(strengths)) if strengths else 0.0


def build_compression_context(data: bytes, true_format: str) -> CompressionContext:
    """Build the per-image compression context. Never raises — best-effort, and
    an undetermined field is left at its safe default (invariant #7 friendly)."""
    ctx = CompressionContext(true_format=true_format)
    if true_format != "jpeg":
        ctx.compression_class = "n/a"
        return ctx

    # Estimated quality from the luma quantization table (decode-only).
    try:
        from fdp.pipelines.jpeg import ela
        with Image.open(io.BytesIO(data)) as img:
            ctx.estimated_quality = ela.estimate_jpeg_quality(img)
    except Exception:
        pass

    # DCT-domain: double-JPEG class + encoder fingerprint, from original bytes.
    try:
        from fdp.pipelines.common.qtable_fingerprints import classify_source
        from fdp.pipelines.jpeg._classical import luma_dct_blocks
        blocks, qtable = luma_dct_blocks(data)
        ctx.double_jpeg_strength = _global_double_jpeg_strength(blocks)
        ctx.compression_class = (
            "double" if ctx.double_jpeg_strength >= _DOUBLE_JPEG_STRENGTH else "single"
        )
        src = classify_source(qtable)
        ctx.source_class = src["source_class"]
        ctx.source_note = src["note"]
        ctx.editor_table = src["source_class"] == "non_standard"
    except Exception:
        pass

    return ctx
