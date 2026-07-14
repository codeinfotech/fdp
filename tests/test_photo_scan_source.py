"""
Photo-vs-scan runtime classifier (pipelines.common.photo_scan_source).

Unblocks ROADMAP B3 Case-1 / the C-tier item gated behind explicit user
approval (2026-07-14). See the module docstring and
docs/audit/PHOTO_SCAN_CLASSIFIER_FINDINGS.md for the fit-pool evidence
(96.98% accuracy, 630 JPEGs, all origins) behind the vignetting signal and
threshold.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from fdp.pipelines.common.photo_scan_source import (
    VIGNETTE_THRESHOLD,
    classify_photo_or_scan,
    vignette_ratio,
)


def _textured_jpeg(vignette: bool, size: int = 300, seed: int = 0, quality: int = 85) -> bytes:
    """A textured synthetic page, optionally with radial vignetting applied
    (mirrors scripts/generate_b2_corpus.py's photo-variant vignetting model)."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(120, 220, (size, size, 3), dtype=np.uint8).astype(np.float32)
    if vignette:
        yy, xx = np.mgrid[0:size, 0:size]
        vign = 1 - 0.35 * (((yy - size / 2) / (size / 2)) ** 2 + ((xx - size / 2) / (size / 2)) ** 2)
        arr *= vign[..., None]
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def test_vignetted_image_classifies_as_photo():
    data = _textured_jpeg(vignette=True)
    ratio = vignette_ratio(data)
    assert ratio is not None
    assert ratio < VIGNETTE_THRESHOLD
    assert classify_photo_or_scan(data) == "photo"


def test_uniform_image_classifies_as_scan():
    data = _textured_jpeg(vignette=False)
    ratio = vignette_ratio(data)
    assert ratio is not None
    assert ratio >= VIGNETTE_THRESHOLD * 0.97  # allow encode-noise slack, still ~1.0
    assert classify_photo_or_scan(data) == "scan"


def test_too_small_image_is_indeterminate():
    data = _textured_jpeg(vignette=True, size=32)
    assert vignette_ratio(data) is None
    assert classify_photo_or_scan(data) is None


def test_corrupt_data_is_indeterminate_never_raises():
    assert vignette_ratio(b"not a jpeg") is None
    assert classify_photo_or_scan(b"not a jpeg") is None
    assert classify_photo_or_scan(b"") is None


def test_monotonic_with_vignette_strength():
    """A stronger vignette should never produce a HIGHER (less-photo-like) ratio
    than a weaker one on the same base content."""
    rng_seed = 7
    weak = _textured_jpeg(vignette=False, seed=rng_seed)
    strong = _textured_jpeg(vignette=True, seed=rng_seed)
    r_weak = vignette_ratio(weak)
    r_strong = vignette_ratio(strong)
    assert r_weak is not None and r_strong is not None
    assert r_strong < r_weak
