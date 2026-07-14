"""
ROADMAP B6 — "JPEG-was-here" DCT-ghost provenance detector (png.jpeg_provenance).

Fixtures: a textured, moderately-compressed JPEG decoded and re-saved as
PNG (the format-shift-laundering case — carries a residual 8x8 blocking
comb) vs. a genuinely born-digital PNG rendered directly, never touched by
JPEG (no comb to find). Quality/texture were calibrated empirically before
writing these tests (see PR description) — flat, low-texture synthetic
content doesn't imprint a measurable comb even when JPEG-compressed, so the
fixtures use textured content and a moderate-to-heavy JPEG quality, both
realistic for a photographed/scanned receipt.

Ships INERT: forgery_method reuses the verbatim frozen
RECOMPRESSION_LAUNDERING string (no new literal); no weights.yaml entry, no
synthesis/co_location.py family entry (out of scope for this branch).
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.png import run_png_cpu
from fdp.pipelines.png.jpeg_provenance import run
from fdp.schemas.methods import ForgeryMethod
from fdp.store.blobs import LocalBlobStore


def _font(size: int = 22):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except Exception:
        return ImageFont.load_default()


def _textured_receipt(seed: int = 0) -> Image.Image:
    """A realistic, texture-rich synthetic receipt -- flat/noiseless content
    doesn't imprint a measurable blocking comb even under real JPEG
    compression, so a meaningful fixture needs real texture."""
    rng = np.random.default_rng(seed)
    base = rng.integers(200, 250, (300, 400, 3), dtype=np.uint8)
    img = Image.fromarray(base)
    draw = ImageDraw.Draw(img)
    font = _font()
    for i in range(6):
        draw.text((15, 15 + i * 30), f"Line item {i}: amount 12.{i}0", fill=(10, 10, 10), font=font)
    return img


def build_jpeg_was_here_png(quality: int = 40) -> bytes:
    """JPEG-compress a textured image, then decode and re-save as PNG --
    the blocking-grid comb survives the single lossless re-encode."""
    img = _textured_receipt(seed=1)
    jbuf = io.BytesIO()
    img.save(jbuf, format="JPEG", quality=quality)
    with Image.open(io.BytesIO(jbuf.getvalue())) as im:
        pbuf = io.BytesIO()
        im.convert("RGB").save(pbuf, format="PNG")
    return pbuf.getvalue()


def build_born_digital_png() -> bytes:
    """Same kind of textured content, but rendered directly to PNG --
    never touched JPEG, so no blocking comb should be present."""
    img = _textured_receipt(seed=1)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def ctx(tmp_path) -> PipelineContext:
    return PipelineContext(
        job_id="test", page_index=0, source_kind="native_image",
        blob_store=LocalBlobStore(tmp_path),
    )


class TestJpegProvenance:
    def test_jpeg_was_here_png_flags(self, ctx):
        """Acceptance: a JPEG-edited-then-saved-as-PNG image raises the flag."""
        result = run(build_jpeg_was_here_png(), ctx)
        assert result.module == "png.jpeg_provenance"
        assert result.forgery_method == ForgeryMethod.RECOMPRESSION_LAUNDERING
        assert result.evidence.tag == "METADATA_FLAG"
        flag = result.evidence.metadata_flag
        assert flag["coherent"] is False
        assert flag["grid_ratio"] >= 1.25
        assert result.sub_score > 0.0
        assert result.deterministic

    def test_born_digital_png_does_not_flag(self, ctx):
        """Acceptance: a benign born-digital PNG does not flag."""
        result = run(build_born_digital_png(), ctx)
        flag = result.evidence.metadata_flag
        assert flag["coherent"] is True
        assert result.sub_score == 0.0

    def test_higher_quality_jpeg_leaves_a_weaker_but_monotonic_signal(self, ctx):
        """Sanity check on the underlying physics: heavier JPEG quantization
        (lower quality) should leave a stronger residual comb than light
        quantization (higher quality) -- confirms the score isn't a coin
        flip but tracks the actual compression history."""
        strong = run(build_jpeg_was_here_png(quality=30), ctx)
        weak = run(build_jpeg_was_here_png(quality=85), ctx)
        assert strong.evidence.metadata_flag["grid_ratio"] >= weak.evidence.metadata_flag["grid_ratio"]

    def test_too_small_image_abstains(self, ctx):
        tiny = Image.new("RGB", (16, 16), (200, 200, 200))
        buf = io.BytesIO()
        tiny.save(buf, format="PNG")
        result = run(buf.getvalue(), ctx)
        flag = result.evidence.metadata_flag
        assert flag["coherent"] is None
        assert result.sub_score == 0.0

    def test_corrupt_data_errors_gracefully(self, ctx):
        """Invariant #7: a module failure is recorded, not raised."""
        result = run(b"not a png at all", ctx)
        assert result.error is not None
        assert result.sub_score == 0.0
        assert result.confidence == 0.0


class TestOrchestratorWiring:
    def test_fires_via_run_png_cpu(self, ctx):
        results = run_png_cpu(build_jpeg_was_here_png(), ctx)
        matches = [r for r in results if r.module == "png.jpeg_provenance"]
        assert len(matches) == 1
        assert matches[0].evidence.metadata_flag["coherent"] is False

    def test_born_digital_quiet_via_run_png_cpu(self, ctx):
        results = run_png_cpu(build_born_digital_png(), ctx)
        [match] = [r for r in results if r.module == "png.jpeg_provenance"]
        assert match.sub_score == 0.0
