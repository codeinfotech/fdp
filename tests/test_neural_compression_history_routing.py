"""infer_model must flag compression-history handling per INPUT, not per model.

ROADMAP 2026-07-16 ("adjacent finding"): `reads_compression_history` is a
static per-model property, but compression history only exists when the input
actually is a JPEG. DocTamper carries the property AND runs on PNG — so the
production path (`run_png_neural` → `infer_model`) flagged its PNG calls as
compression-history input, which (a) sent raw PNG bytes down the adapter's
read-DCT-from-JPEG-bitstream path (jpegio parse failure, zero DCT map), and
(b) skipped normalize(), leaving `image.normalized` unset for the adapter's
PNG synthetic-grayscale-JPEG-Q95 branch — making that branch dead code in
production. It was only ever exercised by `diagnose_doctamper_v1.py`, whose
hand-built InferContext already used `fmt == "jpeg"` — the exact semantics
this fix gives the production path.

These tests pin the wiring at the production entry point with a capturing
fake model, no weights needed.
"""

from __future__ import annotations

import pytest

from fdp.pipelines.common import neural
from fdp.pipelines.common.context import PipelineContext
from fdp.models.base import NeuralOutput

FIXTURES = __file__.rsplit("/", 1)[0] + "/fixtures"


class _CapturingModel:
    """Minimal ForensicModel standing in for DocTamper: claims compression
    history (as the real registry entry does) and records what infer() got."""

    name = "capture"
    requires_gpu = False
    reads_compression_history = True

    def __init__(self):
        self.seen_image = None
        self.seen_ctx = None

    def warmup(self) -> None:  # pragma: no cover — protocol completeness
        pass

    def infer(self, image, ctx) -> NeuralOutput:
        self.seen_image = image
        self.seen_ctx = ctx
        return NeuralOutput(sub_score=0.5, confidence=0.5)


@pytest.fixture
def ctx():
    return PipelineContext(job_id="t", page_index=0, source_kind="native_image")


@pytest.fixture
def capture(monkeypatch):
    model = _CapturingModel()
    monkeypatch.setattr(neural, "get_model", lambda name: model)
    return model


def _bytes(name: str) -> bytes:
    with open(f"{FIXTURES}/{name}", "rb") as f:
        return f.read()


def test_png_input_is_not_compression_history(ctx, capture):
    """PNG through the production entry point: the ctx flag must be False and
    a normalized tensor must be present (the adapter's PNG branch consumes
    image.normalized)."""
    neural.infer_model("DocTamper/DTD", _bytes("sample.png"), ctx, "png")
    assert capture.seen_ctx.is_compression_history_model is False
    assert capture.seen_image.normalized is not None
    assert capture.seen_image.normalized.ndim == 3


def test_png_original_bytes_still_passed_through(ctx, capture):
    """Normalization must not replace the original buffer (§7 invariant #2):
    the adapter still receives the exact original PNG bytes."""
    data = _bytes("sample.png")
    neural.infer_model("DocTamper/DTD", data, ctx, "png")
    assert capture.seen_image.original_bytes == data


def test_jpeg_input_keeps_compression_history_semantics(ctx, capture):
    """JPEG behavior is unchanged: flag True, normalize() skipped so the
    model reads the original bitstream (no re-encode, §7 invariant #2)."""
    neural.infer_model("DocTamper/DTD", _bytes("sample.jpg"), ctx, "jpeg")
    assert capture.seen_ctx.is_compression_history_model is True
    assert capture.seen_image.normalized is None


def test_non_compression_history_model_unchanged(ctx, capture):
    """A model without the property behaves exactly as before on JPEG:
    flag False, normalized tensor present."""
    capture.reads_compression_history = False
    neural.infer_model("TruFor/Noiseprint++", _bytes("sample.jpg"), ctx, "jpeg")
    assert capture.seen_ctx.is_compression_history_model is False
    assert capture.seen_image.normalized is not None
