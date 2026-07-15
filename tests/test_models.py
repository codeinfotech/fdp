"""
Phase 1 — Model adapter tests.

Verifies:
1. All nine logical model names return a valid NeuralOutput in stub mode.
2. Output is deterministic (same bytes → same scores).
3. no-re-encode invariant: normalize() never modifies original_bytes.
4. Registry raises on unknown names / backends.
5. StubForensicModel satisfies the ForensicModel protocol at runtime.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from fdp.models import MODEL_NAMES, ForensicModel, ImageInput, InferContext, get_model
from fdp.models.base import NeuralOutput
from fdp.models.stub import StubForensicModel
from fdp.pipelines.common.image_normalize import normalize

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_jpeg_bytes(w: int = 64, h: int = 64) -> bytes:
    """Produce a minimal JPEG in memory using PIL."""
    img = Image.fromarray(
        np.tile(np.arange(w, dtype=np.uint8), (h, 1))[:, :, np.newaxis].repeat(3, axis=2)
    )
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _make_png_bytes(w: int = 64, h: int = 64) -> bytes:
    img = Image.fromarray(
        np.tile(np.arange(w, dtype=np.uint8), (h, 1))[:, :, np.newaxis].repeat(3, axis=2)
    )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


JPEG_BYTES = _make_jpeg_bytes()
PNG_BYTES = _make_png_bytes()


# ---------------------------------------------------------------------------
# Registry + stub round-trip for all nine models
# ---------------------------------------------------------------------------

class TestAllNineModels:
    """The Phase 1 acceptance bar: every logical model name → valid NeuralOutput."""

    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_stub_mode_returns_neural_output(self, name: str, monkeypatch):
        monkeypatch.setenv("FDP_MODEL_BACKEND", "stub")
        model = get_model(name)
        img_bytes = JPEG_BYTES if "jpeg" in model.accepts else PNG_BYTES
        image = ImageInput(original_bytes=img_bytes, true_format="jpeg")
        ctx = InferContext(job_id="test_job", model_name=name)

        model.warmup()
        result = model.infer(image, ctx)

        assert isinstance(result, NeuralOutput)
        assert 0.0 <= result.sub_score <= 1.0
        assert 0.0 <= result.confidence <= 1.0
        assert result.rationale is not None
        assert len(result.rationale) > 10

    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_pixel_mask_shape_and_dtype(self, name: str, monkeypatch):
        monkeypatch.setenv("FDP_MODEL_BACKEND", "stub")
        model = get_model(name)
        img_bytes = JPEG_BYTES
        image = ImageInput(original_bytes=img_bytes, true_format="jpeg")
        ctx = InferContext(job_id="test_job", model_name=name)
        result = model.infer(image, ctx)

        assert result.pixel_mask is not None
        assert result.pixel_mask.ndim == 2
        assert result.pixel_mask.dtype == np.float32
        assert result.pixel_mask.min() >= 0.0
        assert result.pixel_mask.max() <= 1.0


class TestStubMaskRaster:
    """§6.6: stub masks rasterize at the page aspect ratio, width 640."""

    def test_raster_dims_aspect_ratio(self):
        from fdp.models.stub import _raster_dims

        assert _raster_dims(800.0, 1131.0) == (640, round(640 * 1131 / 800))
        assert _raster_dims(1000.0, 500.0) == (640, 320)

    def test_raster_dims_fallback_when_dims_unavailable(self):
        from fdp.models.stub import _raster_dims

        assert _raster_dims(None, None) == (640, 900)
        assert _raster_dims(0.0, 100.0) == (640, 900)

    def test_mask_rasterized_at_page_aspect_ratio(self, monkeypatch):
        monkeypatch.setenv("FDP_MODEL_BACKEND", "stub")
        portrait = _make_png_bytes(w=400, h=600)  # H/W = 1.5
        model = get_model("IML-ViT")
        image = ImageInput(original_bytes=portrait, true_format="png")
        ctx = InferContext(job_id="raster", model_name="IML-ViT")
        result = model.infer(image, ctx)

        h, w = result.pixel_mask.shape
        assert w == 640
        assert h == round(640 * 600 / 400)  # aspect ratio preserved

    def test_undecodable_bytes_use_640x900_fallback(self, monkeypatch):
        monkeypatch.setenv("FDP_MODEL_BACKEND", "stub")
        model = get_model("CAT-Net")
        image = ImageInput(original_bytes=b"not an image", true_format="jpeg")
        ctx = InferContext(job_id="fb", model_name="CAT-Net")
        result = model.infer(image, ctx)
        assert result.pixel_mask.shape == (900, 640)


class TestDeterminism:
    def test_same_bytes_same_output(self, monkeypatch):
        monkeypatch.setenv("FDP_MODEL_BACKEND", "stub")
        model = get_model("CAT-Net")
        image = ImageInput(original_bytes=JPEG_BYTES, true_format="jpeg")
        ctx = InferContext(job_id="x", model_name="CAT-Net")

        r1 = model.infer(image, ctx)
        r2 = model.infer(image, ctx)

        assert r1.sub_score == r2.sub_score
        assert r1.confidence == r2.confidence
        assert r1.rationale == r2.rationale
        assert np.array_equal(r1.pixel_mask, r2.pixel_mask)

    def test_different_bytes_different_scores(self, monkeypatch):
        monkeypatch.setenv("FDP_MODEL_BACKEND", "stub")
        model = get_model("TruFor/Noiseprint++")
        img_a = ImageInput(original_bytes=JPEG_BYTES, true_format="jpeg")
        img_b = ImageInput(original_bytes=_make_jpeg_bytes(w=32, h=32), true_format="jpeg")
        ctx = InferContext(job_id="x", model_name="TruFor")

        r_a = model.infer(img_a, ctx)
        r_b = model.infer(img_b, ctx)

        # Different content hashes → different seeds → different scores.
        assert r_a.sub_score != r_b.sub_score


# ---------------------------------------------------------------------------
# Registry validation
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_unknown_name_raises_key_error(self, monkeypatch):
        monkeypatch.setenv("FDP_MODEL_BACKEND", "stub")
        with pytest.raises(KeyError, match="Unknown model"):
            get_model("NotAModel")

    def test_unknown_backend_raises_value_error(self, monkeypatch):
        monkeypatch.setenv("FDP_MODEL_BACKEND", "invalid_backend")
        with pytest.raises(ValueError, match="Unknown FDP_MODEL_BACKEND"):
            get_model("CAT-Net")

    def test_model_names_list_has_nine_entries(self):
        assert len(MODEL_NAMES) == 9

    def test_all_names_unique(self):
        assert len(set(MODEL_NAMES)) == len(MODEL_NAMES)

    def test_stub_protocol_compat(self, monkeypatch):
        monkeypatch.setenv("FDP_MODEL_BACKEND", "stub")
        model = get_model("ManTraNet")
        assert isinstance(model, StubForensicModel)
        assert isinstance(model, ForensicModel)  # runtime_checkable protocol check

    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_compression_history_flag_correct(self, name: str, monkeypatch):
        monkeypatch.setenv("FDP_MODEL_BACKEND", "stub")
        model = get_model(name)
        # Only CAT-Net and DocTamper should have this flag set.
        if name in ("CAT-Net", "DocTamper/DTD"):
            assert model.reads_compression_history is True, f"{name} should read compression history"
        else:
            assert model.reads_compression_history is False, f"{name} should not"


# ---------------------------------------------------------------------------
# mps backend routing (Apple Silicon real-weights — §7 / Phase 6)
# These assert the registry SEAM only; they never need torch or weights, so they
# run in the default torch-free suite. Actual inference is verified host-native.
# ---------------------------------------------------------------------------

# The 5 light CNN/ViT detectors + SDiFL (ROADMAP C2, 2026-07-15: the C2
# interim classifier — an FDP-trained lean CNN, NOT the stock SD3-based
# SDiFL — now occupies this logical-model slot on mps) run for real. The 3
# 7B-class MLLMs do not fit a 16 GB M1 budget → served by the stub.
_MPS_LIGHT = {"CAT-Net", "TruFor/Noiseprint++", "ManTraNet",
              "IML-ViT", "DocTamper/DTD", "SDiFL"}
_MPS_MLLM = {"ForgerySleuth", "FakeShield", "TextSleuth"}
_MPS_STUB_SERVED = _MPS_MLLM


class TestMpsBackendRouting:
    def test_light_models_route_to_mps_model(self, monkeypatch):
        from fdp.models.mps import MpsForensicModel

        monkeypatch.setenv("FDP_MODEL_BACKEND", "mps")
        for name in _MPS_LIGHT:
            model = get_model(name)
            assert isinstance(model, MpsForensicModel), name
            assert isinstance(model, ForensicModel)  # protocol still satisfied

    def test_stub_served_models_fall_back_to_stub(self, monkeypatch):
        monkeypatch.setenv("FDP_MODEL_BACKEND", "mps")
        for name in _MPS_STUB_SERVED:
            model = get_model(name)
            assert isinstance(model, StubForensicModel), name

    def test_mps_partition_covers_all_nine(self):
        assert _MPS_LIGHT | _MPS_STUB_SERVED == set(MODEL_NAMES)
        assert not (_MPS_LIGHT & _MPS_STUB_SERVED)

    def test_compression_history_preserved_on_mps(self, monkeypatch):
        monkeypatch.setenv("FDP_MODEL_BACKEND", "mps")
        assert get_model("CAT-Net").reads_compression_history is True
        assert get_model("IML-ViT").reads_compression_history is False

    def test_unwarmed_mps_model_raises_actionably(self, monkeypatch):
        # No torch / no weights → warmup raises a clean, actionable RuntimeError
        # (caught by the §11 per-module path; never crashes the job).
        import importlib.util

        if importlib.util.find_spec("torch") is not None:
            pytest.skip("torch present — clean-raise path is for torch-free envs")
        monkeypatch.setenv("FDP_MODEL_BACKEND", "mps")
        model = get_model("CAT-Net")
        with pytest.raises(RuntimeError, match="mps|PyTorch|weights"):
            model.warmup()


# ---------------------------------------------------------------------------
# image_normalize — no-re-encode invariant
# ---------------------------------------------------------------------------

class TestImageNormalize:
    def test_original_bytes_identity(self):
        """normalize() must return the exact same original_bytes object (not a copy)."""
        image = ImageInput(original_bytes=JPEG_BYTES, true_format="jpeg")
        normalized = normalize(image)
        assert normalized.original_bytes is image.original_bytes  # identity check

    def test_normalized_is_float32_rgb(self):
        image = ImageInput(original_bytes=JPEG_BYTES, true_format="jpeg")
        normalized = normalize(image)
        assert normalized.normalized is not None
        assert normalized.normalized.ndim == 3
        assert normalized.normalized.shape[2] == 3
        assert normalized.normalized.dtype == np.float32
        assert normalized.normalized.min() >= 0.0
        assert normalized.normalized.max() <= 1.0

    def test_normalize_png(self):
        image = ImageInput(original_bytes=PNG_BYTES, true_format="png")
        normalized = normalize(image)
        assert normalized.original_bytes is image.original_bytes
        assert normalized.normalized is not None
        assert normalized.normalized.shape[2] == 3

    def test_target_size_resize(self):
        image = ImageInput(original_bytes=JPEG_BYTES, true_format="jpeg")
        normalized = normalize(image, target_size=(32, 32))
        assert normalized.normalized is not None
        assert normalized.normalized.shape == (32, 32, 3)

    def test_true_format_preserved(self):
        image = ImageInput(original_bytes=JPEG_BYTES, true_format="image/jpeg")
        normalized = normalize(image)
        assert normalized.true_format == "image/jpeg"

    def test_normalize_does_not_set_original_bytes_to_none(self):
        image = ImageInput(original_bytes=JPEG_BYTES, true_format="jpeg")
        normalized = normalize(image)
        assert normalized.original_bytes is not None
        assert len(normalized.original_bytes) == len(JPEG_BYTES)

    def test_content_hash_unchanged_after_normalize(self):
        image = ImageInput(original_bytes=JPEG_BYTES, true_format="jpeg")
        original_hash = image.content_hash
        normalized = normalize(image)
        assert normalized.content_hash == original_hash
