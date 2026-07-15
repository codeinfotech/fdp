"""C2 interim diffusion-inpainting classifier (ROADMAP C2, 2026-07-15).

Covers the shared architecture module (fdp.models.c2_net) and the mps
adapter's plumbing. Does NOT require the trained checkpoint to exist --
these test the untrained network's shape/contract, mirroring how
test_models.py tests the mps registry seam without needing real weights.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")


class TestC2Net:
    def test_build_model_forward_shape(self):
        from fdp.models.c2_net import INPUT_SIZE, build_model

        model = build_model()
        model.eval()
        x = torch.randn(2, 3, INPUT_SIZE, INPUT_SIZE)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 1)

    def test_build_model_param_count_is_lean(self):
        """ROADMAP C2: "lean (ResNet/EfficientNet-scale)" -- not a heavy net.
        Bounds it well under a stock ResNet18 (~11M params) so an accidental
        architecture blow-up on this tiny (~430 image) dataset is caught."""
        from fdp.models.c2_net import build_model

        model = build_model()
        n_params = sum(p.numel() for p in model.parameters())
        assert 0 < n_params < 3_000_000

    def test_preprocess_rgb_shape_and_dtype(self):
        from fdp.models.c2_net import INPUT_SIZE, preprocess_rgb

        img = (np.random.default_rng(0).uniform(0, 255, (300, 400, 3))
               .astype(np.uint8))
        tensor = preprocess_rgb(img)
        assert tensor.shape == (3, INPUT_SIZE, INPUT_SIZE)
        assert tensor.dtype == torch.float32

    def test_preprocess_rgb_deterministic(self):
        from fdp.models.c2_net import preprocess_rgb

        img = (np.random.default_rng(42).uniform(0, 255, (128, 128, 3))
               .astype(np.uint8))
        a = preprocess_rgb(img)
        b = preprocess_rgb(img)
        assert torch.equal(a, b)

    def test_preprocess_rgb_handles_non_square_input(self):
        from fdp.models.c2_net import INPUT_SIZE, preprocess_rgb

        img = (np.random.default_rng(1).uniform(0, 255, (64, 512, 3))
               .astype(np.uint8))
        tensor = preprocess_rgb(img)
        assert tensor.shape == (3, INPUT_SIZE, INPUT_SIZE)


class TestC2InpaintAdapter:
    def test_infer_without_checkpoint_raises_actionably(self, tmp_path):
        from fdp.models.mps import C2InpaintAdapter

        adapter = C2InpaintAdapter()
        with pytest.raises(RuntimeError, match="checkpoint|train_c2_inpaint_classifier"):
            adapter.load("cpu", tmp_path)

    def test_infer_produces_valid_neural_output(self, tmp_path):
        """Smoke-tests the load()/infer() plumbing end-to-end with a freshly
        initialized (untrained) network saved as a throwaway checkpoint --
        does not require the real trained checkpoint to exist, so this runs
        in CI/any environment, unlike a true accuracy check."""
        import torch as _torch

        from fdp.models.base import ImageInput, InferContext
        from fdp.models.c2_net import build_model
        from fdp.models.mps import C2InpaintAdapter

        ckpt_dir = tmp_path / "c2_inpaint"
        ckpt_dir.mkdir()
        _torch.save({"state_dict": build_model().state_dict(), "epoch": 1,
                     "val_auc": 0.5}, ckpt_dir / "checkpoint.pth")

        adapter = C2InpaintAdapter()
        handle = adapter.load("cpu", tmp_path)

        normalized = np.random.default_rng(7).uniform(0, 1, (64, 64, 3)).astype(np.float32)
        image = ImageInput(original_bytes=b"fake", normalized=normalized, true_format="png")
        ctx = InferContext(job_id="t", model_name="SDiFL")
        out = adapter.infer(handle, image, ctx, "cpu")

        assert 0.0 <= out.sub_score <= 1.0
        assert 0.0 <= out.confidence <= 1.0
        assert out.pixel_mask is None

    def test_registered_under_sdifl_key(self):
        from fdp.models.mps import _ADAPTERS, C2InpaintAdapter

        assert isinstance(_ADAPTERS["sdifl"], C2InpaintAdapter)
