"""
ForensicHubModel — real-weights wrapper over scu-zjz/ForensicHub (ARCHITECTURE.md §7).

Weights are NOT downloaded in this environment. See models/WEIGHTS.md for the
weight-download procedure. This module satisfies the ForensicModel protocol.

Supported models (registry_name present in their YAML):
  ManTraNet  → ForensicHub registry key "MantraNet"
  CAT-Net    → ForensicHub registry key "Cat_Net"  (needs cfg_file in catnet.yaml)
  TruFor     → ForensicHub registry key "Trufor"   (needs paths in trufor.yaml)

Unsupported (no registry_name / not in ForensicHub registry):
  IML-ViT, DocTamper/DTD, SDiFL, ForgerySleuth, FakeShield, TextSleuth.
  warmup() raises RuntimeError; Invariant #7 catches this in the pipeline and
  produces an errored ModuleResult — the job continues.

To activate: set FDP_MODEL_BACKEND=forensichub and follow models/WEIGHTS.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from fdp.models.base import ForensicModel, ImageInput, InferContext, NeuralOutput

_CONFIG_DIR = Path(__file__).parent / "configs"


def load_forensichub_config(forensichub_key: str) -> dict[str, Any]:
    """Load and validate models/configs/<forensichub_key>.yaml.

    Real, weight-free work that warmup() can exercise and tests can assert on:
    a missing or malformed config is a deploy error worth catching before any
    GPU work. Returns the parsed config dict.
    """
    path = _CONFIG_DIR / f"{forensichub_key}.yaml"
    if not path.is_file():
        raise FileNotFoundError(
            f"ForensicHub config not found: {path}. Every model in registry."
            "_MODEL_CONFIGS needs a configs/<forensichub_key>.yaml (see WEIGHTS.md)."
        )
    try:
        cfg = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ValueError(f"Malformed ForensicHub config {path}: {exc}") from exc
    if not isinstance(cfg, dict) or not cfg.get("forensichub_key"):
        raise ValueError(
            f"ForensicHub config {path} must be a mapping with a non-empty "
            "'forensichub_key'."
        )
    if cfg["forensichub_key"] != forensichub_key:
        raise ValueError(
            f"ForensicHub config {path} declares forensichub_key="
            f"{cfg['forensichub_key']!r}, expected {forensichub_key!r}."
        )
    return cfg


class ForensicHubModel:
    """Config-driven wrapper over ForensicHub for one logical model name.

    One YAML per model (models/configs/<forensichub_key>.yaml) maps the logical
    name to a ForensicHub registry key + init_config. The model is loaded warm
    inside the GPU worker at boot via warmup(); infer() is called per-image.
    """

    def __init__(
        self,
        name: str,
        accepts: frozenset[str],
        requires_gpu: bool,
        reads_compression_history: bool,
        forensichub_key: str,
    ) -> None:
        self.name = name
        self.accepts = accepts
        self.requires_gpu = requires_gpu
        self.reads_compression_history = reads_compression_history
        self.forensichub_key = forensichub_key
        self._config: dict[str, Any] | None = None
        self._model: object | None = None  # ForensicHub model handle, set by warmup()
        self._device: object | None = None  # torch.device, set by warmup()

    def warmup(self) -> None:
        """Resolve config, build model, load weights.

        Steps, in order, so failures are specific and testable:
          1. Load + validate the per-model YAML config (weight-free).
          2. Check that a registry_name is present (not all models are in ForensicHub).
          3. Import torch + the ForensicHub package (clean RuntimeError if absent).
          4. Validate that no init_config value is null (catches unconfigured paths).
          5. Build model via build_from_registry, move to device, set eval mode.
        See models/WEIGHTS.md for setup instructions.
        """
        self._config = load_forensichub_config(self.forensichub_key)

        registry_name: str | None = self._config.get("registry_name")
        if not registry_name:
            raise RuntimeError(
                f"{self.name!r} (key {self.forensichub_key!r}) has no registry_name in "
                f"its YAML — this model is not available in the ForensicHub registry. "
                "It will be served via the stub (Invariant #7). "
                "See models/WEIGHTS.md for the list of supported models."
            )

        try:
            import torch  # type: ignore[import]
        except ImportError as exc:
            raise RuntimeError(
                "torch is not installed. Run: pip install torch torchvision"
            ) from exc

        try:
            from ForensicHub.registry import MODELS, build_from_registry  # type: ignore[import]
        except ImportError as exc:
            raise RuntimeError(
                f"ForensicHub package not installed. "
                f"Run: pip install 'git+https://github.com/scu-zjz/ForensicHub' "
                f"then follow models/WEIGHTS.md to download weights for {self.name!r}."
            ) from exc

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        init_config: dict[str, Any] = self._config.get("init_config") or {}
        # Catch null placeholder values before handing off to ForensicHub.
        null_keys = [k for k, v in init_config.items() if v is None]
        if null_keys:
            raise RuntimeError(
                f"ForensicHub init_config for {self.name!r} has unset (null) "
                f"path(s): {null_keys}. "
                f"Fill them in models/configs/{self.forensichub_key}.yaml "
                "or follow models/WEIGHTS.md."
            )

        model = build_from_registry(MODELS, {"name": registry_name, "init_config": init_config})
        model = model.to(self._device).eval()
        self._model = model

    def infer(self, image: ImageInput, ctx: InferContext) -> NeuralOutput:
        """Run one image through the ForensicHub model and return a NeuralOutput.

        Input preprocessing:
          - For all models: open original_bytes → resize to 256×256 →
            ImageNet-normalize → float32 tensor 1×3×256×256.
          - For reads_compression_history=True models (CAT-Net): original_bytes
            is NEVER re-encoded (Invariant #2). We still convert to a normalized
            tensor here because ForensicHub's unified interface expects a tensor;
            ForensicHub's internal CAT-Net preprocessing reads DCT from the bytes
            it stores during dataset loading before this point.

        Output mapping:
          - pixel_mask: pred_mask[0,0] resized back to original image dimensions.
          - sub_score:  sigmoid(pred_label).mean() if pred_label is not None,
                        else pixel_mask.max().
          - confidence: 0.9 (real model, high trust compared to the stub's 0.6–0.7).
        """
        if self._model is None:
            raise RuntimeError(
                f"warmup() must be called before infer() on ForensicHubModel({self.name!r})."
            )

        import io

        import numpy as np
        import torch
        import torch.nn.functional as F
        from PIL import Image as PILImage

        # Decode original bytes to PIL — never re-encode (Invariant #2).
        pil = PILImage.open(io.BytesIO(image.original_bytes)).convert("RGB")
        orig_h, orig_w = pil.height, pil.width

        # Resize + ImageNet normalise → float32 tensor 1×3×256×256.
        pil_256 = pil.resize((256, 256), PILImage.BILINEAR)
        arr = np.array(pil_256, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        tensor = (
            torch.from_numpy(arr.transpose(2, 0, 1))
            .unsqueeze(0)
            .to(self._device)  # type: ignore[arg-type]
        )

        with torch.no_grad():
            out: dict[str, object] = self._model(  # type: ignore[operator]
                image=tensor,
                label=torch.zeros(1, dtype=torch.long, device=self._device),  # type: ignore[arg-type]
                mask=torch.zeros(1, 1, 256, 256, device=self._device),  # type: ignore[arg-type]
            )

        # --- pixel mask ---
        raw_mask = out.get("pred_mask")
        pixel_mask: np.ndarray | None = None
        if raw_mask is not None:
            m = raw_mask  # type: ignore[assignment]
            if hasattr(m, "float"):
                m = m.float()
            if m.ndim == 4:
                m = m[0, 0]
            elif m.ndim == 3:
                m = m[0]
            resized = F.interpolate(
                m.unsqueeze(0).unsqueeze(0),
                size=(orig_h, orig_w),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            pixel_mask = np.clip(
                resized.cpu().numpy().astype(np.float32), 0.0, 1.0
            )

        # --- sub_score ---
        pred_label = out.get("pred_label")
        if pred_label is not None:
            import torch as _torch
            if isinstance(pred_label, _torch.Tensor):
                sub_score = float(_torch.sigmoid(pred_label).mean().cpu())
            else:
                sub_score = float(pred_label)
        elif pixel_mask is not None:
            sub_score = float(pixel_mask.max())
        else:
            sub_score = 0.0

        return NeuralOutput(
            sub_score=max(0.0, min(1.0, sub_score)),
            confidence=0.9,
            pixel_mask=pixel_mask,
            rationale=None,
        )


def _assert_protocol_compat() -> None:
    """Compile-time check that ForensicHubModel satisfies ForensicModel protocol."""
    _: ForensicModel = ForensicHubModel(  # type: ignore[assignment]
        name="check",
        accepts=frozenset({"jpeg"}),
        requires_gpu=True,
        reads_compression_history=False,
        forensichub_key="catnet",
    )
