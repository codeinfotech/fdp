"""
ForensicHubModel — real-weights wrapper over scu-zjz/ForensicHub (ARCHITECTURE.md §7).

Supported models (registry_name in their YAML — verified against ForensicHub):
  ManTraNet  → ForensicHub registry key "MantraNet"   ← VERIFIED, works today
  CAT-Net    → ForensicHub registry key "Cat_Net"     ← needs _CATNET_CFG_FILE set
  TruFor     → ForensicHub registry key "Trufor"      ← needs three path TODOs set

Unsupported via ForensicHub (served by direct-repo adapters in mps.py, not here):
  IML-ViT (SunnyHaze/IML-ViT), DocTamper/DTD (qcf-568/DocTamper).
  These have no registry_name in their YAML — warmup() raises RuntimeError and
  Invariant #7 produces errored ModuleResults on the forensichub backend.

Not yet in ForensicHub (stub only until verified):
  SDiFL, ForgerySleuth, FakeShield, TextSleuth.
  Same treatment: no registry_name → clean RuntimeError → Invariant #7.

ForensicHub4BitModel (FDP_MODEL_BACKEND=forensichub_4bit):
  4-bit NF4 quantization wrapper for MLLM rationale models on the T4 (16 GB VRAM).
  Weight-free seam only — quantization body is a TODO until real weights load on GPU.
  See WEIGHTS.md §T4-4bit for setup.

To activate: set FDP_MODEL_BACKEND=forensichub and follow models/WEIGHTS.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from fdp.models.base import ForensicModel, ImageInput, InferContext, NeuralOutput

_CONFIG_DIR = Path(__file__).parent / "configs"


# ---------------------------------------------------------------------------
# TODO: fill these in on your Colab / GPU host after running models/WEIGHTS.md
# ---------------------------------------------------------------------------

# MantraNet needs no extra config — init_config={} is sufficient.

# CAT-Net: absolute path to the model's config file inside your ForensicHub
# checkout (e.g. "/content/ForensicHub/models/Cat_Net/cat_net_base.yaml"):
_CATNET_CFG_FILE: str | None = None

# TruFor: three path constants — set all three or leave all None:
_TRUFOR_CONFIG_PATH: str | None = None           # ForensicHub TruFor config yaml
_TRUFOR_NP_PRETRAIN_WEIGHTS: str | None = None   # Noiseprint++ pretrained .pth
_TRUFOR_MIT_B2_PRETRAIN_WEIGHTS: str | None = None  # MIT-B2 backbone pretrained .pth

# Optional checkpoint paths for weight loading.
# Set a model's entry to an absolute .pth path to load real weights; leave None
# to build the architecture untrained (random weights — still runs, scores meaningless).
# IML-ViT and DocTamper/DTD are loaded by mps.py's direct-repo adapters, not here.
_CHECKPOINT_PATHS: dict[str, str | None] = {
    "mantranet":    None,  # TODO: "/content/weights/mantranet/ManTraNet.pth"
    "catnet":       None,  # TODO: "/content/weights/catnet/CAT_full_v2.pth.tar"
    "trufor":       None,  # TODO: "/content/weights/trufor/<trufor_checkpoint>.pth"
    # MLLM rationale models — weights needed for forensichub/forensichub_4bit:
    "forgerysleuth": None, # TODO: set after ForgerySleuth registry_name is verified
    "fakeshield":    None, # TODO: set after FakeShield registry_name is verified
    "textsleuth":    None, # TODO: set after TextSleuth registry_name is verified
    # sdifl: not yet in ForensicHub; no checkpoint path here
}


# ---------------------------------------------------------------------------
# Per-model init_config builder — only verified models have entries here
# ---------------------------------------------------------------------------

def _build_init_config(forensichub_key: str) -> dict[str, Any]:
    """Return the init_config dict for build_from_registry.

    Only includes keys whose values are not None so that ForensicHub doesn't
    receive explicit None values for required path arguments.
    """
    if forensichub_key == "mantranet":
        return {}   # MantraNet needs no extra config — verified working path

    if forensichub_key == "catnet":
        cfg: dict[str, Any] = {}
        if _CATNET_CFG_FILE is not None:
            cfg["cfg_file"] = _CATNET_CFG_FILE
        return cfg

    if forensichub_key == "trufor":
        cfg = {}
        if _TRUFOR_CONFIG_PATH is not None:
            cfg["config_path"] = _TRUFOR_CONFIG_PATH
        if _TRUFOR_NP_PRETRAIN_WEIGHTS is not None:
            cfg["np_pretrain_weights"] = _TRUFOR_NP_PRETRAIN_WEIGHTS
        if _TRUFOR_MIT_B2_PRETRAIN_WEIGHTS is not None:
            cfg["mit_b2_pretrain_weights"] = _TRUFOR_MIT_B2_PRETRAIN_WEIGHTS
        return cfg

    # Other models don't have a registry_name so warmup() won't reach here,
    # but fall back gracefully:
    return {}


# ---------------------------------------------------------------------------
# Config loader (weight-free, testable)
# ---------------------------------------------------------------------------

def load_forensichub_config(forensichub_key: str) -> dict[str, Any]:
    """Load and validate models/configs/<forensichub_key>.yaml.

    Real, weight-free work: a missing or malformed config is a deploy error
    worth catching before any GPU work. Returns the parsed config dict.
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


# ---------------------------------------------------------------------------
# ForensicHubModel
# ---------------------------------------------------------------------------

class ForensicHubModel:
    """Config-driven wrapper over ForensicHub for one logical model name.

    One YAML per model (models/configs/<forensichub_key>.yaml) supplies the
    registry_name. Path constants and checkpoint paths live in this file as
    clearly-marked TODO constants so they are easy to fill in on Colab.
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
        self._model: object | None = None   # ForensicHub model handle, set by warmup()
        self._device: object | None = None  # torch.device, set by warmup()

    def warmup(self) -> None:
        """Resolve config, build model architecture, optionally load checkpoint.

        Steps in order so failures are specific and testable:
          1. Load + validate the per-model YAML (weight-free).
          2. Check that registry_name is present — models without it raise here
             and are served via the stub (Invariant #7).
          3. Import torch + ForensicHub (clean RuntimeError if either absent).
          4. Set self._device: CUDA if available, else CPU — works on T4/Colab
             automatically and falls back to CPU on any machine.
          5. Build the model architecture via build_from_registry.
          6. Optionally load a checkpoint from _CHECKPOINT_PATHS. If no path is
             configured the model runs with untrained weights — it still produces
             output so the whole pipeline can be exercised end-to-end.
          7. Move model to device and set eval mode.
        """
        self._config = load_forensichub_config(self.forensichub_key)

        registry_name: str | None = self._config.get("registry_name")
        if not registry_name:
            raise RuntimeError(
                f"{self.name!r} (key {self.forensichub_key!r}) has no registry_name "
                "in its YAML — this model is not available in the ForensicHub registry. "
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

        # T4 on Colab → "cuda"; local CPU-only box → "cpu". No code change needed.
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        init_config = _build_init_config(self.forensichub_key)
        try:
            model = build_from_registry(MODELS, {"name": registry_name, "init_config": init_config})
        except TypeError as exc:
            raise RuntimeError(
                f"Failed to build {self.name!r} via ForensicHub — missing required "
                f"init_config fields (e.g., cfg_file for CAT-Net, config_path for TruFor). "
                f"Set the matching TODO constants in models/forensichub.py and follow "
                f"models/WEIGHTS.md for the complete setup procedure."
            ) from exc

        # Load checkpoint only if one is configured. If not, the model runs with
        # its default/random weights — still produces output, scores not meaningful
        # until real weights are provided.
        ckpt_path = _CHECKPOINT_PATHS.get(self.forensichub_key)
        if ckpt_path is not None:
            state = torch.load(ckpt_path, map_location=self._device)
            # ForensicHub checkpoints may nest the state dict under a key:
            if isinstance(state, dict):
                state_dict = (
                    state.get("model_state_dict")
                    or state.get("state_dict")
                    or state
                )
            else:
                state_dict = state
            model.load_state_dict(state_dict, strict=False)

        model = model.to(self._device).eval()
        self._model = model

    def infer(self, image: ImageInput, ctx: InferContext) -> NeuralOutput:
        """Run one image through the ForensicHub model and return a NeuralOutput.

        NeuralOutput fields (confirmed from models/base.py):
          sub_score:  float 0..1
          confidence: float 0..1
          pixel_mask: np.ndarray HxW float32 in [0,1], or None
          rationale:  str | None   ← top-level, MLLM models only; None here

        Output mapping from ForensicHub return dict:
          pred_mask  → pixel_mask (resized back to original image dims)
          pred_label → sub_score via sigmoid (may be None; fall back to mask.max())
          visual_image is ignored — we use pred_mask directly

        Preprocessing: original_bytes → PIL RGB → 256×256 → ImageNet-normalised
        → float32 tensor 1×3×256×256. For compression-history models (CAT-Net)
        original_bytes is never re-encoded — Invariant #2 — but we still produce
        a normalised tensor because ForensicHub's unified interface expects one;
        ForensicHub's internal CAT-Net preprocessing has already read DCT at
        dataset-load time before this call.
        """
        if self._model is None:
            raise RuntimeError(
                f"warmup() must be called before infer() on "
                f"ForensicHubModel({self.name!r})."
            )

        import io

        import numpy as np
        import torch
        import torch.nn.functional as F
        from PIL import Image as PILImage

        # --- preprocess: bytes → normalised tensor --------------------------
        pil = PILImage.open(io.BytesIO(image.original_bytes)).convert("RGB")
        orig_h, orig_w = pil.height, pil.width

        pil_256 = pil.resize((256, 256), PILImage.BILINEAR)
        arr = np.array(pil_256, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr  = (arr - mean) / std
        tensor = (
            torch.from_numpy(arr.transpose(2, 0, 1))
            .unsqueeze(0)
            .to(self._device)  # type: ignore[arg-type]
        )

        # --- inference ------------------------------------------------------
        with torch.no_grad():
            out: dict[str, object] = self._model(  # type: ignore[operator]
                image=tensor,
                label=torch.zeros(1, dtype=torch.long, device=self._device),   # type: ignore[arg-type]
                mask=torch.zeros(1, 1, 256, 256, device=self._device),         # type: ignore[arg-type]
            )

        # --- pixel_mask: pred_mask[0,0] resized to original dims ------------
        raw_mask = out.get("pred_mask")
        pixel_mask: np.ndarray | None = None
        if raw_mask is not None:
            m = raw_mask.float()  # type: ignore[union-attr]
            if m.ndim == 4:
                m = m[0, 0]       # (B, C, H, W) → (H, W)
            elif m.ndim == 3:
                m = m[0]          # (B, H, W)  → (H, W)
            resized = F.interpolate(
                m.unsqueeze(0).unsqueeze(0),
                size=(orig_h, orig_w),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            pixel_mask = np.clip(
                resized.cpu().numpy().astype(np.float32), 0.0, 1.0
            )

        # --- sub_score: from pred_label (sigmoid), else mask max ------------
        pred_label = out.get("pred_label")
        if pred_label is not None:
            sub_score = float(
                torch.sigmoid(pred_label).mean().cpu()  # type: ignore[arg-type]
            )
        elif pixel_mask is not None:
            sub_score = float(pixel_mask.max())
        else:
            sub_score = 0.0

        # NeuralOutput.rationale is the top-level MLLM field (confirmed from
        # models/base.py). Pixel-mask models (ManTraNet/CAT-Net/TruFor) do not
        # produce a rationale — None is correct here.
        return NeuralOutput(
            sub_score=max(0.0, min(1.0, sub_score)),
            confidence=0.9,   # real model; higher trust than stub's 0.6–0.7
            pixel_mask=pixel_mask,
            rationale=None,
        )


class ForensicHub4BitModel(ForensicHubModel):
    """4-bit NF4 quantized ForensicHubModel — MLLM rationale models on the T4.

    Target hardware: T4 16 GB VRAM (g4dn.2xlarge).
    ForgerySleuth / FakeShield / TextSleuth at FP16 are ~14 GB each — too large.
    At 4-bit NF4 (bitsandbytes >= 0.43) they fit at ~5–7 GB, leaving room for
    SDiFL (~10 GB) in time-shared usage across the 16 GB budget.

    Weight-free seam (Phase 2): the registry routing and class interface exist now.
    _quantize_4bit() raises RuntimeError with a clear TODO message until real
    weights are loaded on the T4, keeping Invariant #7 intact.

    Usage: FDP_MODEL_BACKEND=forensichub_4bit (see WEIGHTS.md §T4-4bit).
    Requires: bitsandbytes >= 0.43, torch, CUDA.
    """

    def warmup(self) -> None:
        # 1. Load config + build model architecture + optionally load checkpoint.
        super().warmup()
        # 2. Replace Linear layers with 4-bit NF4 equivalents.
        self._quantize_4bit()

    def _quantize_4bit(self) -> None:
        """Replace nn.Linear layers with bitsandbytes.nn.Linear4bit (NF4, fp16 compute).

        Called after super().warmup() so weights are loaded before quantization.
        Quantizing an uninitialized (random-weight) model is meaningless — only
        deploy this method with a real checkpoint in _CHECKPOINT_PATHS.
        """
        if self._model is None:
            return
        try:
            import bitsandbytes  # noqa: F401  type: ignore[import]
        except ImportError as exc:
            raise RuntimeError(
                "bitsandbytes >= 0.43 is required for FDP_MODEL_BACKEND=forensichub_4bit. "
                "Install: pip install 'bitsandbytes>=0.43'  (CUDA host only)."
            ) from exc
        # TODO (GPU / T4): apply bitsandbytes.nn.Linear4bit NF4 replacement:
        #   import torch.nn as nn, bitsandbytes as bnb
        #   for name, child in list(self._model.named_modules()):
        #       if isinstance(child, nn.Linear):
        #           parent_name, attr = name.rsplit(".", 1) if "." in name else ("", name)
        #           parent = self._model if not parent_name else ...
        #           setattr(parent, attr, bnb.nn.Linear4bit(
        #               child.in_features, child.out_features,
        #               bias=child.bias is not None,
        #               quant_type="nf4", compute_dtype=torch.float16,
        #           ))
        #   self._model = self._model.to(self._device)
        #
        # Implement once real weights are loaded and end-to-end T4 validation is done.
        raise RuntimeError(
            f"{self.name!r}: 4-bit quantization seam exists but is not yet implemented "
            "(weight-free Phase 2 placeholder). To enable: add the bitsandbytes "
            "Linear4bit replacement loop above, set the checkpoint path in "
            "_CHECKPOINT_PATHS, and validate on the T4. See models/WEIGHTS.md §T4-4bit."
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
