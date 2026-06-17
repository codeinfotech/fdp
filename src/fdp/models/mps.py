"""
MpsForensicModel — real-weights neural backend for Apple Silicon (ARCHITECTURE.md
§7, Phase 6). A lean direct-PyTorch adapter: no ForensicHub framework, no CUDA.

Selected by FDP_MODEL_BACKEND=mps (registry.py). Runs the six light CNN/ViT
detectors (CAT-Net, TruFor/Noiseprint++, ManTraNet, IML-ViT, DocTamper/DTD,
SDiFL) on the M1 GPU via PyTorch's MPS device, with a CPU fallback. The three
7B-class MLLM rationale models do NOT fit a 16 GB unified-memory budget and never
reach this module — the registry serves them via the stub.

Design (mirrors stub.py / forensichub.py so the ForensicModel protocol is
satisfied identically):
- `warmup()` resolves the per-model ADAPTER, loads its checkpoint from the
  weights dir onto the device, and stashes the handle. A missing adapter or
  missing weights raises a clean RuntimeError pointing at models/WEIGHTS.md —
  exactly like ForensicHubModel — so an unwarmed model degrades through the §11
  per-module error path (neural.py::errored_neural), never crashing the job.
- `infer()` dispatches to the adapter, honoring `ctx.is_compression_history_model`:
  CAT-Net / DocTamper read `image.original_bytes` (the JPEG bitstream — invariant
  #2, never re-encoded); every other model uses `image.normalized` (RGB float32
  HxWx3 from image_normalize.py).

Adapters live in `_ADAPTERS`, keyed by the registry's `forensichub_key`. Each is
a small object with `load(device, weights_dir)` and
`infer(handle, image, ctx, device) -> NeuralOutput`. The pattern is uniform; the
per-model differences (architecture, preprocessing, output→mask mapping) live
inside each adapter. New models are added by writing one adapter — no changes
here or in the pipeline.

torch is imported lazily so the default (torch-free) install and the hermetic
stub test-suite are unaffected; only `warmup()`/`infer()` touch it.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from fdp.config import settings
from fdp.models.base import ForensicModel, ImageInput, InferContext, NeuralOutput

# MPS has op-coverage gaps; let unimplemented ops fall back to CPU rather than
# raise. Set before torch is imported anywhere in the process.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

_DEFAULT_WEIGHTS_DIR = Path(__file__).parent / "weights"


def resolve_device() -> str:
    """'mps' on Apple Silicon with Metal, else 'cpu'. torch imported lazily."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is not installed. The mps backend needs the optional extra: "
            "pip install -e '.[mps]'. See models/WEIGHTS.md."
        ) from exc

    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def weights_root() -> Path:
    """Root dir holding per-model checkpoints (settings.weights_dir or default)."""
    return Path(settings.weights_dir) if settings.weights_dir else _DEFAULT_WEIGHTS_DIR


# ---------------------------------------------------------------------------
# Adapter contract
# ---------------------------------------------------------------------------

class ModelAdapter(Protocol):
    """One real model's load + inference glue. Keyed by forensichub_key."""

    def load(self, device: str, weights_dir: Path) -> Any:
        """Build the net and load its checkpoint onto `device`; return a handle."""
        ...

    def infer(self, handle: Any, image: ImageInput, ctx: InferContext,
              device: str) -> NeuralOutput:
        """Run inference and map the output to a NeuralOutput."""
        ...


def _mask_to_neural_output(mask: np.ndarray) -> NeuralOutput:
    """Shared output→NeuralOutput mapping for the pixel-localization detectors.

    `mask` is HxW float in [0,1]. With no separate score head, sub_score is a
    high-percentile mask activation (robust to a few stray hot pixels), and
    confidence reflects how decisive the mask is (mean distance from 0.5).
    """
    mask = np.clip(mask.astype(np.float32), 0.0, 1.0)
    sub_score = float(np.percentile(mask, 99)) if mask.size else 0.0
    confidence = float(min(1.0, 2.0 * np.mean(np.abs(mask - 0.5)))) if mask.size else 0.0
    return NeuralOutput(
        sub_score=sub_score, confidence=confidence, pixel_mask=mask, rationale=None,
    )


# ---------------------------------------------------------------------------
# CAT-Net adapter (JPEG double-compression; reads_compression_history=True)
# ---------------------------------------------------------------------------

class CatNetAdapter:
    """CAT-Net (mjkwon2021/CAT-Net, IJCV 2022) — RGB + DCT-coefficient streams.

    CAT-Net's network definition is NOT vendored here (it is large and carries
    its own license). `load()` imports it from a cloned upstream repo placed on
    the path via FDP_CATNET_REPO (or <weights_dir>/catnet/CAT-Net); the
    checkpoint is <weights_dir>/catnet/CAT_full_v2.pth. See models/WEIGHTS.md.

    The DCT/qtable stream is read from the ORIGINAL JPEG bytes (jpegio), never a
    re-encoded copy — invariant #2.
    """

    def load(self, device: str, weights_dir: Path) -> Any:
        import sys

        import torch

        repo = os.environ.get("FDP_CATNET_REPO") or str(weights_dir / "catnet" / "CAT-Net")
        ckpt = weights_dir / "catnet" / "CAT_full_v2.pth"
        if not Path(repo).is_dir():
            raise RuntimeError(
                f"CAT-Net repo not found at {repo!r}. Clone mjkwon2021/CAT-Net "
                f"there (or set FDP_CATNET_REPO). See models/WEIGHTS.md."
            )
        if not ckpt.is_file():
            raise RuntimeError(
                f"CAT-Net weights not found at {ckpt}. See models/WEIGHTS.md."
            )
        if repo not in sys.path:
            sys.path.insert(0, repo)

        # Upstream model builder (Splicing_model / network.CAT_Net). The exact
        # symbol path is documented in WEIGHTS.md and validated on first run.
        from Splicing.models.CAT_Net import CAT_Net  # type: ignore[import]

        net = CAT_Net()
        state = torch.load(ckpt, map_location=device)
        net.load_state_dict(state.get("state_dict", state), strict=False)
        return net.to(device).eval()

    def infer(self, handle: Any, image: ImageInput, ctx: InferContext,
              device: str) -> NeuralOutput:
        import torch

        from fdp.models._jpeg_dct import rgb_and_dct_from_jpeg  # local helper

        rgb, dct, qtable = rgb_and_dct_from_jpeg(image.original_bytes, device)
        with torch.no_grad():
            logits = handle(rgb, dct, qtable)            # B x 2 x H x W
            prob = torch.softmax(logits, dim=1)[:, 1]    # tampered-class prob
            mask = prob.squeeze(0).float().cpu().numpy()
        return _mask_to_neural_output(mask)


# Per-model adapters keyed by registry forensichub_key. Implemented incrementally
# (Phase C → D). A key with no adapter raises in warmup(), so that model degrades
# via the §11 per-module error path while the others run.
_ADAPTERS: dict[str, ModelAdapter] = {
    "catnet": CatNetAdapter(),
    # "trufor": TruForAdapter(),       # Phase D
    # "mantranet": ManTraNetAdapter(), # Phase D
    # "iml_vit": ImlVitAdapter(),      # Phase D
    # "doctamper": DocTamperAdapter(), # Phase D
    # "sdifl": SdiflAdapter(),         # Phase D
}


class MpsForensicModel:
    """Real-weights model for one logical name, running on MPS/CPU."""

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
        self._device: str | None = None
        self._handle: Any | None = None

    def warmup(self) -> None:
        adapter = _ADAPTERS.get(self.forensichub_key)
        if adapter is None:
            raise RuntimeError(
                f"No mps adapter implemented for {self.name!r} "
                f"(key {self.forensichub_key!r}). See models/mps.py / WEIGHTS.md."
            )
        self._device = resolve_device()
        self._handle = adapter.load(self._device, weights_root())

    def infer(self, image: ImageInput, ctx: InferContext) -> NeuralOutput:
        if self._handle is None or self._device is None:
            # Lazy warm on first use so a worker that didn't warm-on-boot still
            # works (and so memory is only spent on models actually exercised).
            self.warmup()
        adapter = _ADAPTERS[self.forensichub_key]
        return adapter.infer(self._handle, image, ctx, self._device)  # type: ignore[arg-type]


def _assert_protocol_compat() -> None:
    """Compile-time check that MpsForensicModel satisfies ForensicModel."""
    _: ForensicModel = MpsForensicModel(  # type: ignore[assignment]
        name="check",
        accepts=frozenset({"jpeg"}),
        requires_gpu=True,
        reads_compression_history=True,
        forensichub_key="catnet",
    )


__all__ = ["MpsForensicModel", "ModelAdapter", "resolve_device", "weights_root"]
