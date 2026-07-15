"""
MpsForensicModel — real-weights neural backend for Apple Silicon (ARCHITECTURE.md
§7, Phase 6). A lean direct-PyTorch adapter: no ForensicHub framework, no CUDA.

Selected by FDP_MODEL_BACKEND=mps (registry.py). Runs the five light CNN/ViT
detectors (CAT-Net, TruFor/Noiseprint++, ManTraNet, IML-ViT, DocTamper/DTD)
on the M1 GPU via PyTorch's MPS device, with a CPU fallback. SDiFL (SD3-based,
~10 GB) and the three 7B-class MLLM rationale models do NOT fit a 16 GB
unified-memory budget — the registry serves them via the stub.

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
import logging
import os
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from fdp.config import settings
from fdp.models.base import ForensicModel, ImageInput, InferContext, NeuralOutput

_log = logging.getLogger(__name__)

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
    high-percentile mask activation (robust to a few stray hot pixels).

    Confidence measures LOCALIZATION CONTRAST — how decisively the flagged hot
    region stands out from the page background — NOT the mask's global sharpness.
    The old `2·mean(|mask−0.5|)` formula rewarded crisp binary masks and punished
    soft probability maps: a diffuse-but-correct DocTamper map scored ~0.25 while
    a flat "I see nothing" ManTraNet mask scored ~0.93, so a wrong-detector
    abstention out-weighed the specialist that actually localized the forgery.
    Here, separation = (hot region − typical pixel) makes a correctly-localized
    soft mask read confident, and a flat mask (clean OR uniformly uncertain) read
    as an abstention (low confidence) rather than a confident clean vote that
    dilutes the soft aggregate. The saturation term keeps a uniformly-high mask
    (whole-image detection) confident, where separation alone would collapse.
    """
    mask = np.clip(mask.astype(np.float32), 0.0, 1.0)
    if not mask.size:
        return NeuralOutput(sub_score=0.0, confidence=0.0, pixel_mask=mask, rationale=None)
    sub_score = float(np.percentile(mask, 99))
    p50 = float(np.median(mask))
    separation = sub_score - p50              # how decisively the hot region stands out
    saturation = max(0.0, p50 - 0.5)          # whole-image confident detection case
    confidence = float(min(1.0, separation + saturation))
    return NeuralOutput(
        sub_score=sub_score, confidence=confidence, pixel_mask=mask, rationale=None,
    )


# ---------------------------------------------------------------------------
# CAT-Net adapter (JPEG double-compression; reads_compression_history=True)
# ---------------------------------------------------------------------------

class CatNetAdapter:
    """CAT-Net (mjkwon2021/CAT-Net, IJCV 2022) — RGB + DCT-coefficient streams.

    Repo layout after cloning:
      CAT-Net/
        experiments/CAT_full.yaml   ← config (architecture + pretrained paths)
        lib/models/network_CAT.py   ← CAT_Net class + get_seg_model()
        lib/config/                 ← yacs config

    Checkpoint layout expected in <weights_dir>/catnet/:
      CAT_full_v2.pth.tar           ← full trained checkpoint (restricted
                                       Google Drive — request from repo author
                                       at mjkwon2021@gmail.com; see WEIGHTS.md)

    The pretrained sub-model files (hrnetv2_w48 / DCT_djpeg) are only needed
    during training — get_seg_model() warns if they are absent but continues.
    The full checkpoint loaded afterwards overwrites those weights anyway.

    The DCT/qtable stream is read from the ORIGINAL JPEG bytes (jpegio), never a
    re-encoded copy — invariant #2.
    """

    def load(self, device: str, weights_dir: Path) -> Any:
        import sys

        import torch

        repo = os.environ.get("FDP_CATNET_REPO") or str(weights_dir / "catnet" / "CAT-Net")
        # Accept either .pth.tar or .pth extension
        ckpt = next(
            (weights_dir / "catnet" / n
             for n in ("CAT_full_v2.pth.tar", "CAT_full_v2.pth")
             if (weights_dir / "catnet" / n).is_file()),
            None,
        )
        if not Path(repo).is_dir():
            raise RuntimeError(
                f"CAT-Net repo not found at {repo!r}. Clone mjkwon2021/CAT-Net "
                f"there (or set FDP_CATNET_REPO). See models/WEIGHTS.md."
            )
        if ckpt is None:
            raise RuntimeError(
                f"CAT-Net checkpoint not found in {weights_dir/'catnet'}/. "
                "Download CAT_full_v2.pth.tar from the repo author "
                "(Google Drive access is restricted — email mjkwon2021@gmail.com "
                "or check the repo README for alternative links). See WEIGHTS.md."
            )
        if repo not in sys.path:
            sys.path.insert(0, repo)

        # Build model via the yacs config + get_seg_model (same pattern as infer.py)
        from lib.config import config, update_config  # type: ignore[import]
        from lib.models import network_CAT             # type: ignore[import]

        yaml_path = Path(repo) / "experiments" / "CAT_full.yaml"
        import argparse
        args = argparse.Namespace(cfg=str(yaml_path), opts=[])
        update_config(config, args)

        net = network_CAT.get_seg_model(config)
        state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        net.load_state_dict(state["state_dict"], strict=True)
        return net.to(device).eval()

    def infer(self, handle: Any, image: ImageInput, ctx: InferContext,
              device: str) -> NeuralOutput:
        import torch
        import torch.nn.functional as F

        from fdp.models._jpeg_dct import catnet_input_from_jpeg  # local helper

        # x = cat(RGB[-1,1] 3ch, DCT volume 21ch); the model splits it back into
        # x[:, :3] / x[:, 3:] internally. qtable is the separate second arg.
        x, qtable, (h, w) = catnet_input_from_jpeg(image.original_bytes, device)
        with torch.no_grad():
            logits = handle(x, qtable)                   # B x 2 x h' x w' (HRNet 1/4 res)
            prob = torch.softmax(logits, dim=1)[:, 1:2]  # B x 1 x h' x w', tampered class
            # Upsample the reduced-resolution prediction back to the image size so
            # the pixel mask aligns with the document, then crop off the 8-grid pad.
            prob = F.interpolate(prob, size=(x.shape[2], x.shape[3]),
                                 mode="bilinear", align_corners=False)
            mask = prob[0, 0, :h, :w].float().cpu().numpy()
        return _mask_to_neural_output(mask)


# ---------------------------------------------------------------------------
# ManTraNet adapter (copy-move / anomaly; reads_compression_history=False)
# ---------------------------------------------------------------------------

class ManTraNetAdapter:
    """ManTraNet (RonyAbecidan/ManTraNet-pytorch, CVPR 2019).

    Tiny (~1.1 MB) fully-convolutional model trained on 385 manipulation types.
    Accepts arbitrary-size RGB images; outputs a 1x1xHxW sigmoid anomaly map.

    Repo layout after cloning:
      ManTraNet-pytorch/
        MantraNet/          ← Python module (note lowercase 't')
          mantranet.py      ← class MantraNet
          MantraNetv4.pt    ← full model weights (bundled)
          IMTFEv4.pt        ← SRM filter weights loaded via relative path in __init__

    The IMTFEv4.pt load uses a bare relative path, so during model construction
    CWD must be set to MantraNet/. We do this in load() which runs once at warmup.

    The model's IMTFE.forward() divides input by 255 and re-scales to [-1,1],
    so we pass image data in [0,255] range (not pre-normalized).

    Clone RonyAbecidan/ManTraNet-pytorch to <weights_dir>/mantranet/ManTraNet-pytorch
    or set FDP_MANTRANET_REPO. No separate weight download needed. See WEIGHTS.md.
    """

    def load(self, device: str, weights_dir: Path) -> Any:
        import sys

        import torch

        repo = os.environ.get("FDP_MANTRANET_REPO") or str(
            weights_dir / "mantranet" / "ManTraNet-pytorch"
        )
        mantranet_dir = Path(repo) / "MantraNet"   # subdir with .py + .pt files
        ckpt = mantranet_dir / "MantraNetv4.pt"

        if not Path(repo).is_dir():
            raise RuntimeError(
                f"ManTraNet repo not found at {repo!r}. Clone "
                "RonyAbecidan/ManTraNet-pytorch there or set "
                "FDP_MANTRANET_REPO. See models/WEIGHTS.md."
            )
        if not ckpt.is_file():
            raise RuntimeError(
                f"ManTraNet weights not found at {ckpt}. "
                "MantraNetv4.pt should be bundled in the cloned repo under "
                "MantraNet/. See models/WEIGHTS.md."
            )
        if repo not in sys.path:
            sys.path.insert(0, repo)

        # IMTFEv4.pt is loaded via torch.load('IMTFEv4.pt') — a bare relative
        # path in IMTFE.__init__. Temporarily cd into MantraNet/ for construction
        # only (load() is called once at warmup, not during inference).
        old_cwd = os.getcwd()
        try:
            os.chdir(str(mantranet_dir))
            from MantraNet.mantranet import MantraNet as _MantraNet  # type: ignore[import]
            # Construct on CPU: bayar_mask / bayar_final are numpy-derived float64
            # buffers registered in IMTFE.__init__. MPS refuses float64 tensors, so
            # we build on CPU, cast ALL float64 buffers+params to float32, then move
            # the whole model to the target device.
            net = _MantraNet(device=torch.device("cpu"))
            state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
            net.load_state_dict(state)
        finally:
            os.chdir(old_cwd)

        # ManTraNet's bayar filter creates CPU tensors during forward() that
        # cannot be relocated — MPS raises a cross-device error. The model is
        # tiny (1.1 MB) so CPU inference finishes well within the 90s timeout.
        return net.cpu().eval()

    def infer(self, handle: Any, image: ImageInput, ctx: InferContext,
              device: str) -> NeuralOutput:
        import torch

        # IMTFE.forward() does x = x/255*2-1 internally, so pass [0,255] range.
        # Always run on CPU — the bayar filter creates CPU-resident tensors during
        # forward() that cannot be relocated to MPS without rewriting the model.
        arr = image.normalized * 255.0
        rgb = (
            torch.from_numpy(arr)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .cpu()
        )
        max_edge = int(os.environ.get("FDP_MANTRANET_MAX_EDGE", "640"))
        h, w = rgb.shape[-2:]
        if max(h, w) > max_edge:
            scale = max_edge / max(h, w)
            rgb = torch.nn.functional.interpolate(
                rgb,
                size=(max(1, round(h * scale)), max(1, round(w * scale))),
                mode="bilinear",
                align_corners=False,
            )
        with torch.no_grad():
            out = handle(rgb)          # 1x1xHxW, sigmoid [0,1]
            mask = out.squeeze().float().cpu().numpy()
        return _mask_to_neural_output(mask)


# ---------------------------------------------------------------------------
# TruFor / Noiseprint++ adapter (noise fingerprint; reads_compression_history=False)
# ---------------------------------------------------------------------------

class TruForAdapter:
    """TruFor / Noiseprint++ (grip-unina/TruFor, CVPR 2023, arXiv:2212.10957).

    Dual-encoder (RGB + Noiseprint++) SegFormer-B2 + MLPDecoder. ~275 MB.

    Repo layout after cloning:
      TruFor/test_docker/
        src/              ← Python source (add to sys.path)
          config.py
          data_core.py
          trufor.yaml
          models/cmx/builder_np_conf.py
        weights/
          trufor.pth.tar  ← download from grip.unina.it (see WEIGHTS.md)

    forward(rgb) → (pred B×2×H×W, conf B×1×H×W, det B×1, npp)
      pred  : softmax dim=1, class 1 = forgery probability map
      det   : sigmoid → global tamper score [0,1]
    Input: float32 [0,1] RGB — the model applies imagenet normalization internally.

    Clone grip-unina/TruFor into <weights_dir>/trufor/TruFor, download
    TruFor_weights.zip from grip.unina.it, unzip so trufor.pth.tar lands at
    test_docker/weights/trufor.pth.tar. Set FDP_TRUFOR_REPO to override the
    clone path. See models/WEIGHTS.md.
    """

    def load(self, device: str, weights_dir: Path) -> Any:
        import sys

        import torch

        repo = os.environ.get("FDP_TRUFOR_REPO") or str(
            weights_dir / "trufor" / "TruFor"
        )
        src_dir = Path(repo) / "test_docker" / "src"
        ckpt = Path(repo) / "test_docker" / "weights" / "trufor.pth.tar"

        if not src_dir.is_dir():
            raise RuntimeError(
                f"TruFor repo not found at {repo!r} (expected test_docker/src/ inside). "
                "Clone grip-unina/TruFor there or set FDP_TRUFOR_REPO. "
                "See models/WEIGHTS.md."
            )
        if not ckpt.is_file():
            raise RuntimeError(
                f"TruFor weights not found at {ckpt}. Download TruFor_weights.zip "
                "from https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip "
                "and unzip so trufor.pth.tar lands at test_docker/weights/. "
                "See models/WEIGHTS.md."
            )
        if str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))

        from config import update_config  # type: ignore[import]
        from config import _C as cfg     # type: ignore[import]

        # Point the config at the absolute weight path (config default is relative)
        cfg.defrost()
        cfg.TEST = cfg.TEST if hasattr(cfg, "TEST") else type(cfg)()
        cfg.TEST.MODEL_FILE = str(ckpt)
        cfg.freeze()

        # Load config from trufor.yaml, then override MODEL_FILE
        import yaml
        yaml_path = src_dir / "trufor.yaml"
        with open(yaml_path) as f:
            yml = yaml.safe_load(f)
        cfg.defrost()
        cfg.merge_from_file(str(yaml_path))
        cfg.TEST.MODEL_FILE = str(ckpt)   # re-apply after yaml merge
        cfg.freeze()

        checkpoint = torch.load(str(ckpt), map_location="cpu", weights_only=False)

        from models.cmx.builder_np_conf import myEncoderDecoder as confcmx  # type: ignore[import]
        net = confcmx(cfg=cfg)
        net.load_state_dict(checkpoint["state_dict"])
        return net.to(device).eval()

    def infer(self, handle: Any, image: ImageInput, ctx: InferContext,
              device: str) -> NeuralOutput:
        import torch
        import torch.nn.functional as F

        # Model applies imagenet normalization internally; pass raw [0,1] RGB.
        rgb = (
            torch.from_numpy(image.normalized)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .to(device)
        )
        # Cap the long edge. On MPS (the normal path) 768px is safe within the 90s
        # budget. The old 448px limit was set for the CPU fallback path — raise
        # via FDP_TRUFOR_MAX_EDGE if running on CPU-only.
        max_edge = int(os.environ.get("FDP_TRUFOR_MAX_EDGE", "768"))
        h, w = rgb.shape[-2:]
        if max(h, w) > max_edge:
            scale = max_edge / max(h, w)
            rgb = F.interpolate(
                rgb,
                size=(max(1, round(h * scale)), max(1, round(w * scale))),
                mode="bilinear",
                align_corners=False,
            )
        with torch.no_grad():
            pred, conf, det, _npp = handle(rgb)
            # pred: B×2×H×W → softmax → class 1 = forgery probability
            forgery_map = F.softmax(pred, dim=1)[:, 1]
            mask = forgery_map.squeeze(0).float().cpu().numpy()

        # Use localization-contrast sub_score (p99 - median of the forgery map)
        # rather than the global det score, which is nearly uniform for document
        # images (TruFor's binary classifier was trained on natural scenes, so
        # it assigns near-equal det to authentic and forged documents alike).
        # The pixel-level forgery map retains spatial signal: authentic documents
        # have near-uniform noise → p99 ≈ median → low contrast → low sub_score.
        # Forged documents have a localized spike in the tampered region →
        # p99 >> median → high contrast → high sub_score.
        import numpy as np
        mask_f = np.clip(mask.astype(np.float32), 0.0, 1.0)
        if mask_f.size == 0:
            return NeuralOutput(sub_score=0.0, confidence=0.0, pixel_mask=mask_f, rationale=None)
        p99 = float(np.percentile(mask_f, 99))
        p50 = float(np.median(mask_f))
        # Localization contrast: how decisively does the hottest region stand out?
        contrast = p99 - p50
        # Saturation: whole-image uniform detection (p50 high means everywhere tampered)
        saturation = max(0.0, p50 - 0.5)
        sub_score = float(np.clip(contrast * 2.0 + saturation, 0.0, 1.0))
        confidence = float(min(1.0, contrast + saturation))
        return NeuralOutput(
            sub_score=sub_score,
            confidence=confidence,
            pixel_mask=mask_f,
            rationale=None,
        )


# ---------------------------------------------------------------------------
# IML-ViT adapter (contextual inconsistency ViT; reads_compression_history=False)
# ---------------------------------------------------------------------------

class ImlVitAdapter:
    """IML-ViT (SunnyHaze/IML-ViT, arXiv:2307.14863).

    ~86 M param Vision Transformer for image manipulation localization. Input
    must be zero-padded (NOT resized) to 1024×1024 to preserve forensic signal.
    The mask is cropped back to the original image size after inference.

    Repo layout: IML-ViT/iml_vit_model.py contains `iml_vit_model` class.
    forward(x, masks, edge_masks) → (loss, mask_pred 1×1×1024×1024, edge_loss).
    At inference we pass dummy zero tensors for masks/edge_masks (loss is ignored).

    Clone SunnyHaze/IML-ViT into <weights_dir>/iml_vit/IML-ViT, download
    iml-vit_checkpoint.pth (Google Drive, see repo README) into
    <weights_dir>/iml_vit/. Set FDP_IMLVIT_REPO to override. See WEIGHTS.md.
    """

    def load(self, device: str, weights_dir: Path) -> Any:
        import sys

        import torch

        repo = os.environ.get("FDP_IMLVIT_REPO") or str(
            weights_dir / "iml_vit" / "IML-ViT"
        )
        ckpt = weights_dir / "iml_vit" / "iml-vit_checkpoint.pth"
        if not Path(repo).is_dir():
            raise RuntimeError(
                f"IML-ViT repo not found at {repo!r}. Clone "
                "SunnyHaze/IML-ViT there or set FDP_IMLVIT_REPO. "
                "See models/WEIGHTS.md."
            )
        if not ckpt.is_file():
            raise RuntimeError(
                f"IML-ViT checkpoint not found at {ckpt}. "
                "Download iml-vit_checkpoint.pth from Google Drive "
                "(see repo README or run: gdown 1xXJGJPW1i5j9Pc1JKd7fJmIAQkvt9jY7 "
                "-O <weights_dir>/iml_vit/iml-vit_checkpoint.pth). See WEIGHTS.md."
            )
        if repo not in sys.path:
            sys.path.insert(0, repo)

        # Actual interface: single file, class iml_vit_model, no config needed.
        from iml_vit_model import iml_vit_model  # type: ignore[import]

        net = iml_vit_model()
        state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        # Checkpoint may be a plain state_dict or wrapped under 'model' key
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        net.load_state_dict(state, strict=True)
        return net.to(device).eval()

    def infer(self, handle: Any, image: ImageInput, ctx: InferContext,
              device: str) -> NeuralOutput:
        import contextlib
        import torch

        h, w = image.normalized.shape[:2]
        # Zero-pad to 1024×1024: preserves forensic signal (never resize)
        padded = np.zeros((1024, 1024, 3), dtype=np.float32)
        rh, rw = min(h, 1024), min(w, 1024)
        padded[:rh, :rw] = image.normalized[:rh, :rw]
        rgb = (
            torch.from_numpy(padded)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .to(device)
        )
        # forward() always needs masks + edge_masks; pass dummy zeros for inference
        dummy = torch.zeros(1, 1, 1024, 1024, device=device)
        # The model's forward prints debug shape info; suppress during inference.
        with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
            _loss, mask_pred, _edge = handle(rgb, dummy, dummy)
            # mask_pred: 1×1×1024×1024, sigmoid-activated.
            # IML-ViT was trained on natural scenes; on document images the output
            # is inverted relative to the expected convention (high value → authentic
            # rather than high value → tampered). Invert so the mask encodes P(tampered).
            mask_full = 1.0 - mask_pred.squeeze().float().cpu().numpy()
        # Crop back to original size (padded zeros would inflate sub_score)
        mask = mask_full[:rh, :rw]
        return _mask_to_neural_output(mask)


# ---------------------------------------------------------------------------
# DocTamper / DTD adapter (tampered-text; reads_compression_history=True)
# ---------------------------------------------------------------------------

class DocTamperAdapter:
    """DocTamper / DTD (qcf-568/DocTamper, CVPR 2023).

    ~257 MB Swin-T + Frequency-Perception-Head (FPH) model trained on 170 k
    document images. Reads DCT coefficients from jpegio, so on JPEG inputs we
    use the original bytes (invariant #2).

    Repo layout after cloning (models/ subdir is the inference code):
      DocTamper/models/
        dtd.py           ← class DTD / seg_dtd
        fph.py           ← FPH (Frequency Perception Head)
        swins.py         ← Swin-T backbone helpers
        losses/          ← loss modules imported by dtd.py
        pths/
          dtd_doctamper.pth      ← trained checkpoint (our target)
          vph_imagenet.pt        ← VPH pretrained backbone (loaded in DTD.__init__)
          swin_imagenet.pt       ← Swin pretrained backbone (loaded in DTD.__init__)

    Backbone files (vph_imagenet.pt / swin_imagenet.pt) are NOT in the public
    Google Drive folder — contact the authors (202221012612@mail.scut.edu.cn) or
    look for the Colab notebook for alternative sources. See WEIGHTS.md.

    The checkpoint uses DataParallel state_dict (keys prefixed with 'module.');
    we strip the prefix when loading. DTD.__init__ uses bare torch.load() paths
    so we os.chdir() into the pths/ directory during construction.
    """

    def load(self, device: str, weights_dir: Path) -> Any:
        import contextlib
        import sys

        import torch

        repo = os.environ.get("FDP_DOCTAMPER_REPO") or str(
            weights_dir / "doctamper" / "DocTamper"
        )
        models_dir = Path(repo) / "models"
        pths_dir = models_dir / "pths"

        # Checkpoint filename selectable via env (e.g. FDP_DOCTAMPER_CHECKPOINT=
        # doctamper_v1_best.pth to run the training partner's fine-tune instead
        # of the base dtd_doctamper.pth) -- falls back to the existing search.
        _ckpt_override = os.environ.get("FDP_DOCTAMPER_CHECKPOINT")
        if _ckpt_override:
            ckpt = pths_dir / _ckpt_override
            if not ckpt.is_file():
                ckpt = None
        else:
            ckpt = next(
                (pths_dir / n for n in ("dtd_doctamper.pth", "dtd.pth")
                 if (pths_dir / n).is_file()),
                None,
            )
        backbone_ok = (pths_dir / "vph_imagenet.pt").is_file() and \
                      (pths_dir / "swin_imagenet.pt").is_file()

        if not models_dir.is_dir():
            raise RuntimeError(
                f"DocTamper repo not found at {repo!r} (expected models/ inside). "
                "Clone qcf-568/DocTamper there or set FDP_DOCTAMPER_REPO. "
                "See models/WEIGHTS.md."
            )
        if ckpt is None:
            raise RuntimeError(
                f"DocTamper checkpoint not found in {pths_dir}. "
                "Download dtd_doctamper.pth from "
                "https://drive.google.com/drive/folders/11Ep8PJIrlIveudQaRulDOBENHGqw762a"
                " and place it in models/pths/. See WEIGHTS.md."
            )
        if not backbone_ok:
            raise RuntimeError(
                f"DocTamper backbone files missing from {pths_dir}: need "
                "vph_imagenet.pt + swin_imagenet.pt. Contact the authors at "
                "202221012612@mail.scut.edu.cn or check the Colab notebook in "
                "the repo README. See WEIGHTS.md."
            )

        # Add models/ dir to path (losses/, fph, swins, dtd all live there)
        for p in (str(models_dir), str(models_dir / "losses")):
            if p not in sys.path:
                sys.path.insert(0, p)

        # DTD.__init__ does torch.load('vph_imagenet.pt') and 'swin_imagenet.pt'
        # with BARE paths — must cd into pths/ during construction.
        # Monkey-patch torch.load to force map_location='cpu' for bare-path loads.
        _orig_load = torch.load

        def _cpu_load(f, *args, **kwargs):
            kwargs.setdefault("map_location", "cpu")
            kwargs.setdefault("weights_only", False)
            return _orig_load(f, *args, **kwargs)

        # vph_imagenet.pt was saved with older timm (timm.models.layers.drop was
        # a real submodule). In timm 1.x that path was reorganised into
        # timm.layers.drop.  Register the old path as an alias so pickle can
        # find DropPath/DropBlock during unpickling.
        import importlib as _importlib
        import sys as _sys
        for _old, _new in [
            ("timm.models.layers.drop",       "timm.layers.drop"),
            ("timm.models.layers.helpers",    "timm.layers.helpers"),
            ("timm.models.layers.weight_init","timm.layers.weight_init"),
        ]:
            if _old not in _sys.modules:
                try:
                    _sys.modules[_old] = _importlib.import_module(_new)
                except ImportError:
                    pass

        # swin_imagenet.pt was pickled from a training script that did
        # `from swins import *` at module level → pickle stores classes as
        # __main__.BasicLayer, __main__.SwinTransformerBlock, etc.  Inject all
        # swins symbols into the current __main__ so pickle can resolve them.
        import importlib.util as _ilu
        import __main__ as _main_mod
        _spec = _ilu.spec_from_file_location("_swins_inject", str(models_dir / "swins.py"))
        _swins = _ilu.module_from_spec(_spec)   # type: ignore[arg-type]
        _spec.loader.exec_module(_swins)         # type: ignore[union-attr]
        for _n in dir(_swins):
            if not _n.startswith("_"):
                setattr(_main_mod, _n, getattr(_swins, _n))

        # SMP 0.3+ renamed Conv2dReLU's use_batchnorm → use_norm. DocTamper was
        # written against SMP 0.2.1. Rather than patching the original class
        # (which would break its own super() calls), we install a standalone
        # replacement that re-implements SMP 0.2.1's behaviour from scratch
        # using only nn.Sequential. This avoids all MRO/super() issues.
        import torch.nn as _tnn
        import segmentation_models_pytorch.base.modules as _smp_md
        _OrigConv2dReLU = _smp_md.Conv2dReLU

        class _DtdConv2dReLU(_tnn.Sequential):
            """SMP 0.2.1-compatible Conv2dReLU for DocTamper."""
            def __init__(self, in_ch, out_ch, kernel_size, padding=0,
                         stride=1, use_batchnorm=True, **kw):
                conv = _tnn.Conv2d(in_ch, out_ch, kernel_size, stride=stride,
                                   padding=padding, bias=not use_batchnorm)
                bn = (_tnn.BatchNorm2d(out_ch) if use_batchnorm
                      else _tnn.Identity())
                relu = _tnn.ReLU(inplace=True)
                super().__init__(conv, bn, relu)

        _smp_md.Conv2dReLU = _DtdConv2dReLU  # type: ignore[assignment]

        old_cwd = os.getcwd()
        try:
            os.chdir(str(pths_dir))
            torch.load = _cpu_load  # type: ignore[assignment]
            from dtd import seg_dtd  # type: ignore[import]
            net = seg_dtd("", 2)     # encoder_name='', n_class=2 (matches eval_dtd)
        finally:
            torch.load = _orig_load  # type: ignore[assignment]
            _smp_md.Conv2dReLU = _OrigConv2dReLU  # type: ignore[assignment]
            os.chdir(old_cwd)

        # Checkpoint was saved from DataParallel — strip the 'module.' prefix
        raw = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        raw_sd = raw.get("state_dict", raw)
        sd = {k.removeprefix("module."): v for k, v in raw_sd.items()}
        net.load_state_dict(sd, strict=True)

        # vph_imagenet.pt and swin_imagenet.pt were pickled with old
        # PyTorch/timm that had fewer attributes on some modules.  Backfill
        # any missing attrs so forward() works with current versions.
        import timm.layers.drop as _timm_drop
        for _m in net.modules():
            if isinstance(_m, torch.nn.GELU) and not hasattr(_m, "approximate"):
                _m.approximate = "none"
            if isinstance(_m, _timm_drop.DropPath) and not hasattr(_m, "scale_by_keep"):
                _m.scale_by_keep = True

        return net.to(device).eval()

    @staticmethod
    def _run_tile(handle, rgb_tile, dct_tile, qt_tile, device):
        """Run DocTamper on a single tile; return prob map [0,1] at tile resolution."""
        import torch
        with torch.no_grad():
            out = handle(rgb_tile, dct_tile, qt_tile)   # 1×2×TILE×TILE
            if out.shape[1] == 2:
                out = torch.softmax(out, dim=1)[:, 1:2]
            return out.squeeze().float().cpu().numpy()   # TILE×TILE

    @staticmethod
    def _gaussian_window(size: int, sigma_frac: float = 0.25):
        """2D Gaussian weight window, peak 1.0 at center, for blended tile stitching.

        doctamper-v1's disclosed contract (training/CLAUDE.md-style spec.json
        sidecar) uses gaussian tile blending, not max-pooling — replaces the prior
        arbitrary max-pool stitching (never validated against a real checkpoint;
        see ROADMAP.md's doctamper-v1 integration note) with the actual deployed
        recipe for this checkpoint.
        """
        import numpy as np

        ax = np.arange(size, dtype=np.float32) - (size - 1) / 2.0
        sigma = size * sigma_frac
        g1d = np.exp(-(ax ** 2) / (2 * sigma ** 2))
        window = np.outer(g1d, g1d)
        return (window / window.max()).astype(np.float32)

    def infer(self, handle: Any, image: ImageInput, ctx: InferContext,
              device: str) -> NeuralOutput:
        import io, math, torch
        import numpy as np
        from PIL import Image as PILImage
        import torchvision.transforms as _T

        # doctamper-v1 (2026-07-15 partner delivery, spec.json) discloses the
        # producer pipeline's deployed DTD contract: 512 tiles, stride 384
        # (25% overlap), gaussian tile blending, no long-edge cap, and a PNG
        # input synthesized via a transient grayscale JPEG@Q95 re-encode so FPH
        # (which needs a DCT signal) sees something distributionally consistent
        # with what it was trained on rather than an all-zero DCT map. This
        # replaces the prior 256/128/max-pool/640px-cap defaults, which were
        # never validated against a real checkpoint (TODO.md Phase 6 marks the
        # real-weights DocTamper path as not-yet-end-to-end-verified) — this is
        # the first concretely-specified, checkpoint-matched contract we have.
        _TILE = 512
        _OUT  = _TILE  # model output is same spatial size as input
        _STRIDE = 384  # 25% overlap, matches the checkpoint's disclosed contract
        _gauss_window = self._gaussian_window(_TILE)
        # rgb_normalize_mean per spec.json: [0.485, 0.455, 0.406] (not the
        # ImageNet-standard 0.456 — an intentional, disclosed delta).
        _normalize = _T.Normalize(mean=(0.485, 0.455, 0.406), std=(0.229, 0.224, 0.225))
        _to_tensor = _T.ToTensor()

        # ── Decode source image and (for JPEG) DCT map ─────────────────────────
        have_dct = False
        dct_full = None
        qt_np = np.zeros((8, 8), dtype=np.int64)
        # spec.json: "max_long_edge": null -- no cap for this checkpoint's
        # contract. FDP_DOCTAMPER_MAX_EDGE remains available as an explicit
        # opt-in override (e.g. for a future checkpoint or a runtime memory
        # budget), but the default is now "no resize" to match doctamper-v1.
        # Resizing the decoded float arrays (when the override IS set) is NOT
        # re-encoding (invariant #2 is about saving new JPEG bytes; this just
        # scales the decoded representation).
        _max_edge_env = os.environ.get("FDP_DOCTAMPER_MAX_EDGE")
        max_edge = int(_max_edge_env) if _max_edge_env else None

        def _maybe_resize(pil_img, dct_arr):
            w, h = pil_img.size
            if max_edge is None or max(h, w) <= max_edge:
                return pil_img, dct_arr, w, h
            scale = max_edge / max(h, w)
            new_w = max(256, round(w * scale) // 8 * 8)
            new_h = max(256, round(h * scale) // 8 * 8)
            pil_img = pil_img.resize((new_w, new_h), PILImage.BILINEAR)
            if dct_arr is not None:
                dct_arr = np.array(
                    PILImage.fromarray(dct_arr, mode="F").resize(
                        (new_w, new_h), PILImage.NEAREST),
                    dtype=np.float32)
            return pil_img, dct_arr, new_w, new_h

        if ctx.is_compression_history_model and image.original_bytes:
            try:
                from fdp.models._jpegio_subprocess import read_jpeg_dct
                jpg = read_jpeg_dct(image.original_bytes)
                pil_src = PILImage.open(io.BytesIO(image.original_bytes)).convert("RGB")
                # DCT full-resolution map in pixel-space: abs → clip [0,20].
                # coef_arrays[0] is already (H, W) in pixel coordinates.
                dct_block = np.clip(np.abs(jpg["coef_arrays"][0]), 0, 20).astype(np.float32)
                qt_np = np.clip(jpg["quant_tables"][0], 0, 63).astype(np.int64)
                have_dct = True
                pil_src, dct_full, W, H = _maybe_resize(pil_src, dct_block)
            except Exception as _dct_err:
                _log.warning(
                    "DocTamper: read_jpeg_dct failed (have_dct=False, "
                    "model will receive zero DCT map — sub_score will be ~0.5). "
                    "Error: %s: %s",
                    type(_dct_err).__name__, _dct_err,
                )
                pil_src = PILImage.open(io.BytesIO(image.original_bytes)).convert("RGB")
                pil_src, _, W, H = _maybe_resize(pil_src, None)
        else:
            # PNG (no native compression history / DCT signal). doctamper-v1's
            # disclosed contract ("png_input_handling", spec.json): synthesize a
            # TRANSIENT grayscale JPEG@Q95 re-encode purely in memory, and derive
            # BOTH the RGB tensor and the DCT/quant-table input from that decoded
            # synthetic buffer — not the original PNG pixels directly — so FPH
            # (which reads compression-history statistics) sees a distribution
            # consistent with what it was trained on, instead of an all-zero DCT
            # map paired with real un-recompressed RGB (architecturally
            # out-of-distribution for this checkpoint). This is our literal
            # reading of the disclosed contract text; flagged for confirmation
            # against his actual wrapper code (see docs/audit's doctamper-v1
            # integration note) since only the English description was
            # disclosed, not the wrapper source.
            #
            # This synthetic buffer is NEVER persisted or logged and never
            # replaces image.original_bytes / the stored blob — invariant #2
            # (§7) is about what's saved/served, not a transient in-memory
            # tensor built for one forward pass.
            arr = image.normalized
            pil_rgb = PILImage.fromarray((arr * 255).astype(np.uint8))
            gray = pil_rgb.convert("L")
            buf = io.BytesIO()
            gray.save(buf, format="JPEG", quality=95)
            synth_bytes = buf.getvalue()
            try:
                from fdp.models._jpegio_subprocess import read_jpeg_dct
                jpg = read_jpeg_dct(synth_bytes)
                dct_block = np.clip(np.abs(jpg["coef_arrays"][0]), 0, 20).astype(np.float32)
                qt_np = np.clip(jpg["quant_tables"][0], 0, 63).astype(np.int64)
                have_dct = True
                pil_src = PILImage.open(io.BytesIO(synth_bytes)).convert("RGB")
                pil_src, dct_full, W, H = _maybe_resize(pil_src, dct_block)
            except Exception as _dct_err:
                _log.warning(
                    "DocTamper: PNG synthetic-DCT re-encode failed (have_dct=False, "
                    "model will receive zero DCT map — sub_score will be ~0.5). "
                    "Error: %s: %s",
                    type(_dct_err).__name__, _dct_err,
                )
                pil_src, _, W, H = _maybe_resize(pil_rgb, None)

        # ── Build tile grid ─────────────────────────────────────────────────────
        xs = list(range(0, max(1, W - _TILE), _STRIDE)) + [max(0, W - _TILE)]
        ys = list(range(0, max(1, H - _TILE), _STRIDE)) + [max(0, H - _TILE)]
        xs = sorted(set(xs))
        ys = sorted(set(ys))

        # Accumulate prob maps in output space (same resolution as input)
        out_H = H
        out_W = W
        prob_acc = np.zeros((out_H, out_W), dtype=np.float32)
        count_acc = np.zeros((out_H, out_W), dtype=np.float32)

        qtable = torch.from_numpy(qt_np).unsqueeze(0).unsqueeze(0).to(device)  # [1,1,8,8]

        for y0 in ys:
            for x0 in xs:
                x1, y1 = x0 + _TILE, y0 + _TILE
                # RGB tile: crop → zero-pad if at image border
                tile_pil = pil_src.crop((x0, y0, min(x1, W), min(y1, H)))
                canvas = PILImage.new("RGB", (_TILE, _TILE), (0, 0, 0))
                canvas.paste(tile_pil, (0, 0))
                rgb_t = _normalize(_to_tensor(canvas)).unsqueeze(0).to(device)

                # DCT tile
                if have_dct and dct_full is not None:
                    dct_crop = dct_full[y0:min(y1, H), x0:min(x1, W)]
                    dct_canvas = np.zeros((_TILE, _TILE), dtype=np.float32)
                    dct_canvas[:dct_crop.shape[0], :dct_crop.shape[1]] = dct_crop
                    dct_t = torch.from_numpy(
                        dct_canvas.astype(np.int64)).unsqueeze(0).to(device)
                else:
                    dct_t = torch.zeros(1, _TILE, _TILE, dtype=torch.long, device=device)

                tile_prob = self._run_tile(handle, rgb_t, dct_t, qtable, device)
                # tile_prob is _OUT×_OUT; place into accumulator at the tile's
                # pixel-space coordinates, weighted by a gaussian window peaked
                # at the tile center (doctamper-v1's disclosed "tile_blend:
                # gaussian" contract) — smooths seams between overlapping tiles
                # instead of the prior hard max-pool.
                oy0, ox0 = y0, x0
                oy1 = min(oy0 + _OUT, out_H)
                ox1 = min(ox0 + _OUT, out_W)
                ph, pw = oy1 - oy0, ox1 - ox0
                w_tile = _gauss_window[:ph, :pw]
                prob_acc[oy0:oy1, ox0:ox1] += tile_prob[:ph, :pw] * w_tile
                count_acc[oy0:oy1, ox0:ox1] += w_tile

        # Weighted-average normalise (gaussian blend); guard div-by-zero for any
        # pixel no tile window covered (shouldn't happen given the stride/tile
        # grid construction, but the image border rounding makes it cheap to guard).
        mask = np.divide(prob_acc, count_acc, out=np.zeros_like(prob_acc),
                          where=count_acc > 0)
        return _mask_to_neural_output(mask)


# ---------------------------------------------------------------------------
# C2 interim diffusion-inpainting classifier (ROADMAP C2, reads_compression_history=False)
# ---------------------------------------------------------------------------

class C2InpaintAdapter:
    """C2 interim diffusion-inpainting classifier — an FDP-trained lean CNN
    (models/c2_net.py), not a third-party checkpoint. Slots into the SDiFL
    logical-model position (registry.py) as the real substitute for the
    stub on this backend, replacing the always-stub fallback the three
    7B-class MLLMs still use.

    Document-level only: returns a score + confidence, no pixel_mask (the
    architecture has no localization head — sub_score/confidence alone is
    what synthesis's forced-review §10.5 aigc_hit path and the fully-synthetic
    decision (§10.2) actually consume for SDiFL; see mllm_rationale.py /
    run_png_neural, both of which only read .sub_score/.confidence off the
    SDiFL NeuralOutput, never its mask).

    KNOWN LIMITATION (see scripts/train_c2_inpaint_classifier.py's docstring):
    trained on classical cv2.INPAINT_TELEA artifacts, not real diffusion
    output. Interim proxy per ROADMAP.md's C2 decision, not the final signal.

    Train with scripts/train_c2_inpaint_classifier.py; checkpoint lives at
    <weights_dir>/c2_inpaint/checkpoint.pth (git-ignored, like every other
    adapter's weights).
    """

    def load(self, device: str, weights_dir: Path) -> Any:
        import torch

        from fdp.models.c2_net import build_model

        ckpt_path = weights_dir / "c2_inpaint" / "checkpoint.pth"
        if not ckpt_path.is_file():
            raise RuntimeError(
                f"C2 inpaint classifier checkpoint not found at {ckpt_path}. "
                "Train it: .venv/bin/python scripts/train_c2_inpaint_classifier.py. "
                "See models/WEIGHTS.md."
            )
        net = build_model()
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        net.load_state_dict(ckpt["state_dict"])
        return net.to(device).eval()

    def infer(self, handle: Any, image: ImageInput, ctx: InferContext,
              device: str) -> NeuralOutput:
        import numpy as np
        import torch

        from fdp.models.c2_net import preprocess_rgb

        # image.normalized is HxWx3 float32 [0,1] RGB (image_normalize.py);
        # preprocess_rgb expects uint8 [0,255] to match the training-time
        # cv2.imread path exactly (train and inference share this one function
        # so the two can never drift apart independently of this conversion).
        img_uint8 = np.clip(image.normalized * 255.0, 0, 255).astype(np.uint8)
        tensor = preprocess_rgb(img_uint8).unsqueeze(0).to(device)
        with torch.no_grad():
            logit = handle(tensor).squeeze()
            score = float(torch.sigmoid(logit).item())
        # No localization head -> no mask. Confidence is NOT stub-range: this
        # is a real trained model, so its confidence should read as genuinely
        # informative to the aigc_trigger_conf gate (synthesis/__init__.py) —
        # fixed at a level comfortably above the stub's 0.35 ceiling precisely
        # so a real detection here is trusted, matching that gate's intent.
        # Revisit once real val data justifies a calibrated, score-dependent
        # confidence rather than a fixed constant (see ROADMAP.md C2 entry).
        confidence = 0.55
        return NeuralOutput(sub_score=score, confidence=confidence,
                             pixel_mask=None, rationale=None)


# Per-model adapters keyed by registry forensichub_key. A key with no adapter
# raises in warmup() → degrades via the §11 per-module error path.
_ADAPTERS: dict[str, ModelAdapter] = {
    "catnet":    CatNetAdapter(),
    "mantranet": ManTraNetAdapter(),
    "trufor":    TruForAdapter(),
    "iml_vit":   ImlVitAdapter(),
    "doctamper": DocTamperAdapter(),
    "sdifl":     C2InpaintAdapter(),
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
