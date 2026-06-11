"""
Image normalization for neural model input (ARCHITECTURE.md §7).

HARD INVARIANT — never violate (CLAUDE.md §2):
  original_bytes is NEVER re-encoded. Compression-history models (CAT-Net,
  DocTamper-on-JPEG) receive image_input.original_bytes directly; they must
  NOT be given output from this function. Re-saving destroys the
  double-quantization signal that those models rely on.

Usage pattern in pipelines:
  normalized_input = normalize(raw_input)        # for most neural models
  # but for compression-history models:
  model.infer(raw_input, ctx)                    # pass the original, never normalized
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from fdp.models.base import ImageInput

# Logical model names that read JPEG compression history.
# Pipelines must check model.reads_compression_history and skip normalize() for these.
COMPRESSION_HISTORY_MODELS: frozenset[str] = frozenset({"CAT-Net", "DocTamper"})


def normalize(
    image_input: ImageInput,
    target_size: tuple[int, int] | None = None,
) -> ImageInput:
    """Decode image bytes into a normalized RGB float32 tensor.

    Returns a NEW ImageInput where:
    - original_bytes  — the SAME OBJECT as input (identity, not a copy, never re-encoded)
    - normalized      — HxWx3 float32 ndarray in [0, 1], RGB channel order
    - true_format     — unchanged

    Handles all non-standard modes: CMYK, L (grayscale), RGBA, P (palette),
    16-bit, progressive JPEG, unusual subsampling — all converted to RGB.
    For CMYK/16-bit/palette the conversion produces a *separate* array;
    original_bytes remains the unmodified raw file bytes.
    """
    img = Image.open(io.BytesIO(image_input.original_bytes))
    img.load()  # force decode before the BytesIO buffer can be garbage-collected

    if img.mode != "RGB":
        img = img.convert("RGB")

    if target_size is not None:
        img = img.resize(target_size, Image.LANCZOS)

    arr: np.ndarray = np.asarray(img, dtype=np.float32) / 255.0

    # Critical: pass the exact same original_bytes reference — this function
    # only calls Image.open() (decode), never save() (encode), so re-encoding
    # is structurally impossible through this code path.
    return ImageInput(
        original_bytes=image_input.original_bytes,  # same reference, never re-encoded
        normalized=arr,
        true_format=image_input.true_format,
    )
