"""
JPEG RGB + DCT-coefficient extraction for compression-history models (CAT-Net,
DocTamper). Reads from the ORIGINAL JPEG bytes only — invariant #2: never
re-encode before reading the double-quantization signal.

torch / jpegio are imported lazily so the default install stays torch-free.
This preprocessing mirrors CAT-Net's upstream pipeline (RGB stream + clipped
luma DCT volume + quantization table) and is validated on first real run; it is
only reached under FDP_MODEL_BACKEND=mps.
"""

from __future__ import annotations

import io
from typing import Any


def rgb_and_dct_from_jpeg(jpeg_bytes: bytes, device: str) -> tuple[Any, Any, Any]:
    """Return (rgb, dct_volume, qtable) tensors on `device` from JPEG bytes.

    - rgb: 1x3xHxW float in [0,1] (the spatial stream).
    - dct_volume: clipped luma DCT coefficients arranged as CAT-Net expects.
    - qtable: the luma quantization table (1x1x8x8).

    Requires jpegio for lossless DCT access. A missing engine raises a clean
    RuntimeError (caught by the §11 per-module error path), never silently
    re-encoding — which would destroy the signal these models read.
    """
    import numpy as np
    import torch
    from PIL import Image

    try:
        import jpegio  # type: ignore[import]
    except ImportError as exc:  # pragma: no cover - env-dependent
        raise RuntimeError(
            "jpegio is required for CAT-Net/DocTamper DCT extraction "
            "(pip install jpegio). See models/WEIGHTS.md."
        ) from exc

    # Spatial RGB stream straight from the original bytes (decode only, no re-save).
    with Image.open(io.BytesIO(jpeg_bytes)) as im:
        rgb_arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    rgb = torch.from_numpy(rgb_arr).permute(2, 0, 1).unsqueeze(0).to(device)

    # DCT coefficients + qtable from the bitstream. jpegio needs a path-like, so
    # round-trip the ORIGINAL bytes through a temp file unchanged (not re-encoded).
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=True) as tmp:
        tmp.write(jpeg_bytes)
        tmp.flush()
        jpg = jpegio.read(tmp.name)
    coef = np.asarray(jpg.coef_arrays[0], dtype=np.float32)   # luma plane
    qtable_arr = np.asarray(jpg.quant_tables[0], dtype=np.float32)

    # CAT-Net clips coefficients to a fixed range before the DCT stream.
    coef = np.clip(coef, -1024, 1023)
    dct = torch.from_numpy(coef).unsqueeze(0).unsqueeze(0).to(device)
    qtable = torch.from_numpy(qtable_arr).reshape(1, 1, 8, 8).to(device)
    return rgb, dct, qtable
