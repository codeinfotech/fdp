"""
JPEG → CAT-Net input preprocessing. Reads from the ORIGINAL JPEG bytes only —
invariant #2: never re-encode before reading the double-quantization signal.

This mirrors CAT-Net's upstream `AbstractDataset` pipeline for the full model
(`blocks=('RGB', 'DCTvol', 'qtable')`, `DCT_channels=1`): the spatial RGB stream
normalized to [-1, 1], a (T+1)-channel "DCT volume" one-hot over luma coefficient
magnitudes, and the luma quantization table. The model's `forward(x, qtable)`
splits `x` back into `x[:, :3]` (RGB) and `x[:, 3:]` (DCT volume).

We reimplement the preprocessing here (rather than importing the upstream
dataset) because that module imports `torch_dct` at module level and uses the
removed `np.float` alias — both would break on a modern stack. torch / jpegio /
PIL are imported lazily so the default install stays torch-free; this code is
only reached under FDP_MODEL_BACKEND=mps.
"""

from __future__ import annotations

import io
import os
from typing import Any


def catnet_input_from_jpeg(
    jpeg_bytes: bytes, device: str, T: int = 20
) -> tuple[Any, Any, tuple[int, int]]:
    """Return (x, qtable, (h, w)) for CAT-Net from original JPEG bytes.

    - x: 1 x (3 + T+1) x Hc x Wc float tensor on `device`. Channels 0:3 are RGB
      in [-1, 1]; channels 3: are the DCT volume (one-hot over luma coefficient
      magnitudes 0..T). Hc, Wc are the image dims padded up to a multiple of 8.
    - qtable: 1 x 1 x 8 x 8 luma quantization table on `device`.
    - (h, w): the original (unpadded) image height/width, for cropping the mask.

    Requires jpegio for lossless DCT access. A missing engine raises a clean
    RuntimeError (caught by the §11 per-module error path), never silently
    re-encoding — which would destroy the signal this model reads.
    """
    import numpy as np
    import torch
    from PIL import Image

    from fdp.models._jpegio_subprocess import read_jpeg_dct

    # Spatial RGB stream straight from the original bytes (decode only, no re-save).
    with Image.open(io.BytesIO(jpeg_bytes)) as im:
        img_rgb = np.array(im.convert("RGB"))  # H x W x 3, uint8
    h, w = img_rgb.shape[0], img_rgb.shape[1]

    # DCT coefficients + qtable from the bitstream, read in a crash-isolated
    # subprocess (libjpeg's error_exit would otherwise abort this process). A
    # failed/missing read raises JpegioReadError → caught by the §11 per-module
    # error path; we never silently re-encode (invariant #2).
    jpeg = read_jpeg_dct(jpeg_bytes)
    # Luma plane only (DCT_channels=1 → upstream applies no chroma up-sampling).
    coef = jpeg["coef_arrays"][0].astype(np.float32)  # (R, C), multiples of 8
    qtbl_no = jpeg["quant_tbl_no"][0]
    qtable_arr = jpeg["quant_tables"][qtbl_no].astype(np.float32)  # 8 x 8

    # Cap long edge to avoid OOM / timeout on large camera photos. HRNet runs at
    # 1/4 resolution internally, so a 4K image → 756×1008 HRNet output tensor.
    # Downsampling the decoded float arrays is NOT re-encoding (invariant #2 is
    # about saving new JPEG bytes; this is just resizing the decoded representation).
    # The DCT coefficient array is downsampled with nearest-neighbor to preserve
    # block-level quantization value magnitudes (not resample them).
    max_edge = int(os.environ.get("FDP_CATNET_MAX_EDGE", "640"))
    if max(h, w) > max_edge:
        scale = max_edge / max(h, w)
        new_h = max(8, round(h * scale) // 8 * 8)   # keep multiple of 8 for DCT alignment
        new_w = max(8, round(w * scale) // 8 * 8)
        img_rgb = np.array(
            Image.fromarray(img_rgb).resize((new_w, new_h), Image.BILINEAR),
            dtype=np.uint8,
        )
        # Nearest-neighbor downsample of DCT coefficients preserves value magnitudes.
        coef = np.array(
            Image.fromarray(coef, mode="F").resize((new_w, new_h), Image.NEAREST),
            dtype=np.float32,
        )
        h, w = new_h, new_w

    # Smallest 8x8 grid that contains the image (upstream grid_crop, crop_size=None).
    crop_h = -(-h // 8) * 8
    crop_w = -(-w // 8) * 8

    # Pad RGB to crop_size with 127.5 (upstream pad value), then clip to crop_size.
    if h < crop_h or w < crop_w:
        temp = np.full((crop_h, crop_w, 3), 127.5, dtype=np.float32)
        temp[:h, :w, :] = img_rgb
        img_rgb = temp
    img_rgb = img_rgb[:crop_h, :crop_w, :]

    # Align the luma coefficient plane to crop_size: crop then zero-pad.
    dct = np.zeros((crop_h, crop_w), dtype=np.float32)
    rr = min(coef.shape[0], crop_h)
    cc = min(coef.shape[1], crop_w)
    dct[:rr, :cc] = coef[:rr, :cc]

    # RGB → [-1, 1], CHW.
    t_rgb = (torch.tensor(img_rgb.transpose(2, 0, 1), dtype=torch.float) - 127.5) / 127.5

    # DCT volume: T+1 one-hot magnitude channels (matches AbstractDataset 'DCTvol').
    t_coef = torch.tensor(dct, dtype=torch.float)
    t_vol = torch.zeros((T + 1, crop_h, crop_w), dtype=torch.float)
    t_vol[0] += (t_coef == 0).float()
    for i in range(1, T):
        t_vol[i] += (t_coef == i).float()
        t_vol[i] += (t_coef == -i).float()
    t_vol[T] += (t_coef >= T).float()
    t_vol[T] += (t_coef <= -T).float()

    x = torch.cat([t_rgb, t_vol], dim=0).unsqueeze(0).to(device)  # 1 x 24 x Hc x Wc
    qtable = torch.tensor(qtable_arr, dtype=torch.float).reshape(1, 1, 8, 8).to(device)
    return x, qtable, (h, w)
