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


def _block_stride_subsample(coef: Any, k: int) -> Any:
    """Downsample a block-tiled DCT coefficient plane by keeping every k-th
    8x8 block intact — not by resampling pixel values.

    `coef` must have shape (R, C) with R, C multiples of 8, where position
    (row, col) holds the coefficient at frequency (row%8, col%8) of block
    (row//8, col//8) — jpegio's native layout (see the vendored
    AbstractDataset._get_jpeg_info). The output is a bit-exact copy of the
    retained blocks' 64 coefficients each, so the DC/AC phase structure that
    double-quantization detection relies on is preserved exactly, unlike an
    arbitrary-ratio pixel resample (ROADMAP B12).
    """
    import numpy as np

    r, c = coef.shape
    blocked = coef.reshape(r // 8, 8, c // 8, 8).transpose(0, 2, 1, 3)  # (nbr, nbc, 8, 8)
    kept = blocked[::k, ::k, :, :]
    nbr, nbc = kept.shape[0], kept.shape[1]
    return np.ascontiguousarray(kept.transpose(0, 2, 1, 3).reshape(nbr * 8, nbc * 8))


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
    #
    # ROADMAP B12: the coefficient array is BLOCK-TILED, not a smooth spatial
    # signal — position (row, col) holds the coefficient at frequency
    # (row%8, col%8) of JPEG block (row//8, col//8) (see the vendored
    # AbstractDataset._get_jpeg_info's reshape(r//8,8,c//8,8)). An arbitrary-
    # ratio pixel resize (this used to be PIL NEAREST at a fractional,
    # non-8-periodic scale) samples a drifting phase per output pixel,
    # scrambling which frequency of which block lands at each position.
    # Confirmed empirically (docs/audit/B12_CATNET_DCT_FINDINGS.md): a genuine
    # coefficient plane has DC (position 0,0 of each block) almost never zero
    # and high-frequency AC almost always zero; after the old pixel resample
    # this sparsity signature collapsed to ~94% zero at BOTH positions — i.e.
    # "position (0,0) of a block" no longer meant DC.
    #
    # Fix: subsample at BLOCK granularity — keep every k-th full 8x8 block
    # intact instead of resampling pixel values. Each retained block is a
    # bit-exact copy of its original 64 coefficients in their correct
    # positions, so phase is preserved by construction, not approximated.
    max_edge = int(os.environ.get("FDP_CATNET_MAX_EDGE", "640"))
    if max(h, w) > max_edge:
        n_blk_h, n_blk_w = h // 8, w // 8
        max_blocks = max(1, max_edge // 8)
        k = max(1, -(-max(n_blk_h, n_blk_w) // max_blocks))  # ceil division
        coef = _block_stride_subsample(coef, k)
        new_h, new_w = coef.shape
        img_rgb = np.array(
            Image.fromarray(img_rgb).resize((new_w, new_h), Image.BILINEAR),
            dtype=np.uint8,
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
