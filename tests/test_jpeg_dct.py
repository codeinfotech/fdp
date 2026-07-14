"""
ROADMAP B12 — CAT-Net DCT coefficient block/phase alignment.

Pins the fix for a confirmed bug: the coefficient plane returned by jpegio is
block-tiled (position (row, col) = frequency (row%8, col%8) of JPEG block
(row//8, col//8), see AbstractDataset._get_jpeg_info), not a smooth spatial
signal. The old downsample path (PIL NEAREST at an arbitrary, non-8-periodic
pixel ratio) scrambled this structure on every real photo over
FDP_CATNET_MAX_EDGE (virtually all real high-res camera JPEGs). Fixed by
block-stride subsampling: keep every k-th full 8x8 block intact instead of
resampling pixel values. Full investigation: docs/audit/B12_CATNET_DCT_FINDINGS.md.
"""

from __future__ import annotations

import io

import numpy as np
import pytest

from fdp.models._jpeg_dct import _block_stride_subsample


def _synthetic_coef_plane(n_blocks_h: int, n_blocks_w: int) -> np.ndarray:
    """A block-tiled coefficient plane with the real-JPEG sparsity signature:
    DC (position 0,0 of every block) is a large, always-nonzero magnitude;
    high-frequency AC (position 7,7) is always exactly zero — the pattern a
    genuine, phase-aligned coefficient plane has (confirmed empirically on a
    real CORD receipt in the B12 investigation)."""
    r, c = n_blocks_h * 8, n_blocks_w * 8
    coef = np.zeros((r, c), dtype=np.float32)
    blocked = coef.reshape(n_blocks_h, 8, n_blocks_w, 8).transpose(0, 2, 1, 3)
    rng = np.random.default_rng(0)
    # DC: strong, always-nonzero, block index encoded into the value so we can
    # verify WHICH block survives the subsample.
    for br in range(n_blocks_h):
        for bc in range(n_blocks_w):
            blocked[br, bc, 0, 0] = 1000 + br * n_blocks_w + bc  # unique per block
    # A couple of low/mid AC positions get sparse nonzero content (typical).
    blocked[:, :, 0, 1] = rng.integers(-3, 4, size=(n_blocks_h, n_blocks_w))
    blocked[:, :, 1, 0] = rng.integers(-3, 4, size=(n_blocks_h, n_blocks_w))
    # Position (7,7) stays exactly zero everywhere -- real JPEGs almost never
    # populate the highest frequency.
    return blocked.transpose(0, 2, 1, 3).reshape(r, c)


class TestBlockStrideSubsample:
    def test_shape_is_multiple_of_8(self):
        coef = _synthetic_coef_plane(64, 48)
        out = _block_stride_subsample(coef, k=7)
        assert out.shape[0] % 8 == 0
        assert out.shape[1] % 8 == 0

    def test_dc_position_preserved_exactly(self):
        """Position (0,0) of every retained block must be the DC value from
        that SAME source block -- not a blended or wrong-block value."""
        n_bh, n_bw = 64, 48
        coef = _synthetic_coef_plane(n_bh, n_bw)
        k = 7
        out = _block_stride_subsample(coef, k)
        out_blocked = out.reshape(out.shape[0] // 8, 8, out.shape[1] // 8, 8).transpose(0, 2, 1, 3)
        for br in range(out_blocked.shape[0]):
            for bc in range(out_blocked.shape[1]):
                src_br, src_bc = br * k, bc * k
                expected_dc = 1000 + src_br * n_bw + src_bc
                assert out_blocked[br, bc, 0, 0] == expected_dc

    def test_dc_ac_sparsity_signature_survives(self):
        """The regression this test pins: the OLD pixel-ratio NEAREST resize
        destroyed the DC-dense / high-AC-sparse signature (empirically
        measured on a real CORD receipt: both converged to ~94% zero, see
        B12 findings doc). Block-stride subsampling must keep them maximally
        distinct: DC never zero, AC(7,7) always zero."""
        coef = _synthetic_coef_plane(64, 48)
        out = _block_stride_subsample(coef, k=7)
        out_blocked = out.reshape(out.shape[0] // 8, 8, out.shape[1] // 8, 8).transpose(0, 2, 1, 3)
        dc = out_blocked[:, :, 0, 0]
        ac_high = out_blocked[:, :, 7, 7]
        assert (dc == 0).mean() == 0.0        # DC is never zero (by construction)
        assert (ac_high == 0).mean() == 1.0   # AC(7,7) is always zero (by construction)

    def test_k_equal_1_is_identity(self):
        coef = _synthetic_coef_plane(10, 10)
        out = _block_stride_subsample(coef, k=1)
        np.testing.assert_array_equal(out, coef)

    def test_result_bounded_by_max_edge_semantics(self):
        """A 512x512-block plane (4096x4096 px) subsampled the way
        catnet_input_from_jpeg computes k for FDP_CATNET_MAX_EDGE=640 must
        land at or under 640px on the long edge."""
        n_blk = 512
        coef = _synthetic_coef_plane(n_blk, n_blk)
        max_edge = 640
        max_blocks = max(1, max_edge // 8)
        k = max(1, -(-n_blk // max_blocks))
        out = _block_stride_subsample(coef, k)
        assert max(out.shape) <= max_edge


# ---------------------------------------------------------------------------
# End-to-end: catnet_input_from_jpeg on a real (small, synthetic) JPEG, forced
# through the resample path with a tiny FDP_CATNET_MAX_EDGE.
# ---------------------------------------------------------------------------

class TestCatnetInputFromJpegResamplePath:
    def test_resample_path_produces_well_formed_tensor(self, monkeypatch):
        pytest.importorskip("torch")
        pytest.importorskip("jpegio")
        from PIL import Image, ImageDraw

        from fdp.models._jpeg_dct import catnet_input_from_jpeg

        # A document-shaped image well over any small max_edge we force below.
        img = Image.new("RGB", (256, 256), (250, 248, 244))
        draw = ImageDraw.Draw(img)
        for i in range(6):
            draw.text((8, 8 + i * 30), f"LINE {i} $1,234.00", fill=(20, 20, 30))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        jpeg_bytes = buf.getvalue()

        monkeypatch.setenv("FDP_CATNET_MAX_EDGE", "64")  # forces the resample path
        x, qtable, (h, w) = catnet_input_from_jpeg(jpeg_bytes, device="cpu")

        assert max(h, w) <= 64
        assert h % 8 == 0 and w % 8 == 0
        assert x.shape[1] == 24  # 3 RGB + 21 DCT-volume channels (T=20)
        assert x.shape[2] == h and x.shape[3] == w
        assert qtable.shape == (1, 1, 8, 8)
        # Each spatial position's DCT-volume slice is a valid one-hot.
        dct_vol = x[0, 3:, :, :]
        assert bool((dct_vol.sum(dim=0) == 1).all())
