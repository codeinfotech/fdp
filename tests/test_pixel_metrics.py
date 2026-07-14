"""
ROADMAP training-plan §3.3 — Pixel-F1 wiring.

Unit tests for the pure IoU/F1 math (tiny synthetic masks: perfect overlap,
disjoint, known half-overlap) plus the loading/resize/union glue. No API
calls, no benchmark run — that's scripts/run_benchmark.py's job.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from fdp.pipelines.common.pixel_metrics import (
    load_binary_mask,
    mask_iou_f1,
    resize_mask_to,
    union_predicted_masks,
)


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode="L").save(buf, format="PNG")
    return buf.getvalue()


class TestMaskIoUF1:
    def test_perfect_overlap(self):
        m = np.zeros((10, 10), dtype=bool)
        m[2:6, 2:6] = True
        iou, f1 = mask_iou_f1(m, m.copy())
        assert iou == 1.0
        assert f1 == 1.0

    def test_disjoint(self):
        pred = np.zeros((10, 10), dtype=bool)
        pred[0:3, 0:3] = True
        gt = np.zeros((10, 10), dtype=bool)
        gt[7:10, 7:10] = True
        iou, f1 = mask_iou_f1(pred, gt)
        assert iou == 0.0
        assert f1 == 0.0

    def test_known_half_overlap(self):
        # pred: rows 0-4 (50 px); gt: rows 3-7 (50 px); overlap: rows 3-4 (20 px).
        pred = np.zeros((10, 10), dtype=bool)
        pred[0:5, :] = True
        gt = np.zeros((10, 10), dtype=bool)
        gt[3:8, :] = True
        iou, f1 = mask_iou_f1(pred, gt)
        # union = 50 + 50 - 20 = 80 -> IoU = 20/80 = 0.25
        # F1 = 2*20 / (50+50) = 0.4
        assert iou == pytest.approx(0.25)
        assert f1 == pytest.approx(0.4)

    def test_both_empty_is_perfect_match(self):
        pred = np.zeros((5, 5), dtype=bool)
        gt = np.zeros((5, 5), dtype=bool)
        iou, f1 = mask_iou_f1(pred, gt)
        assert iou == 1.0
        assert f1 == 1.0

    def test_empty_prediction_against_nonempty_gt_is_zero(self):
        pred = np.zeros((5, 5), dtype=bool)
        gt = np.zeros((5, 5), dtype=bool)
        gt[1:3, 1:3] = True
        iou, f1 = mask_iou_f1(pred, gt)
        assert iou == 0.0
        assert f1 == 0.0

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            mask_iou_f1(np.zeros((5, 5), dtype=bool), np.zeros((6, 6), dtype=bool))

    def test_accepts_uint8_0_1_arrays(self):
        pred = np.zeros((4, 4), dtype=np.uint8)
        pred[0:2, 0:2] = 1
        gt = pred.copy()
        iou, f1 = mask_iou_f1(pred, gt)
        assert iou == 1.0 and f1 == 1.0


class TestLoadBinaryMask:
    def test_thresholds_correctly(self):
        arr = np.array([[0, 100, 200], [255, 50, 128]], dtype=np.uint8)
        data = _png_bytes(arr)
        mask = load_binary_mask(data, threshold=127)
        expected = arr > 127
        np.testing.assert_array_equal(mask, expected)


class TestResizeMaskTo:
    def test_noop_when_shape_matches(self):
        arr = np.zeros((5, 5), dtype=bool)
        arr[1, 1] = True
        out = resize_mask_to(arr, (5, 5))
        np.testing.assert_array_equal(out, arr)

    def test_resizes_to_target_shape(self):
        arr = np.zeros((4, 4), dtype=bool)
        arr[0:2, 0:2] = True  # top-left quadrant
        out = resize_mask_to(arr, (8, 8))
        assert out.shape == (8, 8)
        # top-left quadrant of the upsampled mask should still be True
        assert out[0, 0] and out[3, 3]
        # bottom-right quadrant should still be False
        assert not out[7, 7]


class TestUnionPredictedMasks:
    def test_unions_multiple_masks(self):
        shape = (6, 6)
        a = np.zeros(shape, dtype=np.uint8)
        a[0:2, 0:2] = 255
        b = np.zeros(shape, dtype=np.uint8)
        b[4:6, 4:6] = 255
        combined = union_predicted_masks([_png_bytes(a), _png_bytes(b)], shape)
        assert combined[0, 0] and combined[5, 5]
        assert not combined[2, 2]

    def test_empty_list_gives_all_false(self):
        combined = union_predicted_masks([], (5, 5))
        assert not combined.any()

    def test_corrupt_blob_is_skipped_not_fatal(self):
        shape = (4, 4)
        good = np.zeros(shape, dtype=np.uint8)
        good[0, 0] = 255
        combined = union_predicted_masks([b"not a png", _png_bytes(good)], shape)
        assert combined[0, 0]

    def test_mismatched_shape_gets_resized(self):
        small = np.zeros((2, 2), dtype=np.uint8)
        small[0, 0] = 255
        combined = union_predicted_masks([_png_bytes(small)], (8, 8))
        assert combined.shape == (8, 8)
        assert combined[0, 0]
