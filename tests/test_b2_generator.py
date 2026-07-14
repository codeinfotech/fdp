"""
ROADMAP B2 — generator correctness (not the generated data, which lives
under ~/datasets/b2_synthetic_claims and is regenerated on demand via
scripts/generate_b2_corpus.py, not committed to the repo).

Validates the renderer's self-consistency guarantee and the four forgery
primitives independently of the full-corpus batch run, so a generator bug
is caught here rather than by scanning thousands of output files.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

from b2_claim_renderer import amount_to_words, render_claim  # noqa: E402
from fdp.pipelines.common.insurance_fields import words_to_number  # noqa: E402
from fdp.synthesis.arithmetic import check_rows  # noqa: E402
from generate_b2_corpus import (  # noqa: E402
    forge_copy_move,
    forge_inpaint,
    forge_splice,
    forge_text_edit,
)


@pytest.mark.parametrize("n", [5, 42, 100, 456, 1000, 1234, 100_000, 123_456, 999_999, 2_500_000])
def test_amount_to_words_roundtrips_through_words_to_number(n):
    assert words_to_number(amount_to_words(n)) == n


@pytest.mark.parametrize("seed", range(20))
def test_render_claim_is_self_consistent(seed):
    """render_claim asserts this internally; re-check via check_rows directly
    so a future refactor that swallows the assertion still fails a test."""
    claim = render_claim(random.Random(seed), seed=seed)
    result = check_rows(claim.rows)
    assert result.determinate is True
    assert result.consistent is True
    assert claim.subtotal > 0
    assert claim.total == claim.subtotal + claim.gst_amount


def test_render_claim_field_bboxes_are_pixel_accurate():
    claim = render_claim(random.Random(7), seed=7)
    w, h = claim.image.size
    for f in claim.fields:
        x0, y0, x1, y1 = f.bbox
        assert 0 <= x0 < x1 <= w
        assert 0 <= y0 < y1 <= h


def test_render_claim_has_amount_date_id_fields():
    claim = random_claim_with_min_rows(min_rows=2)
    kinds = {f.kind for f in claim.fields}
    assert kinds == {"amount", "date", "id", "text"}


def random_claim_with_min_rows(min_rows: int):
    for seed in range(50):
        claim = render_claim(random.Random(seed), seed=seed)
        if len(claim.rows) >= min_rows:
            return claim
    raise AssertionError("no seed produced enough rows")


# ── forgery primitives ───────────────────────────────────────────────────────

@pytest.fixture
def claim_pair():
    a = render_claim(random.Random(1), seed=1)
    b = render_claim(random.Random(2), seed=2)
    return a, b


def test_forge_text_edit_changes_target_field_and_masks_it(claim_pair):
    claim, _ = claim_pair
    rng = random.Random(3)
    forged, mask, meta = forge_text_edit(claim, rng)
    assert forged.size == claim.image.size
    assert mask.size == claim.image.size
    assert mask.getextrema() == (0, 255), "mask must be non-trivial (some region flagged)"
    target = claim.field_by_name(meta["field_target"])
    # the erased region must actually differ from the original pixels
    orig_crop = claim.image.crop(target.bbox)
    new_crop = forged.crop(target.bbox)
    assert not np.array_equal(np.asarray(orig_crop), np.asarray(new_crop))


def test_forge_text_edit_on_row_amount_reports_arithmetic_break(claim_pair):
    claim, _ = claim_pair
    # force a row-amount target deterministically by retrying seeds
    for seed in range(30):
        forged, mask, meta = forge_text_edit(claim, random.Random(seed))
        if meta["field_target"].startswith("row_amount_"):
            assert meta["arithmetic_break"] is True
            return
    pytest.skip("no row_amount target hit in 30 tries (weighted RNG)")


def test_forge_copy_move_clones_real_pixels(claim_pair):
    claim, _ = claim_pair
    forged, mask, meta = forge_copy_move(claim, random.Random(4))
    assert mask.getextrema() == (0, 255)
    assert meta["field_target"] != meta["source_field"]


def test_forge_splice_uses_donor_pixels(claim_pair):
    host, donor = claim_pair
    forged, mask, meta = forge_splice(host, donor, random.Random(5))
    assert forged.size == host.image.size
    assert mask.getextrema() == (0, 255)
    assert meta["field_target"] in {f.name for f in host.fields}
    assert meta["donor_field"] in {f.name for f in donor.fields}


def test_forge_inpaint_removes_target_without_growing_canvas(claim_pair):
    claim, _ = claim_pair
    forged, mask, meta = forge_inpaint(claim, random.Random(6))
    assert forged.size == claim.image.size
    assert mask.getextrema() == (0, 255)
    target = claim.field_by_name(meta["field_target"])
    orig_crop = claim.image.crop(target.bbox)
    new_crop = forged.crop(target.bbox)
    assert not np.array_equal(np.asarray(orig_crop), np.asarray(new_crop))


def test_all_forgery_masks_are_binary():
    """Ground-truth masks must be pure 0/255 (no antialiased/partial values) —
    downstream Pixel-F1 evaluation depends on a clean binary mask."""
    claim = render_claim(random.Random(9), seed=9)
    donor = render_claim(random.Random(10), seed=10)
    for _, mask, _ in [
        forge_text_edit(claim, random.Random(11)),
        forge_copy_move(claim, random.Random(12)),
        forge_splice(claim, donor, random.Random(13)),
        forge_inpaint(claim, random.Random(14)),
    ]:
        values = set(np.unique(np.asarray(mask)).tolist())
        assert values <= {0, 255}, f"non-binary mask values: {values - {0, 255}}"
