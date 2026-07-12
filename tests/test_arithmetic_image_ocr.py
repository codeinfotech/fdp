"""
ROADMAP A1+A2 — OCR-based arithmetic for image-only documents.

The single highest-prevalence fraud (edit a number) used to degrade silently on
JPEG/PNG: the arithmetic row check was pdfplumber-only, and the inference env
had no OCR. These tests pin the new image path:

  * rows are assembled from OCR word boxes and the qty×rate=total check runs
    (`determinate=True`) — not just the subset-sum fallback;
  * OCR uncertainty is explicit: a mismatch read from low-confidence words
    routes to review, never a hard floor (a false "arithmetic forgery" flag on
    a legit claim is the costliest error — the bias is encoded here);
  * OCR'd amount tokens count as high-value tokens for co-location escalation.

Requires pytesseract + the tesseract binary (part of the unified env,
docs/audit/ENVIRONMENT.md). Skips cleanly when absent so the hermetic
stub-only install stays green.
"""
from __future__ import annotations

import io

import pytest

pytesseract = pytest.importorskip("pytesseract")
try:
    pytesseract.get_tesseract_version()
except Exception:  # binary missing
    pytest.skip("tesseract binary not installed", allow_module_level=True)

from PIL import Image, ImageDraw, ImageFont


def _render_invoice(rows: list[tuple[str, str, str, str]], fmt: str = "JPEG") -> bytes:
    """Rasterize a simple 4-column invoice table (header + data rows)."""
    img = Image.new("RGB", (900, 120 + 60 * len(rows)), "white")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
    except Exception:
        font = ImageFont.load_default()
    xcols = [40, 420, 560, 730]
    for i, r in enumerate((("Description", "Qty", "Rate", "Total"), *rows)):
        for x, cell in zip(xcols, r):
            d.text((x, 40 + i * 60), cell, fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, fmt, quality=92) if fmt == "JPEG" else img.save(buf, fmt)
    return buf.getvalue()


BROKEN = [
    ("Consultation", "2", "500.00", "1000.00"),
    ("Lab panel", "3", "250.00", "1750.00"),   # 3 × 250 = 750, claimed 1750
    ("Room charge", "1", "1200.00", "1200.00"),
]
CLEAN = [
    ("Consultation", "2", "500.00", "1000.00"),
    ("Lab panel", "3", "250.00", "750.00"),
    ("Room charge", "1", "1200.00", "1200.00"),
]


@pytest.fixture(scope="module")
def broken_extract():
    from fdp.pipelines.common.content_extract import extract_content
    return extract_content(_render_invoice(BROKEN), "image/jpeg")


def test_arithmetic_image_ocr_path(broken_extract):
    """A1 acceptance: an image-only invoice with a broken row produces
    non-empty amounts AND assembled rows via OCR (previously: zero amounts,
    engine='none', silent degradation)."""
    c = broken_extract
    assert c.engine in ("tesseract", "paddleocr")
    assert c.amounts, "OCR produced no amounts — A1 regression"
    assert len(c.rows) >= 3, f"row assembly failed: {c.rows}"


def test_image_rows_flag_via_check_rows_determinate(broken_extract):
    """A2 acceptance: the qty×rate row check runs on an image (determinate=True),
    not just the subset-sum fallback."""
    from fdp.synthesis.arithmetic import check_rows
    arith = check_rows(broken_extract.rows)
    assert arith.determinate is True
    assert arith.consistent is False
    kinds = {f.kind for f in arith.findings}
    assert "row_mismatch" in kinds
    mismatch = next(f for f in arith.findings if f.kind == "row_mismatch")
    assert mismatch.claimed == "1750.00"
    assert mismatch.expected == "750.00"
    # image-path localization: pixel bbox present, PDF bbox absent
    assert mismatch.bbox_img is not None
    assert mismatch.bbox_pdf is None


def test_image_rows_carry_ocr_confidence(broken_extract):
    """Every OCR row's confidence reflects its weakest word (min, not mean) —
    the anchor for the review-not-floor bias below."""
    for row in broken_extract.rows:
        assert 0.0 < row.confidence <= 1.0
        assert row.bbox_img is not None
        assert row.img_width == 900


def test_clean_image_invoice_is_consistent():
    """FP side: a clean rendered invoice must not flag."""
    from fdp.pipelines.common.content_extract import extract_content
    from fdp.synthesis.arithmetic import check_rows
    c = extract_content(_render_invoice(CLEAN), "image/jpeg")
    arith = check_rows(c.rows)
    assert arith.consistent is True, [f.model_dump() for f in arith.findings]


def test_low_confidence_ocr_mismatch_routes_to_review_not_floor():
    """The costliest error is asserting 'arithmetic forgery' off a misread
    digit. A mismatch whose row confidence is below arithmetic.min_confidence
    must come back arithmetic_consistent=None (no 0.6 floor) with
    arithmetic_low_confidence=True (forced-review path), exactly like the
    PDF low-confidence path."""
    from fdp.synthesis import fully_synthetic
    low_conf_rows = [{
        "cells": {"Description": "Lab panel", "Qty": "3",
                  "Rate": "250.00", "Total": "1750.00"},
        "page": 0, "confidence": 0.30,   # below min_confidence (0.50)
        "bbox_img": [10, 10, 800, 40], "img_width": 900, "img_height": 300,
    }]
    verdict = fully_synthetic.evaluate(
        [{"page_index": 0, "amounts": ["1750.00"], "rows": low_conf_rows}],
        aigc_signals=[],
    )
    assert verdict["arithmetic_consistent"] is None
    assert verdict["arithmetic_low_confidence"] is True


def test_high_confidence_ocr_mismatch_floors():
    """Converse: confident OCR mismatch keeps the §10.4 floor (0.6)."""
    from fdp.synthesis import fully_synthetic
    from fdp.synthesis.fusion import fuse
    rows = [{
        "cells": {"Description": "Lab panel", "Qty": "3",
                  "Rate": "250.00", "Total": "1750.00"},
        "page": 0, "confidence": 0.92,
        "bbox_img": [10, 10, 800, 40], "img_width": 900, "img_height": 300,
    }]
    verdict = fully_synthetic.evaluate(
        [{"page_index": 0, "amounts": ["1750.00"], "rows": rows}],
        aigc_signals=[],
    )
    assert verdict["arithmetic_consistent"] is False
    fusion = fuse(
        0.1, 0.8, signature_authentic=False, npi_valid=None,
        arithmetic_consistent=verdict["arithmetic_consistent"],
        cross_doc_reuse=False,
    )
    assert fusion.risk_score >= 0.6
    assert any("arithmetic" in r for r in fusion.applied_rules)


def test_ocr_extraction_populates_amounts_confidence(broken_extract):
    """ROADMAP B8: the OCR path must produce a numeric amounts_confidence
    signal (min conf over numeric tokens actually read) — the input the
    flat-amounts fallback's confidence gate depends on."""
    c = broken_extract
    assert c.amounts_confidence is not None
    assert 0.0 <= c.amounts_confidence <= 1.0


def test_ocr_amount_tokens_are_high_value_tokens(broken_extract):
    """Co-location wiring: OCR'd amount tokens register as high-value tokens
    for region-hit escalation (semantic gating input)."""
    from fdp.synthesis.co_location import _high_value_tokens
    tokens = _high_value_tokens({
        "word_bboxes": broken_extract.word_bboxes,
        "img_width": broken_extract.img_width,
        "img_height": broken_extract.img_height,
    })
    assert tokens, "no OCR amount token recognized as high-value"
    for t in tokens:  # normalized 0..1 space
        assert 0.0 <= t["x0"] <= 1.0 and 0.0 <= t["y1"] <= 1.0
