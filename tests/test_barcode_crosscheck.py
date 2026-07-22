"""
Barcode decode + barcode↔visible cross-check tests.

Covers:
  - decode_symbols() across JPEG/PNG/PDF (unit level, synthetic Code128
    fixtures built with python-barcode — a dev-only dependency, not imported
    by src/).
  - parse_barcode_record() payload parsing (key=value and positional
    type-sniffed forms).
  - Full pipeline integration: extract_content -> extract_insurance_fields
    -> decode_symbols -> parse_barcode_record -> care_rules.evaluate ->
    fusion.fuse(), across all three formats, for a "matching" document
    (no floor) and a "tampered" document (barcode identity mismatch fires
    rule 24/66 critical -> barcode_mismatch_floor -> likely_forged).

The visible-field half of the integration tests deliberately exercises only
"Policy No:" / "Total Premium:" (both reliably regex-extracted by
insurance_fields.py's RegexKieEngine) rather than policyholder name/DOB —
those are extracted only via salutation-pattern matching / not extracted at
all respectively in the current KIE engine (a pre-existing gap, unrelated to
this barcode work). The name/DOB checkers (rules 64-65) are covered directly
at the CARE-unit level in test_care_rules.py::TestBarcodeChecks, independent
of KIE extraction.
"""

from __future__ import annotations

import io
from decimal import Decimal

import pytest

barcode = pytest.importorskip("barcode", reason="python-barcode is a dev-only test dependency")
from barcode.writer import ImageWriter  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from fdp.pipelines.common.barcode_decode import (  # noqa: E402
    BarcodeSymbol,
    decode_symbols,
    parse_barcode_record,
)
from fdp.pipelines.common.content_extract import extract_content  # noqa: E402
from fdp.pipelines.common.insurance_fields import extract_insurance_fields  # noqa: E402
from fdp.synthesis.care_rules import evaluate  # noqa: E402
from fdp.synthesis.fusion import fuse  # noqa: E402
from fdp.synthesis.weights import load_weights  # noqa: E402

_PAYLOAD = "NAME:JOHN DOE|DOB:1990-01-15|POLICY:POL-123456|AMOUNT:50000.00|GENDER:M"


def _barcode_image(payload: str = _PAYLOAD) -> Image.Image:
    # Deliberately uses python-barcode's DEFAULT rendering options (module
    # width/quiet zone). Verified empirically (2026-07-21): overriding
    # quiet_zone/module_height to shrink the render produces bars just thin
    # enough that PDF rasterization (pdfplumber/pypdfium2 at 200 dpi, see
    # barcode_decode._PDF_RASTER_DPI) blurs them past zxingcpp's/cv2's
    # threshold, even though the same PNG decodes fine directly. The default
    # size round-trips through PDF cleanly.
    code = barcode.get("code128", payload, writer=ImageWriter())
    buf = io.BytesIO()
    code.write(buf)
    return Image.open(buf).convert("RGB")


def _composite_document(
    visible_policy_no: str, visible_amount: str, barcode_payload: str = _PAYLOAD,
) -> Image.Image:
    """A synthetic document image: two OCR-friendly labeled fields
    (Policy No / Total Premium — both reliably regex-extracted) plus an
    embedded Code128 barcode, placed at its own default rendered size (see
    _barcode_image — resizing risks blurring the bars past decodability)."""
    bc_img = _barcode_image(barcode_payload)
    w = max(1200, bc_img.width + 300)
    h = 250 + bc_img.height + 50
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 32)
    except Exception:
        font = ImageFont.load_default()
    draw.text((60, 50), f"Policy No: {visible_policy_no}", fill="black", font=font)
    draw.text((60, 110), f"Total Premium: Rs. {visible_amount}", fill="black", font=font)
    img.paste(bc_img, (150, 250))
    return img


def _as_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _as_jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _as_pdf(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PDF")
    return buf.getvalue()


def _native_pdf_document(
    visible_policy_no: str, visible_amount: str, barcode_payload: str = _PAYLOAD,
) -> bytes:
    """A NATIVE PDF (real text objects, via PyMuPDF — see [viewer] extra) with
    an embedded barcode image, for the document-level PDF call path in
    worker/tasks.py (_extract_and_store_content(..., "application/pdf", None)
    on a native PDF that happens to carry a barcode graphic — distinct from
    the scanned-PDF-loophole path, which never reaches this code as a PDF at
    all; it's routed to the image pipelines by codec, see ARCHITECTURE.md §8.2).

    The barcode image MUST be embedded at 1 image-pixel = 1 PDF point (no
    pre-shrink before the page's own DPI upscale on render) — empirically
    verified (2026-07-21): shrinking the display rect first, then rendering
    at barcode_decode._PDF_RASTER_DPI, compounds two resamplings and blurs
    the bars past every decoder's threshold, even though the same image
    decodes cleanly at either scale alone.
    """
    fitz = pytest.importorskip("fitz", reason="pymupdf ([viewer] extra) needed for this fixture")
    bc_img = _barcode_image(barcode_payload)
    bc_buf = io.BytesIO()
    bc_img.save(bc_buf, format="PNG")

    doc = fitz.open()
    page = doc.new_page(width=max(700, bc_img.width + 300), height=250 + bc_img.height + 50)
    page.insert_text((60, 80), f"Policy No: {visible_policy_no}", fontsize=20)
    page.insert_text((60, 140), f"Total Premium: Rs. {visible_amount}", fontsize=20)
    rect = fitz.Rect(60, 250, 60 + bc_img.width, 250 + bc_img.height)
    page.insert_image(rect, stream=bc_buf.getvalue())
    return doc.tobytes()


# ── decode_symbols() across formats ─────────────────────────────────────────

class TestDecodeSymbols:
    def test_decodes_from_png(self):
        data = _as_png(_barcode_image())
        symbols = decode_symbols(data, "image/png", None)
        assert len(symbols) == 1
        assert symbols[0].text == _PAYLOAD

    def test_decodes_from_jpeg(self):
        data = _as_jpeg(_barcode_image())
        symbols = decode_symbols(data, "image/jpeg", None)
        assert len(symbols) == 1
        assert symbols[0].text == _PAYLOAD

    def test_decodes_from_pdf(self):
        data = _as_pdf(_barcode_image())
        symbols = decode_symbols(data, "application/pdf", None)
        assert len(symbols) == 1
        assert symbols[0].text == _PAYLOAD
        assert symbols[0].page_index == 0

    def test_pdf_specific_page_index(self):
        data = _as_pdf(_barcode_image())
        symbols = decode_symbols(data, "application/pdf", 0)
        assert len(symbols) == 1

    def test_no_barcode_returns_empty(self):
        blank = Image.new("RGB", (300, 300), "white")
        assert decode_symbols(_as_png(blank), "image/png", None) == []

    def test_garbage_bytes_never_raises(self):
        assert decode_symbols(b"not an image", "image/png", None) == []
        assert decode_symbols(b"not a pdf", "application/pdf", None) == []


# ── parse_barcode_record() ──────────────────────────────────────────────────

class TestParseBarcodeRecord:
    def test_no_symbols_returns_none(self):
        assert parse_barcode_record([]) is None

    def test_key_value_payload(self):
        record = parse_barcode_record([BarcodeSymbol(text=_PAYLOAD)])
        assert record is not None
        assert record.valid is True
        assert record.name == "JOHN DOE"
        assert str(record.dob) == "1990-01-15"
        assert record.policy_number == "POL-123456"
        assert record.amount == Decimal("50000.00")
        assert record.gender == "Male"

    def test_positional_type_sniffed_payload(self):
        record = parse_barcode_record(
            [BarcodeSymbol(text="JANE SMITH|1985-06-20|POL-999999|75000.00|F")]
        )
        assert record is not None
        assert record.valid is True
        assert record.dob is not None
        assert record.policy_number == "POL-999999"
        assert record.amount == Decimal("75000.00")
        assert record.gender == "Female"

    def test_unparsable_payload_is_decoded_but_invalid(self):
        record = parse_barcode_record([BarcodeSymbol(text="@#$%^&*()")])
        assert record is not None
        assert record.valid is False

    def test_empty_payload_is_invalid(self):
        record = parse_barcode_record([BarcodeSymbol(text="")])
        assert record is not None
        assert record.valid is False


# ── Full pipeline integration: extract -> decode -> CARE -> fusion ─────────

def _run_pipeline(data: bytes, true_format: str):
    content = extract_content(data, true_format, 0 if true_format == "application/pdf" else None)
    ins_fields = extract_insurance_fields(content.raw_text, content.pdf_docinfo)
    symbols = decode_symbols(data, true_format, 0 if true_format == "application/pdf" else None)
    record = parse_barcode_record(symbols)
    if record is not None:
        ins_fields.barcode_valid = record.valid
        ins_fields.qr_content = record.policy_number
        ins_fields.barcode_policy_number = record.policy_number
        ins_fields.barcode_amount = record.amount
    care_result = evaluate(
        fields=ins_fields, module_results=[], cross_document=None,
        pdf_docinfo=content.pdf_docinfo, reference_record=None,
        ocr_confidence=content.amounts_confidence,
    )
    return ins_fields, care_result


def _build_doc(fmt: str, policy_no: str, amount: str) -> tuple[bytes, str]:
    """Returns (data, true_format) for the given format — png/jpeg go through
    the OCR path (composited raster image), pdf goes through the native-PDF
    text-layer path (real text objects + an embedded barcode image)."""
    if fmt == "png":
        return _as_png(_composite_document(policy_no, amount)), "image/png"
    if fmt == "jpeg":
        return _as_jpeg(_composite_document(policy_no, amount)), "image/jpeg"
    if fmt == "pdf":
        return _native_pdf_document(policy_no, amount), "application/pdf"
    raise ValueError(fmt)


@pytest.mark.parametrize("fmt", ["png", "jpeg", "pdf"])
class TestFullPipelineIntegration:
    def test_matching_document_no_barcode_critical_violation(self, fmt):
        data, true_format = _build_doc(fmt, "POL-123456", "50000.00")
        _, care_result = _run_pipeline(data, true_format)
        barcode_checkers = {
            "barcode_invalid", "entity_policy_number_qr_match",
            "entity_barcode_amount_match",
        }
        assert not barcode_checkers.intersection(care_result.critical_violations), (
            f"[{fmt}] unexpected barcode critical violation(s): "
            f"{care_result.critical_violations}"
        )

    def test_tampered_document_flags_and_floors_to_likely_forged(self, fmt):
        # Visible fields disagree with what the barcode encodes.
        data, true_format = _build_doc(fmt, "POL-999999", "999999.00")
        fields, care_result = _run_pipeline(data, true_format)
        assert fields.barcode_valid is True, f"[{fmt}] barcode failed to decode"

        barcode_checkers = {"entity_policy_number_qr_match", "entity_barcode_amount_match"}
        fired = barcode_checkers.intersection(care_result.critical_violations)
        assert fired, (
            f"[{fmt}] expected a barcode identity mismatch to fire critical; "
            f"got critical_violations={care_result.critical_violations}"
        )

        config = load_weights()
        fusion = fuse(
            0.0, 1.0,
            signature_authentic=False, npi_valid=None, arithmetic_consistent=None,
            cross_doc_reuse=False, barcode_mismatch=True,
        )
        assert fusion.risk_score >= config.hard_rules.barcode_mismatch_floor
        assert fusion.risk_band == "likely_forged"


class TestNoBarcodeDoesNotRegress:
    """A document with no barcode at all must leave the barcode rules N/A —
    no false positive from the new checkers on ordinary documents."""

    def test_text_only_document(self):
        img = Image.new("RGB", (800, 300), "white")
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 32)
        except Exception:
            font = ImageFont.load_default()
        draw.text((40, 40), "Policy No: POL-555555", fill="black", font=font)
        draw.text((40, 100), "Total Premium: Rs. 12000.00", fill="black", font=font)

        _, care_result = _run_pipeline(_as_png(img), "image/png")
        assert not care_result.critical_violations
        for rule_id in (17, 24, 64, 65, 66):
            f = next((f for f in care_result.findings if f.rule_id == rule_id), None)
            assert f is None or f.result == "na"
