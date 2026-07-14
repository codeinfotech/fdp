"""
ROADMAP B5 — text-layer vs OCR-raster cross-check (pdf.text_ocr_crosscheck).

Fixtures built at the raw pikepdf content-stream level (matching
tests/test_triage.py's pattern) so each case is unambiguous about what's
genuinely rendered vs what's only in the text layer:

- Mismatch: a full-page image with real, OCR-able visible text, PLUS an
  invisible (Tr 3) text run claiming substantially different content —
  the classic "doctored hidden text layer over an unchanged raster" case.
  pypdfium2 (pdfplumber's renderer) genuinely does not render Tr 3 text —
  verified directly (see PR description) before writing this fixture.
- Clean native: real visible vector text, no image, nothing hidden — the
  text layer IS what's rendered, by construction.
- Clean scanned: image only, no text layer at all — nothing to cross-check,
  the module must recognize "not applicable" and emit nothing.

Ships INERT: forgery_method is the verbatim frozen DIRECT_OBJECT_EDITING
string (no new literal), but there is no weights.yaml entry, so none of
this affects fusion. Weight assignment is out of scope for this PR.
"""

from __future__ import annotations

import io

import pikepdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from fdp.pipelines.pdf_structural.text_ocr_crosscheck import run
from fdp.schemas.methods import ForgeryMethod

PAGE_SIZE = (612, 792)


def _font(size: int):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except Exception:
        return ImageFont.load_default()


def _receipt_jpeg(text: str, size: tuple[int, int] = (612, 200)) -> bytes:
    """A real, OCR-able JPEG raster with visible text drawn on it."""
    img = Image.new("RGB", size, (255, 255, 255))
    ImageDraw.Draw(img).text((20, 20), text, fill=(0, 0, 0), font=_font(28))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _add_full_page_image(pdf: pikepdf.Pdf, jpeg_data: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(jpeg_data)) as im:
        w, h = im.size
    page = pdf.add_blank_page(page_size=(w, h))
    xobj = pikepdf.Stream(pdf, b"")
    xobj["/Type"] = pikepdf.Name.XObject
    xobj["/Subtype"] = pikepdf.Name.Image
    xobj["/ColorSpace"] = pikepdf.Name.DeviceRGB
    xobj["/BitsPerComponent"] = 8
    xobj["/Width"] = w
    xobj["/Height"] = h
    xobj.write(jpeg_data, filter=pikepdf.Name.DCTDecode)
    page.obj["/Resources"] = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=xobj))
    cm = f"q {w} 0 0 {h} 0 0 cm /Im0 Do Q".encode()
    page.obj["/Contents"] = pdf.make_stream(cm)
    return w, h


def build_scanned_with_hidden_mismatched_text() -> bytes:
    """Visible raster says one thing; an invisible (Tr 3) text layer over it
    claims something substantially different — the tamper case."""
    jpeg_data = _receipt_jpeg("RECEIPT TOTAL DUE 50.00")
    pdf = pikepdf.new()
    w, h = _add_full_page_image(pdf, jpeg_data)
    page = pdf.pages[0]
    font = pikepdf.Dictionary(
        Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica
    )
    resources = page.obj["/Resources"]
    resources["/Font"] = pikepdf.Dictionary(F1=font)
    hidden = (
        f"BT /F1 14 Tf 3 Tr 20 {h - 50} Td "
        f"(Patient Jane Doe Balance Owed 12500.00 Insurance Paid 0.00) Tj ET"
    ).encode()
    existing = page.obj["/Contents"].read_bytes()
    page.obj["/Contents"] = pdf.make_stream(existing + b" " + hidden)
    buf = io.BytesIO()
    pdf.save(buf)
    return buf.getvalue()


def build_clean_native_text_pdf() -> bytes:
    """Real visible vector text, nothing hidden — text layer IS the render."""
    pdf = pikepdf.new()
    page = pdf.add_blank_page(page_size=PAGE_SIZE)
    font = pikepdf.Dictionary(
        Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica
    )
    page.obj["/Resources"] = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=font))
    page.obj["/Contents"] = pdf.make_stream(
        b"BT /F1 24 Tf 72 700 Td (INVOICE TOTAL DUE 123.45) Tj ET"
    )
    buf = io.BytesIO()
    pdf.save(buf)
    return buf.getvalue()


def build_noisy_low_confidence_pdf() -> bytes:
    """Heavily degraded raster (JPEG q40 over 70% synthetic noise) — OCR
    confidence should collapse, exercising the indeterminate path (the B8
    lesson: a garbled read must never manufacture a confident mismatch)."""
    import numpy as np

    img = Image.new("RGB", (300, 150), (255, 255, 255))
    ImageDraw.Draw(img).text((10, 10), "garbled text here maybe", fill=(0, 0, 0))
    arr = np.array(img)
    noise = np.random.default_rng(0).integers(0, 256, arr.shape).astype("uint8")
    mixed = (arr.astype("int32") * 0.3 + noise.astype("int32") * 0.7).clip(0, 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(mixed).save(buf, format="JPEG", quality=40)
    jpeg_data = buf.getvalue()

    pdf = pikepdf.new()
    w, h = _add_full_page_image(pdf, jpeg_data)
    page = pdf.pages[0]
    font = pikepdf.Dictionary(
        Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica
    )
    resources = page.obj["/Resources"]
    resources["/Font"] = pikepdf.Dictionary(F1=font)
    hidden = f"BT /F1 10 Tf 3 Tr 10 {h - 50} Td (some claimed text content here) Tj ET".encode()
    existing = page.obj["/Contents"].read_bytes()
    page.obj["/Contents"] = pdf.make_stream(existing + b" " + hidden)
    buf2 = io.BytesIO()
    pdf.save(buf2)
    return buf2.getvalue()


def build_clean_scanned_pdf() -> bytes:
    """Image only, no text layer at all -- nothing to cross-check."""
    jpeg_data = _receipt_jpeg("RECEIPT TOTAL DUE 50.00")
    pdf = pikepdf.new()
    _add_full_page_image(pdf, jpeg_data)
    buf = io.BytesIO()
    pdf.save(buf)
    return buf.getvalue()


@pytest.fixture(scope="module", autouse=True)
def _require_ocr():
    pytest.importorskip("pytesseract")
    pytest.importorskip("pdfplumber")


class TestTextOcrCrosscheck:
    def test_hidden_mismatched_text_layer_flags(self):
        """Acceptance: an edited/hidden text layer over an unchanged raster
        must flag."""
        result = run(build_scanned_with_hidden_mismatched_text(), page_index=0)
        assert result is not None
        assert result.module == "pdf.text_ocr_crosscheck"
        assert result.forgery_method == ForgeryMethod.DIRECT_OBJECT_EDITING
        assert result.evidence.tag == "METADATA_FLAG"
        flag = result.evidence.metadata_flag
        assert flag["coherent"] is False
        assert flag["similarity"] < 0.45
        assert result.sub_score > 0.0
        assert result.confidence > 0.5  # OCR was reliable, not indeterminate
        assert result.deterministic

    def test_clean_native_pdf_does_not_flag(self):
        """Acceptance: a clean native PDF (text layer matches its own
        render) must not flag."""
        result = run(build_clean_native_text_pdf(), page_index=0)
        assert result is not None
        flag = result.evidence.metadata_flag
        assert flag["coherent"] is True
        assert result.sub_score == 0.0

    def test_clean_scanned_pdf_does_not_flag(self):
        """Acceptance: a clean scanned PDF (no text layer at all) must not
        flag -- there's nothing to cross-check, so the module emits nothing
        (None), not a false 'coherent' claim about a comparison that never
        happened."""
        result = run(build_clean_scanned_pdf(), page_index=0)
        assert result is None

    def test_out_of_range_page_index_is_noop(self):
        result = run(build_clean_native_text_pdf(), page_index=5)
        assert result is None

    def test_low_ocr_confidence_is_indeterminate_not_a_confident_flag(self):
        """The B8 lesson: a garbled OCR read must not manufacture a
        confident tamper flag. coherent must be None (indeterminate),
        never True or False, and sub_score must stay 0."""
        result = run(build_noisy_low_confidence_pdf(), page_index=0)
        assert result is not None
        flag = result.evidence.metadata_flag
        assert flag["coherent"] is None
        assert "indeterminate" in flag["observed"]
        assert result.sub_score == 0.0
        assert result.confidence < 0.3  # low-confidence marker, not a real vote

    def test_corrupt_pdf_errors_gracefully(self):
        """Invariant #7: a module failure is recorded, not raised."""
        result = run(b"not a pdf at all", page_index=0)
        assert result is not None
        assert result.error is not None
        assert result.sub_score == 0.0
        assert result.confidence == 0.0


class TestOrchestratorWiring:
    """The module is wired into run_pdf_structural per-page (not gated by
    document_level), and a None return doesn't corrupt the results list."""

    def test_runs_per_page_and_none_is_dropped(self):
        from fdp.pipelines.pdf_structural import run_pdf_structural

        results, _handoffs = run_pdf_structural(
            build_clean_scanned_pdf(), page_index=0, document_level=True
        )
        assert all(r is not None for r in results)
        assert not any(r.module == "pdf.text_ocr_crosscheck" for r in results)

    def test_fires_on_the_mismatch_fixture_via_orchestrator(self):
        from fdp.pipelines.pdf_structural import run_pdf_structural

        results, _handoffs = run_pdf_structural(
            build_scanned_with_hidden_mismatched_text(), page_index=0, document_level=True
        )
        matches = [r for r in results if r.module == "pdf.text_ocr_crosscheck"]
        assert len(matches) == 1
        assert matches[0].evidence.metadata_flag["coherent"] is False
