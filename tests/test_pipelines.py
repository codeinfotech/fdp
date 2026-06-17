"""
Phase 3 — Deterministic (CPU) pipeline modules (ARCHITECTURE.md §9.1–9.3,
§10.1–10.2 inputs).

Covers: PDF structural forensics against a REAL incrementally-edited PDF
(BYTE_OBJECT_RANGE + REVISION_CHAIN + METADATA_FLAG + SIGNATURE_FLAG), the
embedded-image handoff, ELA on a real tampered JPEG, EXIF and PNG-chunk
metadata checks, perceptual hashing, content extraction, the verbatim-naming
guard over every emitted result, and the API flow surfacing it all.
"""

from __future__ import annotations

import io

import pytest
from PIL import Image

from fdp.pipelines.common.content_extract import (
    extract_content,
    npi_checksum_valid,
    parse_fields,
)
from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.common.perceptual_hash import (
    compute_hashes,
    hamming_distance,
    is_reuse_hit,
)
from fdp.pipelines.jpeg import run_jpeg_cpu
from fdp.pipelines.pdf_structural import run_pdf_structural
from fdp.pipelines.pdf_structural.embedded_images import extract_page_images
from fdp.pipelines.png import run_png_cpu
from fdp.schemas.methods import ALL_FORGERY_METHODS, ForgeryMethod
from fdp.store.blobs import LocalBlobStore
from tests.fixture_builders import (
    FIXTURES,
    build_clean_jpeg,
    build_edited_pdf,
    build_suspicious_png,
    build_tampered_jpeg,
)


@pytest.fixture(scope="module")
def edited_pdf() -> bytes:
    return build_edited_pdf()


@pytest.fixture(scope="module")
def clean_jpeg() -> bytes:
    return build_clean_jpeg()


@pytest.fixture(scope="module")
def tampered_jpeg() -> bytes:
    return build_tampered_jpeg()


@pytest.fixture(scope="module")
def suspicious_png() -> bytes:
    return build_suspicious_png()


@pytest.fixture
def ctx(tmp_path) -> PipelineContext:
    return PipelineContext(
        job_id="test", page_index=0, source_kind="native_image",
        blob_store=LocalBlobStore(tmp_path),
    )


def _by_module(results, name):
    return [r for r in results if r.module == name]


# ---------------------------------------------------------------------------
# PDF structural pipeline (§9.1)
# ---------------------------------------------------------------------------

def test_edited_pdf_fires_all_structural_signals(edited_pdf):
    results, _ = run_pdf_structural(edited_pdf, 0, document_level=True)
    assert all(r.error is None for r in results)
    tags = {r.evidence.tag for r in results}
    assert {"BYTE_OBJECT_RANGE", "REVISION_CHAIN", "METADATA_FLAG",
            "SIGNATURE_FLAG"} <= tags


def test_object_tree_flags_changed_objects_with_page_and_coords(edited_pdf):
    results, _ = run_pdf_structural(edited_pdf, 0, document_level=True)
    (result,) = _by_module(results, "pdf.object_tree")
    assert result.forgery_method == ForgeryMethod.DIRECT_OBJECT_EDITING
    assert result.sub_score >= 0.6
    entries = result.evidence.byte_object_range
    assert entries
    page_linked = [e for e in entries if e["page"] == 0]
    assert page_linked  # the edited page object / annotation maps to page 0
    assert any(e["coords"] for e in page_linked)  # annotation /Rect
    assert all(e["byte_end"] > e["byte_start"] >= 0 for e in entries)


def test_xref_revisions_counts_the_extra_save_round(edited_pdf):
    results, _ = run_pdf_structural(edited_pdf, 0, document_level=True)
    (result,) = _by_module(results, "pdf.xref_revisions")
    chain = result.evidence.revision_chain
    assert chain["xref_revisions"] == 2
    assert chain["expected_revisions"] == 1
    assert chain["changed_objects"]
    assert result.sub_score > 0.4


def test_clean_pdf_is_quiet():
    data = (FIXTURES / "sample.pdf").read_bytes()
    results, _ = run_pdf_structural(data, 0, document_level=True)
    for module in ("pdf.object_tree", "pdf.xref_revisions"):
        (result,) = _by_module(results, module)
        assert result.sub_score == 0.0


def test_plausible_text_boxes_picks_rightmost_word_in_pdf_space():
    """§6.6: pdfplumber fallback puts the box on the page's rightmost real word
    (a number/amount — the plausible tamper target), in PDF user space."""
    import pdfplumber
    from fdp.pipelines.pdf_structural.object_tree import _plausible_text_boxes

    data = (FIXTURES / "discharge_13pg.pdf").read_bytes()
    boxes = _plausible_text_boxes(data)
    assert 0 in boxes

    with pdfplumber.open(io.BytesIO(data)) as pdf:
        page = pdf.pages[0]
        rm = max(page.extract_words(), key=lambda w: w["x1"])
        h = float(page.height)
        expected = [float(rm["x0"]), h - float(rm["top"]),
                    float(rm["x1"]), h - float(rm["bottom"])]
    assert boxes[0] == pytest.approx(expected)


def test_object_tree_uses_text_box_when_object_has_no_rect():
    """A native-text content edit carries no /Rect → coords come from a real
    word box so the overlay box sits on the page (not on arbitrary numbers)."""
    import io as _io

    from pypdf import PdfWriter

    base = (FIXTURES / "discharge_13pg.pdf").read_bytes()
    writer = PdfWriter(_io.BytesIO(base), incremental=True)
    writer.add_metadata({"/Producer": "edited"})
    out = _io.BytesIO()
    writer.write(out)
    forged = out.getvalue()

    results, _ = run_pdf_structural(forged, 0, document_level=True)
    (result,) = _by_module(results, "pdf.object_tree")
    # The incremental edit touches page objects (no /Rect of their own); each
    # such page-linked entry gets a real word-box coord from the pdfplumber
    # fallback so the overlay box sits on the page.
    with_coords = [e for e in (result.evidence.byte_object_range or [])
                   if e["page"] is not None and e["coords"]]
    assert with_coords, "expected at least one page-linked box with coords"
    for e in with_coords:
        assert len(e["coords"]) == 4
        assert e["width_pt"] and e["height_pt"]


def test_metadata_regex_timestamp_incoherence(edited_pdf):
    results, _ = run_pdf_structural(edited_pdf, 0, document_level=True)
    timestamp = next(
        r for r in _by_module(results, "pdf.metadata_regex")
        if r.forgery_method == ForgeryMethod.METADATA_MANIPULATION
    )
    flag = timestamp.evidence.metadata_flag
    assert flag["coherent"] is False
    assert "ModDate earlier than CreationDate" in flag["observed"]
    assert "timezone mismatch" in flag["observed"]
    assert timestamp.sub_score >= 0.6


def test_metadata_regex_producer_identity_forgery(edited_pdf):
    results, _ = run_pdf_structural(edited_pdf, 0, document_level=True)
    producer = next(
        r for r in _by_module(results, "pdf.metadata_regex")
        if r.forgery_method == ForgeryMethod.PRODUCER_TOOL_IDENTITY_FORGERY
    )
    flag = producer.evidence.metadata_flag
    assert "Word" in flag["claimed"]
    assert flag["coherent"] is False  # claimed Word, fingerprint says qpdf
    assert producer.sub_score > 0.5


def test_signature_module_reports_unsigned(edited_pdf):
    results, _ = run_pdf_structural(edited_pdf, 0, document_level=True)
    (result,) = _by_module(results, "pdf.signature")
    flag = result.evidence.signature_flag
    assert flag == {"signed": False, "valid": False, "changed_after_sign": False}
    assert result.sub_score == 0.0


def test_module_error_never_fails_the_pipeline():
    # Garbage that pikepdf cannot open: modules that parse the PDF error
    # gracefully (invariant #7), the rest still run, nothing raises, and the
    # orchestrator returns a full result set.
    results, handoffs = run_pdf_structural(b"%PDF-1.4 garbage", 0, document_level=True)
    assert len(results) >= 4
    errored = [r for r in results if r.error is not None]
    assert errored  # pikepdf-backed modules recorded their failure
    assert all(r.confidence == 0.0 for r in errored)
    assert handoffs == []


def test_embedded_image_handoff_routes_by_codec():
    # scanned.pdf wraps a JPEG (DCTDecode): the handoff must extract the
    # ORIGINAL bitstream (starts with JPEG magic — never re-encoded).
    data = (FIXTURES / "scanned.pdf").read_bytes()
    handoffs = extract_page_images(data, 0)
    assert handoffs
    for handoff in handoffs:
        assert handoff.codec in ("jpeg", "png")
        if handoff.codec == "jpeg":
            assert handoff.payload.startswith(b"\xff\xd8\xff")
        else:
            assert handoff.payload.startswith(b"\x89PNG")


# ---------------------------------------------------------------------------
# JPEG CPU modules (§9.2)
# ---------------------------------------------------------------------------

def test_ela_flags_tampered_region_and_saves_mask(tampered_jpeg, clean_jpeg, ctx):
    (tampered, _) = run_jpeg_cpu(tampered_jpeg, ctx)
    (clean, _) = run_jpeg_cpu(clean_jpeg, ctx)
    assert tampered.forgery_method == ForgeryMethod.DIRECT_PIXEL_EDIT_RESAVE
    assert tampered.evidence.tag == "PIXEL_MASK"
    assert tampered.sub_score > 0.3
    assert clean.sub_score <= 0.1
    assert tampered.sub_score > clean.sub_score
    # The mask is a real PNG artifact in the blob store.
    mask_bytes = ctx.blob_store.get(tampered.evidence.pixel_mask_uri)
    with Image.open(io.BytesIO(mask_bytes)) as mask:
        assert mask.size == Image.open(io.BytesIO(tampered_jpeg)).size


def test_ela_confidence_drops_with_recompression(ctx):
    # §9.2: low-quality (laundered) inputs self-downweight.
    with Image.open(io.BytesIO(build_clean_jpeg())) as img:
        low = io.BytesIO()
        img.convert("RGB").save(low, format="JPEG", quality=55)
    (low_result, _) = run_jpeg_cpu(low.getvalue(), ctx)
    (high_result, _) = run_jpeg_cpu(build_tampered_jpeg(), ctx)  # saved q95
    assert low_result.confidence < high_result.confidence


def test_exif_editor_software_flagged(ctx):
    img = Image.new("RGB", (64, 64), (200, 200, 200))
    exif = Image.Exif()
    exif[0x0131] = "Adobe Photoshop 25.0"  # Software
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", exif=exif)
    results = run_jpeg_cpu(buffer.getvalue(), ctx)
    (result,) = [r for r in results if r.module == "jpeg.exif_metadata"]
    flag = result.evidence.metadata_flag
    assert flag["coherent"] is False
    assert "Photoshop" in flag["observed"]
    assert result.sub_score >= 0.5
    # The Noiseprint++ cross-check is a stub: defers to the gpu pipeline.
    assert flag["noiseprint_crosscheck"]["status"] == "pending_gpu_pipeline"


def test_exif_absent_lowers_confidence(clean_jpeg, ctx):
    results = run_jpeg_cpu(clean_jpeg, ctx)
    (result,) = [r for r in results if r.module == "jpeg.exif_metadata"]
    assert result.evidence.metadata_flag["coherent"] is True
    assert result.confidence <= 0.3  # nothing to cross-check


# ---------------------------------------------------------------------------
# PNG CPU module (§9.3)
# ---------------------------------------------------------------------------

def test_png_chunk_claims_flagged(suspicious_png, ctx):
    (result,) = run_png_cpu(suspicious_png, ctx)
    assert result.forgery_method == ForgeryMethod.PNG_CHUNK_TAMPERING
    flag = result.evidence.metadata_flag
    assert flag["coherent"] is False
    assert "Photoshop" in flag["observed"]
    assert "Creation Time" in flag["observed"]  # claimed creation after tIME
    assert result.sub_score >= 0.5


def test_png_clean_chunks_coherent(ctx):
    (result,) = run_png_cpu((FIXTURES / "sample.png").read_bytes(), ctx)
    assert result.evidence.metadata_flag["coherent"] is True
    assert result.sub_score == 0.0


def test_png_crc_corruption_detected(suspicious_png, ctx):
    # Flip a byte inside the Software tEXt chunk body WITHOUT fixing the CRC —
    # the signature of a direct binary chunk edit.
    corrupted = bytearray(suspicious_png)
    offset = corrupted.find(b"Photoshop")
    corrupted[offset] ^= 0xFF
    (result,) = run_png_cpu(bytes(corrupted), ctx)
    flag = result.evidence.metadata_flag
    assert "CRC mismatch" in flag["observed"]
    assert result.sub_score >= 0.6


# ---------------------------------------------------------------------------
# Shared: perceptual hashing (§10.1) + content extraction (§10.2)
# ---------------------------------------------------------------------------

def test_perceptual_hash_reuse_detection(clean_jpeg):
    original = compute_hashes(clean_jpeg)
    # The fraud case: the SAME page photo recompressed and resubmitted.
    with Image.open(io.BytesIO(clean_jpeg)) as img:
        recompressed = io.BytesIO()
        img.convert("RGB").save(recompressed, format="JPEG", quality=60)
    resubmitted = compute_hashes(recompressed.getvalue())
    assert hamming_distance(original.phash, resubmitted.phash) <= 4
    assert is_reuse_hit(original, resubmitted)

    different = compute_hashes((FIXTURES / "sample.png").read_bytes())
    assert not is_reuse_hit(original, different)


def test_npi_checksum():
    assert npi_checksum_valid("1234567893")  # Luhn-valid with 80840 prefix
    assert not npi_checksum_valid("1234567890")
    assert not npi_checksum_valid("123456789")


def test_parse_fields_extracts_structured_data():
    text = (
        "Invoice 2026-05-03\nConsultation $180.00\nTotal: $1,200.00\n"
        "Provider NPI: 1234567893\nDue 06/15/2026"
    )
    amounts, dates, provider_ids = parse_fields(text)
    assert "180.00" in amounts and "1200.00" in amounts
    assert "2026-05-03" in dates and "06/15/2026" in dates
    assert provider_ids == ["1234567893"]


def test_extract_content_pdf_text_layer(edited_pdf):
    content = extract_content(edited_pdf, "application/pdf")
    assert content.engine == "pdf_text_layer"
    assert content.raw_text.strip()


def test_extract_content_image_ocr(tampered_jpeg):
    content = extract_content(tampered_jpeg, "image/jpeg")
    # PaddleOCR or Tesseract when available; engine "none" (empty fields, no
    # crash) is the documented degradation when neither is installed.
    assert content.engine in ("paddleocr", "tesseract", "none")
    if content.engine != "none":
        assert content.raw_text.strip()


# ---------------------------------------------------------------------------
# Verbatim-naming guard over everything Phase 3 emits (CLAUDE.md invariant #1)
# ---------------------------------------------------------------------------

def test_all_emitted_methods_are_frozen_verbatim(
    edited_pdf, tampered_jpeg, suspicious_png, ctx
):
    pdf_results, _ = run_pdf_structural(edited_pdf, 0, document_level=True)
    emitted = (
        pdf_results
        + run_jpeg_cpu(tampered_jpeg, ctx)
        + run_png_cpu(suspicious_png, ctx)
    )
    assert emitted
    for result in emitted:
        assert result.forgery_method in ALL_FORGERY_METHODS, result.module


# ---------------------------------------------------------------------------
# API flow: POST → pipelines run → module results + evidence index (§5, §6)
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from fdp.api.app import app

    return TestClient(app)


@pytest.fixture
def auth():
    from fdp.config import settings

    return {"X-FDP-Key": settings.api_key}


def _post(client, auth, data: bytes, filename: str) -> str:
    response = client.post(
        "/v1/documents", headers=auth,
        files={"file": (filename, data, "application/octet-stream")},
    )
    assert response.status_code == 202
    return response.json()["job_id"]


def test_api_edited_pdf_full_structural_evidence(client, auth, edited_pdf):
    job_id = _post(client, auth, edited_pdf, "claim.pdf")

    modules = client.get(f"/v1/documents/{job_id}/modules", headers=auth).json()
    names = {m["module"] for m in modules["module_results"]}
    assert {"pdf.object_tree", "pdf.xref_revisions", "pdf.metadata_regex",
            "pdf.signature"} <= names

    result = client.get(f"/v1/documents/{job_id}", headers=auth).json()
    index = result["evidence_index"]
    assert index["BYTE_OBJECT_RANGE"]
    assert index["REVISION_CHAIN"][0]["xref_revisions"] == 2
    assert any(not flag["coherent"] for flag in index["METADATA_FLAG"])
    assert index["SIGNATURE_FLAG"]

    audit = client.get(f"/v1/documents/{job_id}/audit", headers=auth).json()
    events = {e["event_type"] for e in audit["events"]}
    assert "pipeline.pdf.module" in events


def test_api_tampered_jpeg_yields_ela_mask(client, auth, tampered_jpeg):
    from fdp.store.blobs import get_blob_store

    job_id = _post(client, auth, tampered_jpeg, "receipt.jpg")

    result = client.get(f"/v1/documents/{job_id}", headers=auth).json()
    masks = result["evidence_index"]["PIXEL_MASK"]
    assert masks and (masks[0].startswith("local://") or masks[0].startswith("s3://"))
    mask_bytes = get_blob_store().get(masks[0])
    assert mask_bytes.startswith(b"\x89PNG")

    modules = client.get(f"/v1/documents/{job_id}/modules", headers=auth).json()
    ela = next(m for m in modules["module_results"] if m["module"] == "jpeg.ela")
    assert ela["sub_score"] > 0.3


def test_api_pdf_with_embedded_image_hands_off_to_image_pipeline(client, auth):
    # scanned.pdf routes its page image via the loophole; the jpeg pipeline
    # must then run ELA on the extracted ORIGINAL stream.
    job_id = _post(client, auth, (FIXTURES / "scanned.pdf").read_bytes(), "scan.pdf")
    modules = client.get(f"/v1/documents/{job_id}/modules", headers=auth).json()
    names = {m["module"] for m in modules["module_results"]}
    assert "jpeg.ela" in names or "png.chunk_metadata" in names
