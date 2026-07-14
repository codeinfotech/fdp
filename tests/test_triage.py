"""
Phase 2 — Triage routing matrix (ARCHITECTURE.md §8, §11).

Covers: native PDF, scanned PDF (DCTDecode loophole), mixed-media split,
native JPEG, native PNG, TIFF reject, zero-byte reject, encrypted PDF reject,
extension-mismatch flag — plus polyglot, owner-locked, active content,
oversize, FlateDecode loophole, the no-re-encode invariant, and the API flow
(202 → poll → RoutingPlan + audit chain).
"""

from __future__ import annotations

import io

import pikepdf
import pytest
from PIL import Image

from fdp.schemas.methods import (
    FLAG_ACTIVE_CONTENT,
    FLAG_EXTENSION_MISMATCH,
    FLAG_OWNER_LOCKED_PDF,
    FLAG_POLYGLOT,
    FLAG_SCANNED_STRUCTURAL_BYPASS,
)
from fdp.store.blobs import LocalBlobStore
from fdp.triage.format_detect import detect_format
from fdp.triage.router import (
    MIXED_MEDIA_SPLIT_NOTE,
    SCANNED_PDF_LOOPHOLE_NOTE,
    run_triage,
)

# ---------------------------------------------------------------------------
# Fixture builders — small but real files
# ---------------------------------------------------------------------------

PAGE_SIZE = (612, 792)


def jpeg_bytes(size: tuple[int, int] = (64, 48)) -> bytes:
    img = Image.new("RGB", size)
    img.putdata([(x % 256, y % 256, (x * y) % 256)
                 for y in range(size[1]) for x in range(size[0])])
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def png_bytes(size: tuple[int, int] = (64, 48)) -> bytes:
    img = Image.new("RGB", size, (10, 120, 240))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def tiff_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (1, 2, 3)).save(buf, format="TIFF")
    return buf.getvalue()


def _add_text_page(pdf: pikepdf.Pdf, text: str = "INVOICE TOTAL $123.45") -> None:
    page = pdf.add_blank_page(page_size=PAGE_SIZE)
    font = pikepdf.Dictionary(
        Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica
    )
    page.obj["/Resources"] = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=font))
    content = f"BT /F1 24 Tf 72 700 Td ({text}) Tj ET".encode()
    page.obj["/Contents"] = pdf.make_stream(content)


def _add_image_page(pdf: pikepdf.Pdf, codec: str = "jpeg") -> bytes:
    """Add a flat full-page-image page; returns the embedded image bytes."""
    page = pdf.add_blank_page(page_size=PAGE_SIZE)
    xobj = pikepdf.Stream(pdf, b"")
    xobj["/Type"] = pikepdf.Name.XObject
    xobj["/Subtype"] = pikepdf.Name.Image
    xobj["/ColorSpace"] = pikepdf.Name.DeviceRGB
    xobj["/BitsPerComponent"] = 8
    if codec == "jpeg":
        data = jpeg_bytes()
        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
        xobj["/Width"] = width
        xobj["/Height"] = height
        xobj.write(data, filter=pikepdf.Name.DCTDecode)
        embedded = data
    else:  # lossless: raw RGB rows, flate-compressed on save
        width, height = 32, 24
        xobj["/Width"] = width
        xobj["/Height"] = height
        raw = bytes((x * 7) % 256 for x in range(width * height * 3))
        xobj.write(raw)
        embedded = raw
    page.obj["/Resources"] = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=xobj))
    cm = f"q {PAGE_SIZE[0]} 0 0 {PAGE_SIZE[1]} 0 0 cm /Im0 Do Q".encode()
    page.obj["/Contents"] = pdf.make_stream(cm)
    return embedded


def _save(pdf: pikepdf.Pdf, **kwargs) -> bytes:
    buf = io.BytesIO()
    pdf.save(buf, **kwargs)
    return buf.getvalue()


def native_pdf_bytes(pages: int = 2) -> bytes:
    pdf = pikepdf.new()
    for i in range(pages):
        _add_text_page(pdf, f"Page {i} — claim line items")
    return _save(pdf)


def scanned_pdf_bytes(codec: str = "jpeg") -> tuple[bytes, bytes]:
    pdf = pikepdf.new()
    embedded = _add_image_page(pdf, codec=codec)
    return _save(pdf), embedded


def mixed_pdf_bytes() -> bytes:
    pdf = pikepdf.new()
    _add_text_page(pdf, "Native text page")
    _add_image_page(pdf, codec="jpeg")
    return _save(pdf)


def encrypted_pdf_bytes(user_password: str = "secret") -> bytes:
    pdf = pikepdf.new()
    _add_text_page(pdf)
    return _save(pdf, encryption=pikepdf.Encryption(user=user_password, owner="owner-pw"))


def owner_locked_pdf_bytes() -> bytes:
    pdf = pikepdf.new()
    _add_text_page(pdf)
    return _save(pdf, encryption=pikepdf.Encryption(user="", owner="owner-pw"))


def active_content_pdf_bytes() -> bytes:
    pdf = pikepdf.new()
    _add_text_page(pdf)
    js = pdf.make_stream(b"app.alert('never run');")
    pdf.Root["/OpenAction"] = pikepdf.Dictionary(
        S=pikepdf.Name.JavaScript, JS=js
    )
    return _save(pdf)


def polyglot_jpeg_bytes() -> bytes:
    """A valid JPEG carrying a %PDF- header inside a COM segment in the first 1KB."""
    data = jpeg_bytes()
    assert data[2:4] == b"\xff\xe0"  # APP0/JFIF
    app0_end = 4 + int.from_bytes(data[4:6], "big")
    payload = b"%PDF-1.4 polyglot"
    com = b"\xff\xfe" + (len(payload) + 2).to_bytes(2, "big") + payload
    return data[:app0_end] + com + data[app0_end:]


@pytest.fixture
def blob_store(tmp_path):
    return LocalBlobStore(root=tmp_path)


def triage(data: bytes, filename: str, blob_store) -> object:
    uri = blob_store.put("original", data)
    return run_triage("job_test", data, filename, uri, blob_store)


# ---------------------------------------------------------------------------
# Format detection unit tests (§8.1)
# ---------------------------------------------------------------------------

def test_detect_format_never_trusts_extension():
    detection = detect_format(png_bytes(), "invoice.pdf")
    assert detection.true_format == "image/png"
    assert detection.extension_mismatch
    assert detection.claimed_extension == ".pdf"


def test_detect_format_unsupported_matrix():
    assert detect_format(tiff_bytes()).unsupported == "tiff"
    assert detect_format(b"RIFF\x10\x00\x00\x00WEBPVP8 ").unsupported == "webp"
    assert detect_format(b"\x00\x00\x00\x18ftypheic" + b"\x00" * 16).unsupported == "heic"


def test_detect_format_polyglot():
    detection = detect_format(polyglot_jpeg_bytes(), "photo.jpg")
    assert detection.true_format == "image/jpeg"  # routed by primary header
    assert detection.polyglot


# ---------------------------------------------------------------------------
# Routing matrix (§8.2–8.3)
# ---------------------------------------------------------------------------

def test_native_pdf_routes_to_pdf_pipeline(blob_store):
    outcome = triage(native_pdf_bytes(pages=2), "doc.pdf", blob_store)
    assert outcome.rejection is None
    assert outcome.true_format == "application/pdf"
    entries = outcome.plan.entries
    assert len(entries) == 2
    for i, entry in enumerate(entries):
        assert entry.page_index == i
        assert entry.source_kind == "native_text"
        assert entry.target_pipeline == "pdf"
        assert entry.queue == "cpu"  # deterministic structural work → cpu queue


def test_scanned_pdf_dct_loophole(blob_store):
    """SCANNED-PDF LOOPHOLE: DCTDecode wrapper bypasses structural analysis → JPEG pipeline."""
    pdf_data, embedded_jpeg = scanned_pdf_bytes(codec="jpeg")
    outcome = triage(pdf_data, "scan.pdf", blob_store)
    assert outcome.rejection is None
    assert outcome.true_format == "application/pdf"
    [entry] = outcome.plan.entries
    assert entry.source_kind == "scanned_image"  # synthesis: no structural signal
    assert entry.target_pipeline == "jpeg"
    assert entry.queue == "gpu"
    assert SCANNED_PDF_LOOPHOLE_NOTE in outcome.plan.notes

    # HARD INVARIANT #2: the extracted payload is the ORIGINAL embedded JPEG
    # bitstream, byte for byte — never re-encoded.
    extracted = blob_store.get(entry.payload_uri)
    assert extracted == embedded_jpeg


def test_scanned_pdf_flate_routes_to_png_pipeline(blob_store):
    pdf_data, _ = scanned_pdf_bytes(codec="flate")
    outcome = triage(pdf_data, "scan.pdf", blob_store)
    [entry] = outcome.plan.entries
    assert entry.source_kind == "scanned_image"
    assert entry.target_pipeline == "png"  # FlateDecode/lossless → PNG pipeline
    assert entry.queue == "gpu"
    extracted = blob_store.get(entry.payload_uri)
    assert extracted.startswith(b"\x89PNG\r\n\x1a\n")  # lossless repack


def test_mixed_media_pdf_split(blob_store):
    """MIXED-MEDIA SPLIT: per-page routing — text page → pdf/cpu, image page → jpeg/gpu."""
    outcome = triage(mixed_pdf_bytes(), "mixed.pdf", blob_store)
    assert outcome.rejection is None
    text_entry, image_entry = outcome.plan.entries
    assert (text_entry.page_index, text_entry.source_kind) == (0, "native_text")
    assert (text_entry.target_pipeline, text_entry.queue) == ("pdf", "cpu")
    assert (image_entry.page_index, image_entry.source_kind) == (1, "scanned_image")
    assert (image_entry.target_pipeline, image_entry.queue) == ("jpeg", "gpu")
    assert MIXED_MEDIA_SPLIT_NOTE in outcome.plan.notes


def test_native_jpeg(blob_store):
    outcome = triage(jpeg_bytes(), "photo.jpg", blob_store)
    assert outcome.rejection is None
    assert outcome.true_format == "image/jpeg"
    [entry] = outcome.plan.entries
    assert entry.source_kind == "native_image"
    assert (entry.target_pipeline, entry.queue) == ("jpeg", "gpu")
    # original bytes pass through untouched (invariant #2)
    assert blob_store.get(entry.payload_uri) == jpeg_bytes()


def test_native_png(blob_store):
    outcome = triage(png_bytes(), "shot.png", blob_store)
    assert outcome.true_format == "image/png"
    [entry] = outcome.plan.entries
    assert entry.source_kind == "native_image"
    assert (entry.target_pipeline, entry.queue) == ("png", "gpu")


# ---------------------------------------------------------------------------
# Terminal REJECT states (§11)
# ---------------------------------------------------------------------------

def test_tiff_rejected(blob_store):
    outcome = triage(tiff_bytes(), "scan.tiff", blob_store)
    assert outcome.rejection.reason == "unsupported_format:tiff"
    assert outcome.plan is None


def test_zero_byte_rejected(blob_store):
    outcome = triage(b"", "empty.pdf", blob_store)
    assert outcome.rejection.reason == "corrupted_or_zero_byte"


def test_garbage_bytes_rejected(blob_store):
    outcome = triage(b"this is not any known file format", "junk.pdf", blob_store)
    assert outcome.rejection.reason == "corrupted_or_zero_byte"


def test_encrypted_pdf_rejected(blob_store):
    outcome = triage(encrypted_pdf_bytes(), "locked.pdf", blob_store)
    assert outcome.rejection.reason == "encrypted_pdf"


def test_file_too_large_rejected(blob_store, monkeypatch):
    from fdp.config import settings

    monkeypatch.setattr(settings, "max_bytes", 100)
    outcome = triage(jpeg_bytes(), "big.jpg", blob_store)
    assert outcome.rejection.reason == "file_too_large"


def test_resource_limit_pixel_bomb(blob_store, monkeypatch):
    from fdp.config import settings

    monkeypatch.setattr(settings, "max_pixels", 1000)
    outcome = triage(jpeg_bytes(size=(64, 48)), "bomb.jpg", blob_store)
    assert outcome.rejection.reason == "resource_limit"


def test_truncated_jpeg_rejected(blob_store):
    outcome = triage(jpeg_bytes()[:40], "broken.jpg", blob_store)
    assert outcome.rejection.reason == "corrupted_or_zero_byte"


# ---------------------------------------------------------------------------
# Non-terminal flags (§8.1, §8.4 / §11)
# ---------------------------------------------------------------------------

def _flag_methods(outcome) -> set[str]:
    return {flag.forgery_method for flag in outcome.flags}


def test_extension_mismatch_flagged_and_routed_by_true_format(blob_store):
    outcome = triage(png_bytes(), "invoice.pdf", blob_store)  # PNG magic, .pdf ext
    assert outcome.rejection is None
    assert outcome.true_format == "image/png"
    assert outcome.plan.entries[0].target_pipeline == "png"  # routed by TRUE format
    assert FLAG_EXTENSION_MISMATCH in _flag_methods(outcome)
    [flag] = [f for f in outcome.flags if f.forgery_method == FLAG_EXTENSION_MISMATCH]
    assert flag.evidence.tag == "METADATA_FLAG"
    assert flag.deterministic
    assert flag.evidence.metadata_flag["coherent"] is False


def test_polyglot_flagged(blob_store):
    outcome = triage(polyglot_jpeg_bytes(), "photo.jpg", blob_store)
    assert outcome.rejection is None
    assert outcome.plan.entries[0].target_pipeline == "jpeg"  # primary header wins
    assert FLAG_POLYGLOT in _flag_methods(outcome)


def test_owner_locked_pdf_proceeds_with_flag(blob_store):
    outcome = triage(owner_locked_pdf_bytes(), "locked.pdf", blob_store)
    assert outcome.rejection is None  # readable with empty password → proceed
    assert FLAG_OWNER_LOCKED_PDF in _flag_methods(outcome)


def test_active_content_flagged_never_executed(blob_store):
    outcome = triage(active_content_pdf_bytes(), "js.pdf", blob_store)
    assert outcome.rejection is None
    assert FLAG_ACTIVE_CONTENT in _flag_methods(outcome)
    assert any("never executed" in note for note in outcome.plan.notes)


def test_scanned_pdf_loophole_flags_structural_bypass(blob_store):
    """ROADMAP A3: a page routed via the scanned-PDF loophole must flag that
    structural forensics was never available for it, so fusion sees "structure
    was bypassed" explicitly instead of inferring a clean structural pass from
    the mere absence of PDF modules."""
    pdf_data, _ = scanned_pdf_bytes(codec="jpeg")
    outcome = triage(pdf_data, "scan.pdf", blob_store)
    assert FLAG_SCANNED_STRUCTURAL_BYPASS in _flag_methods(outcome)
    [flag] = [f for f in outcome.flags if f.forgery_method == FLAG_SCANNED_STRUCTURAL_BYPASS]
    assert flag.evidence.tag == "METADATA_FLAG"
    assert flag.page_index == 0
    assert flag.deterministic
    assert flag.evidence.metadata_flag["coherent"] is False


def test_mixed_media_only_scanned_page_flags_structural_bypass(blob_store):
    """The native-text page (real PDF structure available) must NOT get the
    bypass flag; only the embedded-image page that skipped structural
    forensics does — and at the correct page_index."""
    outcome = triage(mixed_pdf_bytes(), "mixed.pdf", blob_store)
    bypass_flags = [f for f in outcome.flags if f.forgery_method == FLAG_SCANNED_STRUCTURAL_BYPASS]
    assert len(bypass_flags) == 1
    assert bypass_flags[0].page_index == 1  # the embedded-image page, not page 0


def test_native_pdf_no_structural_bypass_flag(blob_store):
    """A fully native PDF (real structure throughout) must never emit the
    bypass flag — it only means something on the loophole/mixed paths."""
    outcome = triage(native_pdf_bytes(pages=2), "doc.pdf", blob_store)
    assert FLAG_SCANNED_STRUCTURAL_BYPASS not in _flag_methods(outcome)


# ---------------------------------------------------------------------------
# API flow: POST → 202 → poll → RoutingPlan + audit chain (§6)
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
    body = response.json()
    assert body["status_url"] == f"/v1/documents/{body['job_id']}"
    return body["job_id"]


def test_api_requires_key(client):
    assert client.post("/v1/documents").status_code == 401
    assert client.post(
        "/v1/documents", headers={"X-FDP-Key": "wrong"},
        files={"file": ("a.pdf", b"x", "application/pdf")},
    ).status_code == 403


def test_api_post_poll_native_pdf(client, auth):
    job_id = _post(client, auth, native_pdf_bytes(), "claim.pdf")

    result = client.get(f"/v1/documents/{job_id}", headers=auth).json()
    # eager mode runs the whole chain inline: triage → pipelines → synthesis
    # (Phase 4), so the job reaches a terminal analytical state immediately.
    assert result["status"] in {"completed", "needs_review"}
    assert result["true_format"] == "application/pdf"
    assert result["rejection"] is None
    assert result["audit_ref"] == f"audit_{job_id}_root"

    plan = client.get(f"/v1/documents/{job_id}/routing-plan", headers=auth).json()
    assert all(e["target_pipeline"] == "pdf" and e["queue"] == "cpu" for e in plan["entries"])

    audit = client.get(f"/v1/documents/{job_id}/audit", headers=auth).json()
    event_types = [e["event_type"] for e in audit["events"]]
    assert event_types[0] == "job.created"
    assert "triage.routed" in event_types
    # eager mode: the Phase 3 PDF structural modules already ran and logged
    assert "pipeline.pdf.module" in event_types

    # hash chain is linked
    events = audit["events"]
    assert events[0]["prev_hash"] == "genesis"
    for prev, cur in zip(events, events[1:]):
        assert cur["prev_hash"] == prev["hash"]


def test_api_post_poll_scanned_pdf_loophole(client, auth):
    pdf_data, _ = scanned_pdf_bytes(codec="jpeg")
    job_id = _post(client, auth, pdf_data, "scan.pdf")
    plan = client.get(f"/v1/documents/{job_id}/routing-plan", headers=auth).json()
    [entry] = plan["entries"]
    assert entry["source_kind"] == "scanned_image"
    assert entry["target_pipeline"] == "jpeg"
    assert entry["queue"] == "gpu"
    assert SCANNED_PDF_LOOPHOLE_NOTE in plan["notes"]


def test_api_post_poll_tiff_rejected(client, auth):
    job_id = _post(client, auth, tiff_bytes(), "scan.tiff")
    result = client.get(f"/v1/documents/{job_id}", headers=auth).json()
    assert result["status"] == "rejected"
    assert result["rejection"]["reason"] == "unsupported_format:tiff"
    # routing plan never exists for a terminal REJECT
    assert client.get(f"/v1/documents/{job_id}/routing-plan", headers=auth).status_code == 404


def test_api_post_zero_byte_rejected(client, auth):
    job_id = _post(client, auth, b"", "empty.pdf")
    result = client.get(f"/v1/documents/{job_id}", headers=auth).json()
    assert result["status"] == "rejected"
    assert result["rejection"]["reason"] == "corrupted_or_zero_byte"


def test_api_extension_mismatch_flag_in_evidence_index(client, auth):
    job_id = _post(client, auth, png_bytes(), "invoice.pdf")
    result = client.get(f"/v1/documents/{job_id}", headers=auth).json()
    assert result["true_format"] == "image/png"
    assert result["evidence_index"]["METADATA_FLAG"][0]["field"] == "extension"


def test_api_scanned_structural_bypass_flag_in_evidence_index(client, auth):
    """ROADMAP A3 acceptance: a scanned-PDF-wrapped image produces a
    scanned_structural_bypass flag in evidence_index (full envelope, not just
    the triage-level RoutingPlan)."""
    pdf_data, _ = scanned_pdf_bytes(codec="jpeg")
    job_id = _post(client, auth, pdf_data, "scan.pdf")
    result = client.get(f"/v1/documents/{job_id}", headers=auth).json()
    metadata_flags = result["evidence_index"]["METADATA_FLAG"]
    assert any(f["field"] == "structural_analysis" for f in metadata_flags)
