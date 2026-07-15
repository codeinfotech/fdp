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
import shutil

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
from fdp.pipelines.jpeg import (
    _laundering_confidence_scale,
    catnet as _catnet,
    doctamper as _doctamper,
    ela as _ela,
    mantranet as _mantranet,
    mllm_rationale as _mllm_rationale,
    run_jpeg_cpu,
    run_jpeg_neural,
    trufor as _trufor,
)
from fdp.pipelines.pdf_structural import run_pdf_structural
from fdp.pipelines.pdf_structural.embedded_images import extract_page_images
from fdp.pipelines.png import run_png_cpu
from fdp.schemas.methods import ALL_FORGERY_METHODS, ForgeryMethod
from fdp.store.blobs import LocalBlobStore
from tests.fixture_builders import (
    FIXTURES,
    build_ai_generated_pdf,
    build_clean_jpeg,
    build_clean_single_font_pdf,
    build_edited_pdf,
    build_exif_camera_no_captime_jpeg,
    build_exif_datetime_mismatch_jpeg,
    build_font_edited_pdf,
    build_high_quality_jpeg,
    build_hostile_editor_pdf,
    build_laundered_jpeg,
    build_localized_edit_pdf,
    build_mixed_font_pdf,
    build_orphaned_font_pdf,
    build_png_time_incoherence_only,
    build_shadow_attack_pdf,
    build_signed_pdf,
    build_suspicious_png,
    build_tampered_jpeg,
    build_tiny_jpeg,
)


@pytest.fixture(scope="module")
def edited_pdf() -> bytes:
    return build_edited_pdf()


@pytest.fixture(scope="module")
def signed_pdf() -> bytes:
    return build_signed_pdf()


@pytest.fixture(scope="module")
def shadow_attack_pdf() -> bytes:
    return build_shadow_attack_pdf()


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
    # A single extra save (extra=1) is softly scored 0.30: one incremental update
    # is normal for Office/Excel exports and must not hit the arithmetic floor.
    # Multiple extra saves escalate (0.15 + 0.15*extra).
    assert result.sub_score == 0.3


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


def test_signature_module_validates_real_signed_pdf(signed_pdf):
    """ROADMAP B10: a genuinely (pyhanko-)signed, untouched PDF validates."""
    results, _ = run_pdf_structural(signed_pdf, 0, document_level=True)
    (result,) = _by_module(results, "pdf.signature")
    flag = result.evidence.signature_flag
    assert flag["signed"] is True
    assert flag["valid"] is True
    assert flag["changed_after_sign"] is False
    assert result.sub_score == 0.0


def test_signature_module_flags_shadow_attack(shadow_attack_pdf):
    """ROADMAP B10: bytes appended after the signed /ByteRange (a genuine
    incremental update, unsigned) must read valid=False, changed_after_sign=True
    — the shadow-attack shape, regardless of whether pdfsig is installed."""
    results, _ = run_pdf_structural(shadow_attack_pdf, 0, document_level=True)
    (result,) = _by_module(results, "pdf.signature")
    flag = result.evidence.signature_flag
    assert flag["signed"] is True
    assert flag["changed_after_sign"] is True
    assert flag["valid"] is False
    assert result.sub_score == 0.9


@pytest.mark.skipif(shutil.which("pdfsig") is None, reason="pdfsig (poppler) not installed")
def test_signature_module_uses_real_pdfsig_when_installed(signed_pdf, shadow_attack_pdf):
    """ROADMAP B10 acceptance: with the real pdfsig binary present, validation
    actually runs cryptographically (not the structural fallback) — confidence
    rises to 0.99, and validation reads "cryptographic (pdfsig)" for both the
    valid case and the shadow-attack case."""
    signed_results, _ = run_pdf_structural(signed_pdf, 0, document_level=True)
    (signed_result,) = _by_module(signed_results, "pdf.signature")
    signed_flag = signed_result.evidence.signature_flag
    assert "cryptographic" in signed_flag["validation"]
    assert signed_result.confidence == 0.99

    shadow_results, _ = run_pdf_structural(shadow_attack_pdf, 0, document_level=True)
    (shadow_result,) = _by_module(shadow_results, "pdf.signature")
    shadow_flag = shadow_result.evidence.signature_flag
    assert "cryptographic" in shadow_flag["validation"]
    assert shadow_result.confidence == 0.99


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


# ---------------------------------------------------------------------------
# PDF font analysis (pdf.font_analysis)
# ---------------------------------------------------------------------------

def test_font_analysis_clean_single_origin_scores_zero():
    """Single-origin PDF with one Type1 font → no font inconsistencies detected."""
    data = build_clean_single_font_pdf()
    results, _ = run_pdf_structural(data, 0, document_level=True)
    (result,) = _by_module(results, "pdf.font_analysis")
    assert result.error is None
    assert result.sub_score == 0.0
    flag = result.evidence.metadata_flag
    assert flag["coherent"] is True


def test_font_analysis_mixed_origins_fires():
    """PDF with Calibri/Carlito/Helvetica → mixed-origin signal fires."""
    data = build_mixed_font_pdf()
    results, _ = run_pdf_structural(data, 0, document_level=True)
    (result,) = _by_module(results, "pdf.font_analysis")
    assert result.error is None
    assert result.sub_score > 0.3
    assert result.evidence.metadata_flag["coherent"] is False
    origins = result.evidence.metadata_flag["details"]["mixed_origins"]
    # Calibri=word_windows, Carlito=libreoffice_linux, Helvetica=postscript_classic
    assert len(origins) >= 2
    assert "word_windows" in origins
    assert "libreoffice_linux" in origins
    assert "postscript_classic" in origins


def test_font_analysis_embedding_inconsistency_fires():
    """Mixed-font PDF has embedded subsets alongside an unembedded non-standard font.

    A base-14 Helvetica left unembedded is legal (whitelisted) and a Type0 font
    embedded via its descendant CIDFont is correctly embedded — neither is an
    anomaly. The real tell is a custom (non-standard) font used but not embedded.
    """
    data = build_mixed_font_pdf()
    results, _ = run_pdf_structural(data, 0, document_level=True)
    (result,) = _by_module(results, "pdf.font_analysis")
    inconsistent = result.evidence.metadata_flag["details"]["embedding_inconsistency"]
    assert inconsistent
    # ProprietarySans (F4) is used in content but not embedded and not base-14
    base_fonts = {e["base_font"] for e in inconsistent}
    assert "ProprietarySans" in base_fonts
    # base-14 Helvetica and descendant-embedded Carlito must NOT be flagged
    assert "Helvetica" not in base_fonts
    assert "Carlito" not in base_fonts


def test_font_analysis_font_in_extra_revision_fires():
    """Incremental-save PDF where /F2=Calibri was added in revision 2."""
    data = build_font_edited_pdf()
    results, _ = run_pdf_structural(data, 0, document_level=True)
    (result,) = _by_module(results, "pdf.font_analysis")
    assert result.error is None
    hits = result.evidence.metadata_flag["details"]["fonts_in_extra_revisions"]
    assert hits  # at least one font object in the extra revision
    assert result.sub_score >= 0.7


def test_font_analysis_orphaned_font_fires():
    """PDF with /F2=Courier declared in Resources but never referenced by Tf."""
    data = build_orphaned_font_pdf()
    results, _ = run_pdf_structural(data, 0, document_level=True)
    (result,) = _by_module(results, "pdf.font_analysis")
    assert result.error is None
    orphans = result.evidence.metadata_flag["details"]["orphaned_fonts"]
    assert orphans
    assert any(o["font"] == "F2" for o in orphans)
    assert result.sub_score > 0.0


def test_font_analysis_tampered43_catches_mixed_origins():
    """Integration: tampered43.pdf (real fixture) has Word+LibreOffice+PostScript fonts.

    The file is correctly all-embedded (Carlito embedded via descendant CIDFont,
    Helvetica is whitelisted base-14), so the tamper signal here is MIXED ORIGINS
    — content pasted across three generator families — not embedding inconsistency.
    """
    data = (FIXTURES / "tampered43.pdf").read_bytes()
    results, _ = run_pdf_structural(data, 0, document_level=True)
    (result,) = _by_module(results, "pdf.font_analysis")
    assert result.error is None
    assert result.sub_score > 0.3
    details = result.evidence.metadata_flag["details"]
    assert len(details["mixed_origins"]) >= 2


def test_font_analysis_result_in_all_structural_modules(edited_pdf):
    """pdf.font_analysis always runs alongside the other structural modules."""
    results, _ = run_pdf_structural(edited_pdf, 0, document_level=True)
    modules = {r.module for r in results}
    assert "pdf.font_analysis" in modules


def test_font_analysis_method_name_in_frozen_set():
    assert ForgeryMethod.FONT_RESOURCE_TAMPERING in ALL_FORGERY_METHODS


# ---------------------------------------------------------------------------
# Online-editor / re-export forgery — the "Sejda flattening" gap
# ---------------------------------------------------------------------------

def test_classify_hostile_editor_known_and_bare_version():
    from fdp.pipelines.pdf_structural.coding_style_rules import classify_hostile_editor
    assert classify_hostile_editor("Sejda", None) == "Sejda"
    assert classify_hostile_editor("iLovePDF", None) == "iLovePDF"
    assert classify_hostile_editor("Smallpdf", None) == "Smallpdf"
    # Sejda's real fingerprint: a bare version string with no tool name.
    assert classify_hostile_editor("3.0.35 (5.1.21)", None) is not None


def test_classify_hostile_editor_legit_producers_not_flagged():
    """False-positive guard: real authoring tools name themselves → not hostile."""
    from fdp.pipelines.pdf_structural.coding_style_rules import classify_hostile_editor
    assert classify_hostile_editor("Microsoft Word for Microsoft 365", None) is None
    assert classify_hostile_editor("LibreOffice 7.5", None) is None
    assert classify_hostile_editor("Adobe PDF Library 17.0", None) is None
    assert classify_hostile_editor("pdfTeX-1.40", None) is None


def test_hostile_editor_producer_flagged_on_synthetic():
    data = build_hostile_editor_pdf()
    results, _ = run_pdf_structural(data, 0, document_level=True)
    producer = [r for r in results if r.module == "pdf.metadata_regex"
                and r.forgery_method == ForgeryMethod.PRODUCER_TOOL_IDENTITY_FORGERY][0]
    assert producer.evidence.metadata_flag["hostile_editor"]
    assert producer.evidence.metadata_flag["coherent"] is False
    assert producer.sub_score >= 0.7


def test_missing_creationdate_with_moddate_is_flagged():
    data = build_hostile_editor_pdf()
    results, _ = run_pdf_structural(data, 0, document_level=True)
    timestamp = [r for r in results if r.module == "pdf.metadata_regex"
                 and r.forgery_method == ForgeryMethod.METADATA_MANIPULATION][0]
    assert "CreationDate missing" in timestamp.evidence.metadata_flag["observed"]
    assert timestamp.sub_score >= 0.4


def test_placeholder_subset_font_detected():
    data = build_hostile_editor_pdf()
    results, _ = run_pdf_structural(data, 0, document_level=True)
    (font,) = _by_module(results, "pdf.font_analysis")
    assert font.evidence.metadata_flag["details"]["placeholder_subsets"]
    assert font.sub_score > 0.0


def test_anomalous_fonts_for_localization_picks_placeholder():
    from fdp.pipelines.pdf_structural.font_analysis import anomalous_fonts_for_localization
    data = build_hostile_editor_pdf()
    anomalous = anomalous_fonts_for_localization(data)
    assert "AAAAAA+ArialMT" in anomalous


def test_real_sejda_file_escalates_to_likely_forged(client, auth):
    """Headline regression: the user's real Sejda-edited PDF must NOT read clear."""
    data = (FIXTURES / "sejda_edited.pdf").read_bytes()
    job_id = _post(client, auth, data, "claim.pdf")
    result = client.get(f"/v1/documents/{job_id}", headers=auth).json()
    assert result["risk_band"] == "likely_forged"
    # the hostile-editor hard rule is what defeats the dilution trap
    modules = client.get(f"/v1/documents/{job_id}/modules", headers=auth).json()
    producer = [m for m in modules["module_results"]
                if m["module"] == "pdf.metadata_regex"
                and m["forgery_method"] == ForgeryMethod.PRODUCER_TOOL_IDENTITY_FORGERY][0]
    assert producer["evidence"]["metadata_flag"]["hostile_editor"]


def test_localized_edit_coords_emitted_when_pdfplumber_available():
    """Prong 2: a localized edit (unembedded placeholder font amid embedded text)
    localizes to BYTE_OBJECT_RANGE coordinates."""
    pytest.importorskip("pdfplumber")
    data = build_localized_edit_pdf()
    results, _ = run_pdf_structural(data, 0, document_level=True)
    (obj_tree,) = _by_module(results, "pdf.object_tree")
    entries = obj_tree.evidence.byte_object_range or []
    localized = [e for e in entries if e.get("kind") == "content_font_anomaly"]
    assert localized, "expected the editor-inserted run to be localized"
    e = localized[0]
    assert e["page"] == 0
    assert e["coords"] and len(e["coords"]) == 4
    assert "placeholder" in (e["anomaly"] or "")
    assert obj_tree.sub_score > 0.0


def test_clean_pdf_no_hostile_editor_flag():
    """Negative control: a clean single-font PDF raises no hostile-editor flag."""
    data = build_clean_single_font_pdf()
    results, _ = run_pdf_structural(data, 0, document_level=True)
    for r in results:
        if r.module == "pdf.metadata_regex":
            assert not (r.evidence.metadata_flag or {}).get("hostile_editor")


# ---------------------------------------------------------------------------
# Born-digital / AI-generated PDF detection (generation engine + font tell)
# ---------------------------------------------------------------------------

def test_classify_generation_engine_known_producers():
    from fdp.pipelines.pdf_structural.coding_style_rules import classify_generation_engine
    assert classify_generation_engine("WeasyPrint 62.3", None) == "WeasyPrint"
    assert classify_generation_engine("wkhtmltopdf 0.12", None) == "wkhtmltopdf"
    assert classify_generation_engine("ReportLab PDF Library 3.6.12", None) == "ReportLab"
    assert classify_generation_engine(None, "dompdf") == "dompdf"


def test_classify_generation_engine_legit_producers_not_flagged():
    """False-positive guard: real authoring tools must not be flagged as engines."""
    from fdp.pipelines.pdf_structural.coding_style_rules import classify_generation_engine
    assert classify_generation_engine("Microsoft Word for Microsoft 365", None) is None
    assert classify_generation_engine("Adobe PDF Library 17.0", None) is None
    assert classify_generation_engine("LibreOffice 7.5", None) is None
    assert classify_generation_engine("Ghostscript 9.55.0", None) is None


def test_generation_engine_flag_in_metadata_no_score_increase():
    """Generation engine alone must NOT raise sub_score — corroboration required."""
    from fdp.pipelines.pdf_structural.metadata_regex import run as run_meta
    data = build_ai_generated_pdf()
    results = run_meta(data)
    producer_result = next(r for r in results
                           if r.module == "pdf.metadata_regex"
                           and "Producer" in (r.evidence.metadata_flag or {}).get("field", ""))
    flag = producer_result.evidence.metadata_flag
    # Engine label is attached
    assert flag.get("generation_engine") == "WeasyPrint"
    # Score NOT raised for engine alone (not a forgery signal without font tell)
    assert producer_result.sub_score < 0.5


def test_font_analysis_renderer_default_fonts_signal():
    """font_analysis detects Nimbus/URW renderer-default fonts as Signal 7."""
    from fdp.pipelines.pdf_structural.font_analysis import run as run_font
    data = build_ai_generated_pdf()
    result = run_font(data)
    details = result.evidence.metadata_flag["details"]
    assert details["renderer_default_fonts"], "expected Nimbus-Sans in renderer_default_fonts"
    families = [e["family"] for e in details["renderer_default_fonts"]]
    assert any("nimbus" in f for f in families)
    assert result.sub_score > 0.0


def test_font_analysis_real_invoice_renderer_defaults():
    """The real insurance_invoice_example.pdf must fire the renderer_default_fonts signal."""
    from fdp.pipelines.pdf_structural.font_analysis import run as run_font
    path = FIXTURES / "ai_generated_invoice.pdf"
    if not path.exists():
        pytest.skip("ai_generated_invoice.pdf not present in fixtures")
    data = path.read_bytes()
    result = run_font(data)
    details = result.evidence.metadata_flag["details"]
    assert details["renderer_default_fonts"] or details["unembedded_composite_fonts"], \
        "expected renderer_default_fonts or unembedded_composite_fonts"


def test_born_digital_synthetic_requires_corroboration():
    """_born_digital_synthetic() must require engine AND font tell (both, not either)."""
    from fdp.synthesis import _born_digital_synthetic

    def _meta_with_engine(engine):
        return {"module": "pdf.metadata_regex", "evidence": {
            "metadata_flag": {"generation_engine": engine}}}

    def _font_with_tell(field):
        return {"module": "pdf.font_analysis", "evidence": {
            "metadata_flag": {"details": {field: [{"base_font": "Nimbus-Sans"}]}}}}

    # Both → True
    assert _born_digital_synthetic([
        _meta_with_engine("WeasyPrint"),
        _font_with_tell("renderer_default_fonts"),
    ]) is True
    assert _born_digital_synthetic([
        _meta_with_engine("WeasyPrint"),
        _font_with_tell("unembedded_composite_fonts"),
    ]) is True

    # Engine alone → False
    assert _born_digital_synthetic([_meta_with_engine("WeasyPrint")]) is False

    # Font tell alone → False
    assert _born_digital_synthetic([_font_with_tell("renderer_default_fonts")]) is False

    # Neither → False
    assert _born_digital_synthetic([]) is False


def test_ai_generated_invoice_headline_regression(client, auth):
    """Headline regression: the real AI-generated invoice must score likely_forged."""
    path = FIXTURES / "ai_generated_invoice.pdf"
    if not path.exists():
        pytest.skip("ai_generated_invoice.pdf not present in fixtures")
    data = path.read_bytes()
    job_id = _post(client, auth, data, "insurance_invoice.pdf")
    result = client.get(f"/v1/documents/{job_id}", headers=auth).json()
    assert result["risk_band"] == "likely_forged", (
        f"expected likely_forged but got {result['risk_band']} "
        f"(score={result['risk_score']:.3f})"
    )
    assert result["fully_synthetic"]["verdict"] == "fully_synthetic_suspected"


def test_discharge_pdf_not_flagged_as_born_digital_synthetic(client, auth):
    """False-positive guard: a real PyFPDF-generated EHR doc must remain clean."""
    path = FIXTURES / "discharge_13pg.pdf"
    if not path.exists():
        pytest.skip("discharge_13pg.pdf not present in fixtures")
    data = path.read_bytes()
    job_id = _post(client, auth, data, "discharge.pdf")
    result = client.get(f"/v1/documents/{job_id}", headers=auth).json()
    # Must NOT be bumped to likely_forged by the born-digital rule
    assert result["risk_band"] != "likely_forged" or result["risk_score"] < 0.85, (
        f"discharge_13pg.pdf falsely flagged as born-digital synthetic "
        f"(score={result['risk_score']:.3f}, band={result['risk_band']})"
    )
    assert result["fully_synthetic"]["verdict"] != "fully_synthetic_suspected", \
        "discharge_13pg.pdf should not be fully_synthetic_suspected"


def test_edited_pdf_not_flagged_as_born_digital_synthetic(client, auth, edited_pdf):
    """False-positive guard: a Word-edited PDF must not trigger the born-digital rule."""
    job_id = _post(client, auth, edited_pdf, "edited.pdf")
    result = client.get(f"/v1/documents/{job_id}", headers=auth).json()
    # The edited PDF may score high for other reasons (structural edits)
    # but must NOT be marked fully_synthetic_suspected
    assert result["fully_synthetic"]["verdict"] != "fully_synthetic_suspected", \
        "Word-edited PDF should not be fully_synthetic_suspected"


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

def _ela_of(results):
    (ela_result,) = [r for r in results if r.module == "jpeg.ela"]
    return ela_result


def test_ela_flags_tampered_region_and_saves_mask(tampered_jpeg, clean_jpeg, ctx):
    tampered = _ela_of(run_jpeg_cpu(tampered_jpeg, ctx))
    clean = _ela_of(run_jpeg_cpu(clean_jpeg, ctx))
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
    low_result = _ela_of(run_jpeg_cpu(low.getvalue(), ctx))
    high_result = _ela_of(run_jpeg_cpu(build_tampered_jpeg(), ctx))  # saved q95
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
# JPEG EXIF edge cases (§9.2, §11)
# ---------------------------------------------------------------------------

def test_exif_datetime_reversed_flagged(ctx):
    # ModifyDate earlier than DateTimeOriginal — hallmark of forged timestamp.
    from fdp.pipelines.jpeg import exif_metadata
    result = exif_metadata.run(build_exif_datetime_mismatch_jpeg(), ctx)
    flag = result.evidence.metadata_flag
    assert flag["coherent"] is False
    assert "ModifyDate" in flag["observed"]
    assert result.sub_score >= 0.6


def test_exif_camera_model_without_capture_time_flagged(ctx):
    # Camera model present but no DateTimeOriginal — partial EXIF strip.
    from fdp.pipelines.jpeg import exif_metadata
    result = exif_metadata.run(build_exif_camera_no_captime_jpeg(), ctx)
    flag = result.evidence.metadata_flag
    assert flag["coherent"] is False
    assert "camera model" in flag["observed"]
    assert result.sub_score >= 0.3


# ---------------------------------------------------------------------------
# JPEG neural module contracts — stub mode (§9.2, FDP_MODEL_BACKEND=stub)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def laundered_jpeg() -> bytes:
    return build_laundered_jpeg()


@pytest.fixture(scope="module")
def high_quality_jpeg() -> bytes:
    return build_high_quality_jpeg()


@pytest.fixture(scope="module")
def tiny_jpeg() -> bytes:
    return build_tiny_jpeg()


def test_catnet_returns_pixel_mask_result(tampered_jpeg, ctx):
    result = _catnet.run(tampered_jpeg, ctx)
    assert result.module == "jpeg.catnet"
    assert result.forgery_method == ForgeryMethod.DIRECT_PIXEL_EDIT_RESAVE
    assert result.evidence.tag == "PIXEL_MASK"
    assert 0.0 <= result.sub_score <= 1.0
    assert 0.0 <= result.confidence <= 1.0
    assert result.deterministic is False
    assert result.error is None


def test_doctamper_returns_pixel_mask_result(tampered_jpeg, ctx):
    result = _doctamper.run(tampered_jpeg, ctx)
    assert result.module == "jpeg.doctamper"
    assert result.forgery_method == ForgeryMethod.TAMPERED_TEXT_JPEG
    assert result.evidence.tag == "PIXEL_MASK"
    assert 0.0 <= result.sub_score <= 1.0
    assert 0.0 <= result.confidence <= 1.0
    assert result.deterministic is False
    assert result.error is None


def test_mantranet_returns_pixel_mask_result(tampered_jpeg, ctx):
    result = _mantranet.run(tampered_jpeg, ctx)
    assert result.module == "jpeg.mantranet"
    assert result.forgery_method == ForgeryMethod.COPY_MOVE
    assert result.evidence.tag == "PIXEL_MASK"
    assert 0.0 <= result.sub_score <= 1.0
    assert 0.0 <= result.confidence <= 1.0
    assert result.deterministic is False
    assert result.error is None


def test_trufor_returns_pixel_mask_result(tampered_jpeg, ctx):
    result = _trufor.run(tampered_jpeg, ctx)
    assert result.module == "jpeg.trufor"
    assert result.forgery_method == ForgeryMethod.RECOMPRESSION_LAUNDERING
    assert result.evidence.tag == "PIXEL_MASK"
    assert 0.0 <= result.sub_score <= 1.0
    assert 0.0 <= result.confidence <= 1.0
    assert result.deterministic is False
    assert result.error is None


# ---------------------------------------------------------------------------
# MLLM rationale (§9.2, §13)
# ---------------------------------------------------------------------------

def test_mllm_rationale_returns_tuple_and_sdifl_float(tampered_jpeg, ctx):
    result, sdifl_score, sdifl_confidence = _mllm_rationale.run(tampered_jpeg, ctx)
    assert isinstance(sdifl_score, float)
    assert 0.0 <= sdifl_score <= 1.0
    assert sdifl_confidence is not None and 0.0 <= sdifl_confidence <= 1.0
    assert result.module == "jpeg.mllm_rationale"
    assert result.evidence.tag == "MASK_RATIONALE"
    assert result.evidence.rationale  # non-empty written explanation


def test_mllm_rationale_method_is_valid_frozen_name(tampered_jpeg, ctx):
    # Stub seeding determines whether SDiFL crosses the trigger; either path is valid.
    result, _, _ = _mllm_rationale.run(tampered_jpeg, ctx)
    valid = {ForgeryMethod.AI_INPAINTING, ForgeryMethod.EXPLAINABLE_DETECTION}
    assert result.forgery_method in valid
    assert result.forgery_method in ALL_FORGERY_METHODS


# ---------------------------------------------------------------------------
# Laundering confidence scale (§9.2 recompression reality)
# ---------------------------------------------------------------------------

def test_laundering_scale_high_quality_is_1():
    assert _laundering_confidence_scale(build_high_quality_jpeg()) == 1.0


def test_laundering_scale_mid_quality_is_0_7():
    # build_clean_jpeg() is q75 — mid-quality tier.
    assert _laundering_confidence_scale(build_clean_jpeg()) == pytest.approx(0.7)


def test_laundering_scale_low_quality_is_0_4():
    # build_laundered_jpeg() is 3×q55 — deep laundering tier.
    assert _laundering_confidence_scale(build_laundered_jpeg()) == pytest.approx(0.4)


def test_catnet_confidence_downscaled_on_laundered_jpeg(ctx):
    # Confidence×0.4 on laundered vs confidence×1.0 on high-quality.
    # Stub confidence ∈ [0.55, 0.95]: max(laundered)=0.38 < min(high)=0.55 always.
    laundered = _catnet.run(build_laundered_jpeg(), ctx, confidence_scale=0.4)
    high = _catnet.run(build_high_quality_jpeg(), ctx, confidence_scale=1.0)
    assert laundered.confidence < high.confidence


def test_trufor_confidence_unaffected_by_laundering(laundered_jpeg, ctx):
    # On a laundered JPEG, CAT-Net gets scale 0.4 applied; TruFor does not.
    # CAT-Net confidence ∈ [0.22, 0.38]; TruFor ∈ [0.55, 0.95] — ranges never overlap.
    results, _, _ = run_jpeg_neural(laundered_jpeg, ctx)
    catnet_r = next(r for r in results if r.module == "jpeg.catnet")
    trufor_r = next(r for r in results if r.module == "jpeg.trufor")
    assert catnet_r.confidence < trufor_r.confidence


# ---------------------------------------------------------------------------
# Orchestrator: run_jpeg_cpu / run_jpeg_neural (§9.2)
# ---------------------------------------------------------------------------

def test_run_jpeg_cpu_returns_deterministic_modules(tampered_jpeg, ctx):
    results = run_jpeg_cpu(tampered_jpeg, ctx)
    # ELA + EXIF + classical coefficient/pixel detectors + recapture (all
    # deterministic). jpeg.qtable_provenance only appears on editor-class tables.
    assert {r.module for r in results} >= {
        "jpeg.ela", "jpeg.exif_metadata",
        "jpeg.adq", "jpeg.nadq", "jpeg.jpeg_ghost", "jpeg.bag",
        "common.recapture",
    }
    assert all(r.deterministic for r in results)


def test_run_jpeg_neural_returns_five_results_and_float(tampered_jpeg, ctx):
    results, sdifl, sdifl_confidence = run_jpeg_neural(tampered_jpeg, ctx)
    assert len(results) == 5
    assert {r.module for r in results} == {
        "jpeg.catnet", "jpeg.doctamper", "jpeg.mantranet",
        "jpeg.trufor", "jpeg.mllm_rationale",
    }
    assert sdifl is None or isinstance(sdifl, float)
    assert sdifl_confidence is None or isinstance(sdifl_confidence, float)


def test_run_jpeg_cpu_isolates_module_error(ctx, monkeypatch):
    # Invariant #7: a crashed ELA must not lose the EXIF result.
    monkeypatch.setattr(_ela, "run", lambda d, c: (_ for _ in ()).throw(RuntimeError("sim")))
    results = run_jpeg_cpu(build_clean_jpeg(), ctx)
    ela_r = next(r for r in results if r.module == "jpeg.ela")
    exif_r = next(r for r in results if r.module == "jpeg.exif_metadata")
    assert ela_r.error is not None
    assert ela_r.confidence == 0.0
    assert exif_r.error is None


def test_run_jpeg_neural_isolates_module_error(ctx, monkeypatch):
    # Invariant #7: a crashed CAT-Net must not lose the other four neural results.
    monkeypatch.setattr(_catnet, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("sim")))
    results, _, _ = run_jpeg_neural(build_clean_jpeg(), ctx)
    assert len(results) == 5
    catnet_r = next(r for r in results if r.module == "jpeg.catnet")
    others = [r for r in results if r.module != "jpeg.catnet"]
    assert catnet_r.error is not None
    assert catnet_r.confidence == 0.0
    assert all(r.error is None for r in others)


# ---------------------------------------------------------------------------
# §11 edge cases: tiny image + corrupt bytes
# ---------------------------------------------------------------------------

def test_jpeg_pipeline_tiny_image_confidence_zero(tiny_jpeg, ctx):
    # Neural size guard: image below 32px min → confidence=0, no spurious score.
    result = _catnet.run(tiny_jpeg, ctx)
    assert result.confidence == 0.0
    assert result.error is not None  # size_guard reason recorded


def test_jpeg_pipeline_corrupt_bytes_does_not_crash(ctx):
    # Invariant #7 via orchestrator: corrupt input → error recorded, not raised.
    results = run_jpeg_cpu(b"not a jpeg at all", ctx)
    ela_r = next(r for r in results if r.module == "jpeg.ela")
    assert ela_r.error is not None
    assert ela_r.confidence == 0.0


# ---------------------------------------------------------------------------
# PNG CPU module (§9.3)
# ---------------------------------------------------------------------------

def _chunk_of(results):
    (chunk,) = [r for r in results if r.module == "png.chunk_metadata"]
    return chunk


def test_png_chunk_claims_flagged(suspicious_png, ctx):
    result = _chunk_of(run_png_cpu(suspicious_png, ctx))
    assert result.forgery_method == ForgeryMethod.PNG_CHUNK_TAMPERING
    flag = result.evidence.metadata_flag
    assert flag["coherent"] is False
    assert "Photoshop" in flag["observed"]
    assert "Creation Time" in flag["observed"]  # claimed creation after tIME
    assert result.sub_score >= 0.5


def test_png_clean_chunks_coherent(ctx):
    result = _chunk_of(run_png_cpu((FIXTURES / "sample.png").read_bytes(), ctx))
    assert result.evidence.metadata_flag["coherent"] is True
    assert result.sub_score == 0.0


def test_png_crc_corruption_detected(suspicious_png, ctx):
    # Flip a byte inside the Software tEXt chunk body WITHOUT fixing the CRC —
    # the signature of a direct binary chunk edit.
    corrupted = bytearray(suspicious_png)
    offset = corrupted.find(b"Photoshop")
    corrupted[offset] ^= 0xFF
    result = _chunk_of(run_png_cpu(bytes(corrupted), ctx))
    flag = result.evidence.metadata_flag
    assert "CRC mismatch" in flag["observed"]
    assert result.sub_score >= 0.6


def test_png_time_incoherence_alone_does_not_floor(ctx):
    """ROADMAP B9: a lone Creation-Time-vs-tIME incoherence (no editor
    Software claim, no structural chunk damage) is a benign-repackaging
    artifact, not a corroborated forgery signal — it must NOT score the 0.6
    floor. The finding is still recorded (visible to the investigator)."""
    result = _chunk_of(run_png_cpu(build_png_time_incoherence_only(), ctx))
    flag = result.evidence.metadata_flag
    assert flag["coherent"] is False
    assert "Creation Time" in flag["observed"]
    assert result.sub_score < 0.6


def test_png_time_incoherence_with_structural_damage_floors(ctx):
    """Converse of the above: the SAME lone time-incoherence corroborated by
    structural chunk damage (CRC mismatch) does score 0.6 — two independent
    signals reinforcing each other, not one heuristic misfiring alone."""
    corrupted = bytearray(build_png_time_incoherence_only())
    offset = corrupted.find(b"scanned by")  # unrelated chunk — leaves the
    corrupted[offset] ^= 0xFF               # tIME/Creation-Time bytes intact
    result = _chunk_of(run_png_cpu(bytes(corrupted), ctx))
    flag = result.evidence.metadata_flag
    assert "CRC mismatch" in flag["observed"]
    assert "Creation Time" in flag["observed"]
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
            "pdf.signature", "pdf.font_analysis"} <= names

    result = client.get(f"/v1/documents/{job_id}", headers=auth).json()
    index = result["evidence_index"]
    assert index["BYTE_OBJECT_RANGE"]
    assert index["REVISION_CHAIN"][0]["xref_revisions"] == 2
    assert any(not flag["coherent"] for flag in index["METADATA_FLAG"])
    assert index["SIGNATURE_FLAG"]

    audit = client.get(f"/v1/documents/{job_id}/audit", headers=auth).json()
    events = {e["event_type"] for e in audit["events"]}
    assert "pipeline.pdf.module" in events


def test_api_signed_pdf_signature_evidence(client, auth, signed_pdf, shadow_attack_pdf):
    """ROADMAP B10 stub-mode acceptance demo: a validly-signed PDF and a
    shadow-attack-tampered PDF each produce correct SIGNATURE_FLAG evidence
    in the full document envelope."""
    job_id = _post(client, auth, signed_pdf, "signed.pdf")
    result = client.get(f"/v1/documents/{job_id}", headers=auth).json()
    sig_flags = result["evidence_index"]["SIGNATURE_FLAG"]
    assert any(f["valid"] is True and f["changed_after_sign"] is False for f in sig_flags)

    job_id2 = _post(client, auth, shadow_attack_pdf, "shadow.pdf")
    result2 = client.get(f"/v1/documents/{job_id2}", headers=auth).json()
    sig_flags2 = result2["evidence_index"]["SIGNATURE_FLAG"]
    assert any(f["changed_after_sign"] is True and f["valid"] is False for f in sig_flags2)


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
