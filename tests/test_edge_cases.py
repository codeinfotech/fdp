"""
Phase 5 — §11 edge-case matrix: every row of both tables has a fixture + a
test proving the existing handling works end-to-end (API where possible,
unit-level where the row is about a module-internal guard).

Rows exercised elsewhere (kept here as a map, not duplicated):
  - mixed-media PDF split .............. tests/test_triage.py::test_mixed_media_pdf_split
  - scanned-PDF loophole / "native PDF that is really full-page images"
    ..................................... tests/test_triage.py::test_scanned_pdf_* + API test
  - WhatsApp recompression (ELA side) .. tests/test_pipelines.py::test_ela_confidence_drops_with_recompression
  - corrupt PNG chunks (CRC) ........... tests/test_pipelines.py::test_png_crc_corruption_detected
  - one module errors → job continues .. tests/test_pipelines.py::test_module_error_never_fails_the_pipeline
"""

from __future__ import annotations

import io
import time
import uuid
from pathlib import Path

import pytest
from PIL import Image

from fdp.config import settings
from fdp.pipelines.common import neural
from fdp.pipelines.common.content_extract import ExtractedContent, non_latin_ratio
from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.jpeg import doctamper
from fdp.pipelines.jpeg import run_jpeg_neural
from fdp.store.blobs import LocalBlobStore
from fdp.store.jobs import get_job_store

FIXTURES = Path(__file__).parent / "fixtures"
EDGE = FIXTURES / "edge"

TERMINAL = {"completed", "needs_review", "rejected", "error"}


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from fdp.api.app import app

    return TestClient(app)


@pytest.fixture
def auth():
    return {"X-FDP-Key": settings.api_key}


def _post(client, auth, data: bytes, filename: str, headers: dict | None = None) -> dict:
    response = client.post(
        "/v1/documents", headers=headers or auth,
        files={"file": (filename, data, "application/octet-stream")},
    )
    assert response.status_code == 202
    return response.json()


def _poll(client, auth, job_id: str) -> dict:
    return client.get(f"/v1/documents/{job_id}", headers=auth).json()


def _modules(client, auth, job_id: str) -> list[dict]:
    return client.get(
        f"/v1/documents/{job_id}/modules", headers=auth
    ).json()["module_results"]


def _unique_jpeg(label: str, size=(320, 240)) -> bytes:
    """Unique bytes per call — content-hash dedupe (§6) must not collapse
    distinct test submissions into one job."""
    from PIL import ImageDraw

    img = Image.new("RGB", size, (250, 248, 244))
    ImageDraw.Draw(img).text((20, 100), f"{label} {uuid.uuid4().hex}", fill=(20, 20, 30))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Terminal REJECT rows (§11 table 1)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fixture,reason", [
    ("zero_byte.bin", "corrupted_or_zero_byte"),
    ("garbage.bin", "corrupted_or_zero_byte"),
    ("truncated.jpg", "corrupted_or_zero_byte"),
    ("encrypted.pdf", "encrypted_pdf"),
    ("zero_pages.pdf", "no_extractable_content"),
    ("sample.tiff", "unsupported_format:tiff"),
    ("sample.webp", "unsupported_format:webp"),
    ("sample.heic", "unsupported_format:heic"),
    ("pixel_bomb.png", "resource_limit"),
])
def test_terminal_rejects(client, auth, fixture, reason):
    job_id = _post(client, auth, (EDGE / fixture).read_bytes(), fixture)["job_id"]
    result = _poll(client, auth, job_id)
    assert result["status"] == "rejected"
    assert result["rejection"]["reason"] == reason


def test_file_too_large_rejected(client, auth, monkeypatch):
    monkeypatch.setattr(settings, "max_bytes", 100_000)
    job_id = _post(client, auth, (EDGE / "oversize.bin").read_bytes(), "oversize.bin")["job_id"]
    result = _poll(client, auth, job_id)
    assert result["status"] == "rejected"
    assert result["rejection"]["reason"] == "file_too_large"


def test_pdf_object_count_bomb_rejected(client, auth, monkeypatch):
    monkeypatch.setattr(settings, "max_pdf_objects", 100)
    job_id = _post(client, auth, (EDGE / "many_objects.pdf").read_bytes(),
                   "many_objects.pdf")["job_id"]
    result = _poll(client, auth, job_id)
    assert result["status"] == "rejected"
    assert result["rejection"]["reason"] == "resource_limit"


# ---------------------------------------------------------------------------
# Non-terminal rows (§11 table 2)
# ---------------------------------------------------------------------------

def _metadata_flags(result: dict) -> list[dict]:
    return result["evidence_index"].get("METADATA_FLAG", [])


def test_extension_mismatch_routed_and_flagged(client, auth):
    """PNG bytes named .pdf → routed as PNG, flagged as weak forgery signal."""
    job_id = _post(client, auth, (EDGE / "mismatch.pdf").read_bytes(), "mismatch.pdf")["job_id"]
    result = _poll(client, auth, job_id)
    assert result["true_format"] == "image/png"
    assert any(f.get("field") == "extension" for f in _metadata_flags(result))


def test_polyglot_flagged(client, auth):
    job_id = _post(client, auth, (EDGE / "polyglot.jpg").read_bytes(), "polyglot.jpg")["job_id"]
    result = _poll(client, auth, job_id)
    assert result["true_format"] == "image/jpeg"
    assert any(f.get("field") == "magic_bytes" for f in _metadata_flags(result))


def test_owner_locked_pdf_proceeds_with_flag(client, auth):
    job_id = _post(client, auth, (EDGE / "owner_locked.pdf").read_bytes(),
                   "owner_locked.pdf")["job_id"]
    result = _poll(client, auth, job_id)
    assert result["status"] in TERMINAL and result["status"] != "rejected"
    assert any(f.get("field") == "encryption" for f in _metadata_flags(result))


def test_active_content_flagged_never_executed(client, auth):
    job_id = _post(client, auth, (EDGE / "active_content.pdf").read_bytes(),
                   "active_content.pdf")["job_id"]
    result = _poll(client, auth, job_id)
    assert result["status"] in TERMINAL and result["status"] != "rejected"
    assert any(f.get("field") == "active_content" for f in _metadata_flags(result))


@pytest.mark.parametrize("fixture", [
    "cmyk.jpg", "progressive.jpg",                    # CMYK / progressive JPEG
    "png_16bit.png", "png_palette.png", "png_alpha.png",  # 16-bit/palette/alpha
])
def test_nonstandard_image_modes_complete(client, auth, fixture):
    """§11: normalize a COPY for the models; forensics on originals; the job
    completes with pixel-level evidence rather than crashing."""
    job_id = _post(client, auth, (EDGE / fixture).read_bytes(), fixture)["job_id"]
    result = _poll(client, auth, job_id)
    assert result["status"] in ("completed", "needs_review")
    assert result["evidence_index"].get("PIXEL_MASK")


def test_screenshot_png_zeroes_prnu_cfa(client, auth):
    """§9.3 no-sensor guard: PRNU/CFA run with confidence ≈ 0 (N/A) instead
    of false-positing on a legitimate screenshot."""
    job_id = _post(client, auth, (EDGE / "screenshot.png").read_bytes(),
                   "screenshot.png")["job_id"]
    by_module = {m["module"]: m for m in _modules(client, auth, job_id)}
    assert by_module["png.prnu_noiseprint"]["confidence"] <= 0.05
    assert by_module["png.cfa_trufor"]["confidence"] <= 0.05
    # The guard zeroes confidence; it must NOT mark the modules errored.
    assert by_module["png.prnu_noiseprint"]["error"] is None


def test_recompressed_jpeg_downweights_dct_history_models(client, auth):
    """§9.2: 2–4x recompression downweights CAT-Net/DocTamper confidence;
    TruFor/Noiseprint++ keeps full confidence (fusion leans on it)."""
    job_id = _post(client, auth, (EDGE / "recompressed.jpg").read_bytes(),
                   "recompressed.jpg")["job_id"]
    by_module = {m["module"]: m for m in _modules(client, auth, job_id)}
    assert by_module["jpeg.catnet"]["confidence"] < by_module["jpeg.trufor"]["confidence"]
    assert by_module["jpeg.doctamper"]["confidence"] < by_module["jpeg.trufor"]["confidence"]


def test_corrupt_exif_soft_flag_not_crash(client, auth):
    job_id = _post(client, auth, (EDGE / "corrupt_exif.jpg").read_bytes(),
                   "corrupt_exif.jpg")["job_id"]
    result = _poll(client, auth, job_id)
    assert result["status"] in ("completed", "needs_review")
    modules = {m["module"] for m in _modules(client, auth, job_id)}
    assert "jpeg.exif_metadata" in modules


def test_animated_png_first_frame_noted(client, auth):
    job_id = _post(client, auth, (EDGE / "animated.png").read_bytes(),
                   "animated.png")["job_id"]
    plan = client.get(f"/v1/documents/{job_id}/routing-plan", headers=auth).json()
    assert any("animated PNG" in note for note in plan["notes"])
    assert _poll(client, auth, job_id)["status"] in ("completed", "needs_review")


def test_tiny_image_size_guard_confidence_zero(client, auth):
    """§11 tiny image: neural modules report confidence=0 (N/A) without
    running inference; the job still completes."""
    job_id = _post(client, auth, (EDGE / "tiny.jpg").read_bytes(), "tiny.jpg")["job_id"]
    assert _poll(client, auth, job_id)["status"] in ("completed", "needs_review")
    by_module = {m["module"]: m for m in _modules(client, auth, job_id)}
    for module in ("jpeg.catnet", "jpeg.doctamper", "jpeg.mantranet", "jpeg.trufor"):
        assert by_module[module]["confidence"] == 0.0
        assert "size_guard" in (by_module[module]["error"] or "")


def test_extreme_aspect_size_guard(client, auth):
    job_id = _post(client, auth, (EDGE / "extreme_aspect.png").read_bytes(),
                   "extreme_aspect.png")["job_id"]
    assert _poll(client, auth, job_id)["status"] in ("completed", "needs_review")
    by_module = {m["module"]: m for m in _modules(client, auth, job_id)}
    assert by_module["png.iml_vit"]["confidence"] == 0.0
    assert "aspect ratio" in (by_module["png.iml_vit"]["error"] or "")


# ---------------------------------------------------------------------------
# §11: multilingual / non-Latin document
# ---------------------------------------------------------------------------

class TestMultilingual:
    def test_non_latin_ratio_detects_cyrillic(self):
        assert non_latin_ratio("Счёт за лечение пациента в больнице города") > 0.9

    def test_non_latin_ratio_latin_text_low(self):
        assert non_latin_ratio("Hospital statement for patient consultation") == 0.0

    def test_short_text_never_flags(self):
        assert non_latin_ratio("Σ") == 0.0  # below the minimum-letters bar

    def test_text_tamper_scale_downweights_doctamper(self, tmp_path):
        """The §11 handling: locale flag → text-tamper confidence halved.
        Pixel/noise models are script-agnostic and unaffected."""
        data = _unique_jpeg("multilingual scale probe")
        blobs = LocalBlobStore(str(tmp_path))
        base_ctx = PipelineContext(job_id="ml1", page_index=0,
                                   source_kind="native_image", blob_store=blobs)
        flagged_ctx = PipelineContext(job_id="ml2", page_index=0,
                                      source_kind="native_image", blob_store=blobs,
                                      text_tamper_scale=0.5)
        base = doctamper.run(data, base_ctx)
        flagged = doctamper.run(data, flagged_ctx)
        assert flagged.confidence == pytest.approx(base.confidence * 0.5)

    def test_locale_flag_wired_through_worker(self, client, auth, monkeypatch):
        """POST → extraction flags the locale → audit records it (ratio only,
        never the text: PHI-safe) and the downweight reaches the modules."""
        import fdp.worker.tasks as tasks

        monkeypatch.setattr(tasks, "extract_content", lambda *a, **k: ExtractedContent(
            raw_text="", engine="test", non_latin_ratio=0.92, locale_flagged=True,
        ))
        data = _unique_jpeg("multilingual wiring probe")
        job_id = _post(client, auth, data, "claim_ru.jpg")["job_id"]

        audit = client.get(f"/v1/documents/{job_id}/audit", headers=auth).json()
        locale_events = [e for e in audit["events"]
                         if e["event_type"] == "pipeline.locale.flagged"]
        assert locale_events
        assert locale_events[0]["payload"]["non_latin_ratio"] == 0.92
        assert "raw_text" not in locale_events[0]["payload"]

        # Downweight applied: doctamper confidence is half of the unflagged
        # run (both carry the same §9.2 recompression scale for these bytes).
        from fdp.pipelines.jpeg import _laundering_confidence_scale

        by_module = {m["module"]: m for m in _modules(client, auth, job_id)}
        ctx = PipelineContext(job_id="ml3", page_index=0, source_kind="native_image")
        unflagged = doctamper.run(data, ctx, _laundering_confidence_scale(data))
        assert by_module["jpeg.doctamper"]["confidence"] == pytest.approx(
            unflagged.confidence * 0.5
        )


# ---------------------------------------------------------------------------
# §11: adversarial input that hangs a model / module errors
# ---------------------------------------------------------------------------

class _HangingModel:
    name = "Hanging"
    reads_compression_history = False

    def infer(self, image, ctx):
        time.sleep(0.5)


def test_model_hang_hits_per_module_timeout(monkeypatch):
    monkeypatch.setattr(neural, "_MODEL_TIMEOUT_S", 0.05)
    monkeypatch.setattr(neural, "get_model", lambda name: _HangingModel())
    ctx = PipelineContext(job_id="hang", page_index=0, source_kind="native_image")
    with pytest.raises(TimeoutError, match="per-module timeout"):
        neural.infer_model("CAT-Net", _unique_jpeg("hang probe"), ctx, "jpeg")


def test_hung_model_marks_module_errored_pipeline_continues(monkeypatch):
    """§11: the hang becomes one errored ModuleResult; every other module
    still reports — never the whole job."""
    monkeypatch.setattr(neural, "_MODEL_TIMEOUT_S", 0.05)
    real_get_model = neural.get_model

    def hang_catnet_only(name):
        return _HangingModel() if name == "CAT-Net" else real_get_model(name)

    monkeypatch.setattr(neural, "get_model", hang_catnet_only)
    ctx = PipelineContext(job_id="hang2", page_index=0, source_kind="native_image")
    results, _, _ = run_jpeg_neural(_unique_jpeg("hang pipeline probe"), ctx)

    by_module = {r.module: r for r in results}
    assert "TimeoutError" in (by_module["jpeg.catnet"].error or "")
    assert by_module["jpeg.trufor"].error is None  # the rest ran normally


# ---------------------------------------------------------------------------
# §11/§6: duplicate submission — dedupe + cross-document reuse record
# ---------------------------------------------------------------------------

def test_duplicate_submission_dedupes_and_records_reuse(client, auth):
    data = _unique_jpeg("duplicate submission probe")
    first = _post(client, auth, data, "claim_A.jpg")
    second = _post(client, auth, data, "claim_B.jpg")

    assert second["job_id"] == first["job_id"]
    assert second.get("deduplicated") is True

    result = _poll(client, auth, first["job_id"])
    assert result["cross_document"]["duplicate_submission"] is True
    resubs = result["cross_document"]["resubmissions"]
    assert resubs and resubs[0]["filename"] == "claim_B.jpg"
    assert resubs[0]["matched_by"] == "content_hash"

    audit = client.get(f"/v1/documents/{first['job_id']}/audit", headers=auth).json()
    assert any(e["event_type"] == "job.resubmitted" for e in audit["events"])


def test_idempotency_key_dedupes(client, auth):
    data = _unique_jpeg("idempotency probe")
    key = {"Idempotency-Key": f"idem-{uuid.uuid4().hex}"}
    first = _post(client, auth, data, "a.jpg", headers={**auth, **key})
    second = _post(client, auth, data, "a.jpg", headers={**auth, **key})
    assert second["job_id"] == first["job_id"]
    assert second.get("deduplicated") is True
