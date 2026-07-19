"""
Phase 4 — Global Synthesis Node (§10): cross-doc reuse, fully-synthetic
verdict, worst-case rollup, calibrated rule-based fusion, forced review,
review API, and the full POST→poll→envelope flow in stub mode.
"""

from __future__ import annotations

import io

import pytest
from PIL import Image

from fdp.models.base import ImageInput, InferContext
from fdp.models.registry import get_model
from fdp.pipelines.common.content_extract import npi_checksum_valid
from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.jpeg import mllm_rationale
from fdp.schemas.methods import ForgeryMethod
from fdp.store.blobs import LocalBlobStore
from fdp.store.jobs import JobRecord, get_job_store
from fdp.synthesis.calibration import band_for, calibrate
from fdp.synthesis.cross_doc import find_reuse_hits
from fdp.synthesis.fully_synthetic import check_arithmetic, evaluate, validate_providers
from fdp.synthesis.fusion import fuse, soft_aggregate
from fdp.synthesis.registry_client import StubProviderRegistry
from fdp.synthesis.rollup import most_severe_band, rollup_raw_risk
from fdp.synthesis.weights import load_weights
from tests.fixture_builders import build_edited_pdf, build_tampered_jpeg

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

CONFIG = load_weights()


def _module(method: str = "Splicing", sub_score: float = 0.5,
            confidence: float = 0.8, page_index: int | None = 0,
            tag: str = "PIXEL_MASK", **evidence) -> dict:
    return {
        "module": "test.module",
        "forgery_method": method,
        "pipeline": "jpeg",
        "page_index": page_index,
        "sub_score": sub_score,
        "confidence": confidence,
        "deterministic": False,
        "error": None,
        "evidence": {"tag": tag, **evidence},
    }


def _sdifl_score(data: bytes) -> float:
    model = get_model("SDiFL")
    return model.infer(
        ImageInput(original_bytes=data, true_format="jpeg"),
        InferContext(job_id="t", model_name="SDiFL"),
    ).sub_score


def _craft_jpeg(predicate, label: str) -> bytes:
    """Deterministically search for a real JPEG whose content-hash-seeded SDiFL
    stub score satisfies `predicate` — same bytes, same score, every run."""
    for seed in range(300):
        img = Image.new("RGB", (64, 64), (seed % 256, (seed * 7) % 256, 180))
        img.putpixel((1, 1), (255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        data = buf.getvalue()
        if predicate(_sdifl_score(data)):
            return data
    raise AssertionError(f"no JPEG found with SDiFL score {label}")


@pytest.fixture(scope="module")
def jpeg_above_trigger() -> bytes:
    return _craft_jpeg(lambda s: s >= CONFIG.forced_review.aigc_trigger, "above trigger")


@pytest.fixture(scope="module")
def jpeg_below_trigger() -> bytes:
    return _craft_jpeg(lambda s: s < CONFIG.forced_review.aigc_trigger, "below trigger")


@pytest.fixture
def ctx(tmp_path) -> PipelineContext:
    return PipelineContext(
        job_id="syn_test", page_index=0, source_kind="native_image",
        blob_store=LocalBlobStore(tmp_path),
    )


def _luhn_valid_npi(prefix: str) -> str:
    for tail in range(10**(10 - len(prefix) - 1), 10**(10 - len(prefix))):
        candidate = prefix + str(tail)
        if npi_checksum_valid(candidate):
            return candidate
    raise AssertionError("no Luhn-valid NPI for prefix")


# ---------------------------------------------------------------------------
# Calibration (§10.4.3)
# ---------------------------------------------------------------------------

class TestCalibration:
    def test_hits_control_points(self):
        curve = [[0.0, 0.0], [0.5, 0.35], [1.0, 0.92]]
        assert calibrate(0.0, curve) == 0.0
        assert calibrate(0.5, curve) == 0.35
        assert calibrate(1.0, curve) == 0.92

    def test_interpolates_and_stays_monotone(self):
        curve = CONFIG.calibration_curve
        values = [calibrate(x / 100, curve) for x in range(101)]
        assert values == sorted(values)  # monotone — preserves ranking

    def test_conservative_never_reaches_one(self):
        assert calibrate(1.0, CONFIG.calibration_curve) < 1.0

    def test_non_monotone_curve_rejected(self):
        with pytest.raises(ValueError):
            calibrate(0.5, [[0.0, 0.5], [1.0, 0.2]])

    def test_bands(self):
        assert band_for(0.1, 0.3, 0.65) == "clear"
        assert band_for(0.5, 0.3, 0.65) == "review"
        assert band_for(0.9, 0.3, 0.65) == "likely_forged"


# ---------------------------------------------------------------------------
# Soft aggregation + hard rules (§10.4)
# ---------------------------------------------------------------------------

class TestFusion:
    def test_soft_aggregate_confidence_weighting(self):
        # The high-confidence module should dominate the aggregate.
        score, _ = soft_aggregate([
            _module(sub_score=0.9, confidence=0.9),
            _module(sub_score=0.1, confidence=0.1),
        ])
        assert score > 0.7

    def test_errored_modules_drop_out_of_score(self):
        score, confidence = soft_aggregate([
            _module(sub_score=1.0, confidence=0.0),  # errored (invariant #7)
        ])
        assert score == 0.0
        assert confidence == 0.0  # ...but they drag aggregate confidence down

    def test_valid_signature_ceiling(self):
        result = fuse(0.95, 0.9, signature_authentic=True, npi_valid=None,
                      arithmetic_consistent=None, cross_doc_reuse=False)
        assert result.risk_score <= CONFIG.hard_rules.valid_signature_ceiling
        assert any("ceiling" in r for r in result.applied_rules)

    def test_invalid_npi_floor(self):
        result = fuse(0.0, 0.9, signature_authentic=False, npi_valid=False,
                      arithmetic_consistent=None, cross_doc_reuse=False)
        assert result.risk_score >= CONFIG.hard_rules.invalid_npi_floor
        assert result.risk_band == "likely_forged"

    def test_arithmetic_floor(self):
        result = fuse(0.0, 0.9, signature_authentic=False, npi_valid=None,
                      arithmetic_consistent=False, cross_doc_reuse=False)
        assert result.risk_score >= CONFIG.hard_rules.arithmetic_inconsistent_floor

    def test_cross_doc_reuse_floor(self):
        result = fuse(0.0, 0.9, signature_authentic=False, npi_valid=None,
                      arithmetic_consistent=None, cross_doc_reuse=True)
        assert result.risk_score >= CONFIG.hard_rules.cross_doc_reuse_floor

    def test_reuse_overrides_signature_ceiling(self):
        result = fuse(0.95, 0.9, signature_authentic=True, npi_valid=None,
                      arithmetic_consistent=None, cross_doc_reuse=True)
        assert result.risk_score >= CONFIG.hard_rules.cross_doc_reuse_floor

    def test_npi_floor_suppressed_under_valid_signature(self):
        # §10.4.1: only reuse may override the signature ceiling.
        result = fuse(0.95, 0.9, signature_authentic=True, npi_valid=False,
                      arithmetic_consistent=None, cross_doc_reuse=False)
        assert result.risk_score <= CONFIG.hard_rules.valid_signature_ceiling

    def test_unknowns_trigger_no_floors(self):
        result = fuse(0.0, 0.9, signature_authentic=False, npi_valid=None,
                      arithmetic_consistent=None, cross_doc_reuse=False)
        assert result.risk_score == 0.0
        assert result.applied_rules == []

    def test_hostile_editor_floor_escalates_to_likely_forged(self):
        # The dilution trap: a flattened re-export makes the structural modules
        # score a confident 0, so the raw aggregate is ~0 ("clear"). The hard
        # floor must lift it past tau_high into likely_forged regardless.
        result = fuse(0.0, 0.9, signature_authentic=False, npi_valid=None,
                      arithmetic_consistent=None, cross_doc_reuse=False,
                      hostile_editor_detected=True)
        assert result.risk_score >= CONFIG.hard_rules.hostile_editor_floor
        assert result.risk_band == "likely_forged"
        assert any("editor" in r or "re-export" in r for r in result.applied_rules)

    def test_hostile_editor_suppressed_under_valid_signature(self):
        # A validly-signed document covering its current bytes is authentic even
        # if a tool re-emitted it: the ceiling holds, like the npi/arithmetic floors.
        result = fuse(0.95, 0.9, signature_authentic=True, npi_valid=None,
                      arithmetic_consistent=None, cross_doc_reuse=False,
                      hostile_editor_detected=True)
        assert result.risk_score <= CONFIG.hard_rules.valid_signature_ceiling

    def test_hostile_editor_default_false_is_backward_compatible(self):
        # Existing callers that omit the new kwarg must behave exactly as before.
        result = fuse(0.0, 0.9, signature_authentic=False, npi_valid=None,
                      arithmetic_consistent=None, cross_doc_reuse=False)
        assert result.risk_score == 0.0

    def test_fully_synthetic_floor_escalates_to_likely_forged(self):
        # The same dilution trap as the hostile-editor case: a born-digital
        # AI/template doc has no structural edits, so raw_soft ~0 (clear).
        # The hard floor must lift it past tau_high into likely_forged.
        result = fuse(0.0, 0.9, signature_authentic=False, npi_valid=None,
                      arithmetic_consistent=None, cross_doc_reuse=False,
                      fully_synthetic_detected=True)
        assert result.risk_score >= CONFIG.hard_rules.fully_synthetic_floor
        assert result.risk_band == "likely_forged"
        assert any("born-digital" in r or "synthetic" in r for r in result.applied_rules)

    def test_fully_synthetic_suppressed_under_valid_signature(self):
        # A document with a valid cryptographic signature covering its current
        # bytes is authentic even if AI-generated: the ceiling holds.
        result = fuse(0.95, 0.9, signature_authentic=True, npi_valid=None,
                      arithmetic_consistent=None, cross_doc_reuse=False,
                      fully_synthetic_detected=True)
        assert result.risk_score <= CONFIG.hard_rules.valid_signature_ceiling

    def test_fully_synthetic_default_false_is_backward_compatible(self):
        # Existing callers that omit the new kwarg must behave exactly as before.
        result = fuse(0.0, 0.9, signature_authentic=False, npi_valid=None,
                      arithmetic_consistent=None, cross_doc_reuse=False)
        assert result.risk_score == 0.0


# ---------------------------------------------------------------------------
# Rollup (§10.3) — worst-case escalation
# ---------------------------------------------------------------------------

class TestRollup:
    def test_dominated_by_max_not_mean(self):
        # One forged page among many clean ones must NOT average away.
        forged = [_module(sub_score=0.9, confidence=0.95)]
        clean = [_module(sub_score=0.05, confidence=0.95)]
        by_page = {0: forged, **{i: clean for i in range(1, 10)}}
        raw = rollup_raw_risk(by_page)
        worst, _ = soft_aggregate(forged)
        assert raw >= worst                      # never below the worst page
        mean = sum(soft_aggregate(m)[0] for m in by_page.values()) / len(by_page)
        assert raw > mean * 2                    # nowhere near the mean

    def test_most_severe_band_wins(self):
        from fdp.schemas.results import PageResult

        pages = [
            PageResult(page_index=0, source_kind="native_text", modules=[],
                       page_risk=0.1, page_band="clear"),
            PageResult(page_index=1, source_kind="embedded_image", modules=[],
                       page_risk=0.9, page_band="likely_forged"),
        ]
        assert most_severe_band(pages) == "likely_forged"


# ---------------------------------------------------------------------------
# Fully-synthetic (§10.2)
# ---------------------------------------------------------------------------

class TestFullySynthetic:
    def test_arithmetic_consistent_subset_sum(self):
        # total = subtotal + tax, subtotal also present
        assert check_arithmetic(["110.00", "100.00", "10.00"]) is True

    def test_arithmetic_inconsistent(self):
        assert check_arithmetic(["100.00", "60.00", "30.00"]) is False

    def test_arithmetic_receipt_forgery_inflated_line_items(self):
        # McDonald's-style forgery: line items (25.40+25.50+1.00=51.90) don't
        # match the stated total (38.90), but Cash Tendered (50.00) still equals
        # Total + Change (38.90+11.10). The old code returned True because it
        # only checked the max; the two-pass check catches the mismatch.
        amounts = ["50.00", "38.90", "38.90", "25.50", "25.40", "11.10", "2.20", "1.00"]
        assert check_arithmetic(amounts) is False

    def test_arithmetic_clean_receipt_with_cash_tendered(self):
        # Original (non-forged) receipt: 1 GrilChicBgr at 12.50.
        # 25.40 + 12.50 + 1.00 = 38.90 = stated total. Cash 50.00 − change 11.10.
        amounts = ["50.00", "38.90", "38.90", "25.40", "12.50", "11.10", "2.20", "1.00"]
        assert check_arithmetic(amounts) is True

    def test_arithmetic_unknown_with_too_few_amounts(self):
        assert check_arithmetic(["100.00"]) is None
        assert check_arithmetic([]) is None

    def test_stub_registry_999_prefix_not_registered(self):
        registry = StubProviderRegistry()
        bad_npi = _luhn_valid_npi("999")
        good_npi = _luhn_valid_npi("123")
        assert registry.provider_exists(bad_npi) is False
        assert registry.provider_exists(good_npi) is True
        assert validate_providers([bad_npi], registry) is False
        assert validate_providers([], registry) is None

    def test_invalid_npi_drives_suspected_verdict(self):
        verdict = evaluate(
            [{"amounts": [], "provider_ids": [_luhn_valid_npi("999")]}], [])
        assert verdict["npi_valid"] is False
        assert verdict["verdict"] == "fully_synthetic_suspected"

    def test_aigc_plus_bad_arithmetic_drives_suspected_verdict(self):
        verdict = evaluate(
            [{"amounts": ["100.00", "60.00", "30.00"], "provider_ids": []}],
            [{"page_index": 0, "pipeline": "jpeg", "signal": 0.9}],
        )
        assert verdict["verdict"] == "fully_synthetic_suspected"

    def test_aigc_untrusted_pipeline_excluded_from_score(self, monkeypatch):
        """ROADMAP C2: a signal from a pipeline NOT in aigc_trusted_pipelines
        must not drive the fully-synthetic verdict, even at a high score —
        this is the PNG-noise-vs-JPEG-signal decoupling the C2 classifier's
        near-chance PNG AUC (0.464) requires."""
        cfg = load_weights()
        monkeypatch.setattr(cfg.forced_review, "aigc_trusted_pipelines", ["jpeg"])
        verdict = evaluate(
            [{"amounts": ["100.00", "60.00", "30.00"], "provider_ids": []}],
            [{"page_index": 0, "pipeline": "png", "signal": 0.9}],
        )
        assert verdict["aigc_score"] is None
        assert verdict["verdict"] != "fully_synthetic_suspected"

    def test_all_unknown_is_indeterminate(self):
        assert evaluate([], [])["verdict"] == "indeterminate"

    def test_born_digital_synthetic_kwarg_drives_suspected_verdict(self):
        # born_digital_synthetic=True with no other signals fires the verdict.
        verdict = evaluate([], [], born_digital_synthetic=True)
        assert verdict["verdict"] == "fully_synthetic_suspected"
        assert verdict["verdict_basis"] is not None
        assert "born-digital" in verdict["verdict_basis"]

    def test_born_digital_synthetic_false_does_not_fire(self):
        # Default (False) must leave indeterminate when no other signal fires.
        assert evaluate([], [], born_digital_synthetic=False)["verdict"] == "indeterminate"

    def test_born_digital_synthetic_verdict_basis_preserved(self):
        # The verdict_basis field must always be present in the returned dict.
        verdict_no = evaluate([], [])
        assert "verdict_basis" in verdict_no
        verdict_yes = evaluate([], [], born_digital_synthetic=True)
        assert verdict_yes["verdict_basis"] is not None


# ---------------------------------------------------------------------------
# Cross-document reuse (§10.1)
# ---------------------------------------------------------------------------

def test_cross_doc_reuse_hit():
    store = get_job_store()
    hashes = {"page_index": 0, "source_kind": "native_image",
              "phash": "a" * 16, "dhash": "b" * 16}
    store.create_job(JobRecord(job_id="xdoc_prior", page_hashes=[hashes]))

    # stub_mode=False: exercise the REAL corpus-matching path, not fabrication.
    result = find_reuse_hits("xdoc_new", [dict(hashes)], store, stub_mode=False)
    hits = [h for h in result["reused_image_hits"]
            if h["matched_job_id"] == "xdoc_prior"]
    assert hits and hits[0]["phash_distance"] == 0
    assert result["phash_checked"] is True


def test_cross_doc_dedupes_and_caps_noisy_corpus():
    """§6.6: a corpus full of identical pages collapses to ≤5 distinct hits,
    one (closest) per matched job — not a cartesian explosion of phash:0 rows."""
    store = get_job_store()
    mine = {"page_index": 0, "source_kind": "native_image",
            "phash": "c" * 16, "dhash": "d" * 16}
    # 12 prior jobs, each with 3 identical pages → 36 raw matches pre-dedupe.
    for j in range(12):
        store.create_job(JobRecord(
            job_id=f"dup_prior_{j}",
            page_hashes=[dict(mine, page_index=p) for p in range(3)],
        ))
    store.create_job(JobRecord(job_id="dup_new", content_hash="f" * 64))

    result = find_reuse_hits("dup_new", [dict(mine)], store, stub_mode=False)
    hits = result["reused_image_hits"]
    assert len(hits) <= 5                                   # hard cap
    matched = [h["matched_job_id"] for h in hits]
    assert len(matched) == len(set(matched))               # one per matched job


def test_stub_mode_fabricates_plausible_hits_when_corpus_empty():
    """§6.6: in stub mode, an empty corpus yields a small deterministic set of
    plausible hits (non-zero distances, ≤5, unique ids) so the demo UI is live."""
    store = get_job_store()
    store.create_job(JobRecord(job_id="stubx", content_hash="ab12cd34" * 8))

    result = find_reuse_hits("stubx", [], store, stub_mode=True)
    hits = result["reused_image_hits"]
    assert 1 <= len(hits) <= 5
    assert len({h["matched_job_id"] for h in hits}) == len(hits)   # unique
    assert all(h["phash_distance"] > 0 for h in hits)              # non-zero
    assert all(h.get("stub_generated") for h in hits)

    # Deterministic: same content hash → identical fabricated hits.
    again = find_reuse_hits("stubx", [], store, stub_mode=True)
    assert again["reused_image_hits"] == hits

    # And NOT fabricated when stub mode is off.
    assert find_reuse_hits("stubx", [], store, stub_mode=False)["reused_image_hits"] == []


# ---------------------------------------------------------------------------
# §13 naming decision — mllm_rationale emits by trigger
# ---------------------------------------------------------------------------

class TestMllmNaming:
    def test_diffusion_driver_emits_ai_inpainting(self, ctx, jpeg_above_trigger):
        result, signal, confidence = mllm_rationale.run(jpeg_above_trigger, ctx)
        assert signal >= CONFIG.forced_review.aigc_trigger
        assert confidence is not None
        assert result.forgery_method == ForgeryMethod.AI_INPAINTING
        assert "collapse zone" in (result.evidence.rationale or "")

    def test_rationale_only_emits_explainable(self, ctx, jpeg_below_trigger):
        result, signal, confidence = mllm_rationale.run(jpeg_below_trigger, ctx)
        assert signal < CONFIG.forced_review.aigc_trigger
        assert confidence is not None
        assert result.forgery_method == ForgeryMethod.EXPLAINABLE_DETECTION
        assert result.evidence.rationale  # written rationale always present


# ---------------------------------------------------------------------------
# API end-to-end (stub mode): POST → poll → full §5 envelope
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


def test_api_jpeg_full_envelope(client, auth):
    job_id = _post(client, auth, build_tampered_jpeg(), "bill.jpg")
    result = client.get(f"/v1/documents/{job_id}", headers=auth).json()

    assert result["status"] in ("completed", "needs_review")
    assert isinstance(result["risk_score"], float)
    assert result["risk_band"] in ("clear", "review", "likely_forged")
    assert result["completed_at"] is not None

    [page] = result["pages"]
    assert page["source_kind"] == "native_image"
    modules = {m["module"] for m in page["modules"]}
    # CPU + neural halves both present
    assert {"jpeg.ela", "jpeg.exif_metadata", "jpeg.catnet", "jpeg.doctamper",
            "jpeg.mantranet", "jpeg.trufor", "jpeg.mllm_rationale"} <= modules
    assert 0.0 <= page["page_risk"] <= 1.0

    index = result["evidence_index"]
    assert index["RISK_SCORE"] == result["risk_score"]
    assert index["PIXEL_MASK"]          # masks persisted as evidence
    assert index["MASK_RATIONALE"]      # MLLM mask + written rationale

    assert result["cross_document"]["phash_checked"] is True
    assert result["fully_synthetic"]["verdict"] in (
        "not_fully_synthetic", "fully_synthetic_suspected", "indeterminate")

    audit = client.get(f"/v1/documents/{job_id}/audit", headers=auth).json()
    events = [e["event_type"] for e in audit["events"]]
    for expected in ("synthesis.started", "synthesis.cross_document",
                     "synthesis.fully_synthetic", "synthesis.fusion",
                     "synthesis.completed"):
        assert expected in events
    # hash chain still linked through synthesis
    chain = audit["events"]
    for prev, cur in zip(chain, chain[1:]):
        assert cur["prev_hash"] == prev["hash"]


def test_api_pdf_full_envelope(client, auth):
    job_id = _post(client, auth, build_edited_pdf(), "claim.pdf")
    result = client.get(f"/v1/documents/{job_id}", headers=auth).json()

    assert result["status"] in ("completed", "needs_review")
    assert result["risk_score"] is not None
    page_modules = {m["module"] for p in result["pages"] for m in p["modules"]}
    assert {"pdf.object_tree", "pdf.xref_revisions",
            "pdf.metadata_regex", "pdf.signature"} <= page_modules
    index = result["evidence_index"]
    assert "REVISION_CHAIN" in index
    assert "SIGNATURE_FLAG" in index
    assert "RISK_SCORE" in index


def test_api_ai_inpainting_method_named_but_stub_confidence_does_not_force(
    client, auth, jpeg_above_trigger
):
    """§13 naming still fires on signal alone (AI_INPAINTING method emitted),
    but §10.5's forced-review gate now also requires aigc_trigger_conf
    (2026-07-15 forced-review-volume finding): the stub SDiFL's confidence is
    capped at 0.35 (models/stub.py), below the 0.40 gate, so a stub-range
    detection must NOT force review on its own -- see
    test_inpainting_coverage.py's test_aigc_high_signal_high_confidence_still_forces
    for the positive case (a genuinely confident detection still forces)."""
    job_id = _post(client, auth, jpeg_above_trigger, "inpainted.jpg")
    result = client.get(f"/v1/documents/{job_id}", headers=auth).json()

    # the AI_INPAINTING method was still emitted by the MLLM module (§13 naming
    # is driven by signal alone, independent of the forced-review confidence gate)
    methods = {m["forgery_method"] for p in result["pages"] for m in p["modules"]}
    assert ForgeryMethod.AI_INPAINTING in methods

    if result["forced_review"]:
        # some other §10.5 trigger (e.g. low-confidence aggregate) may still
        # legitimately force review on this fixture -- the one thing that must
        # NOT be true is that AI-inpainting-suspected is doing it off stub noise
        assert "AI-inpainting suspected" not in (result["forced_review_reason"] or "")


def test_api_cross_document_reuse_floor(client, auth):
    """§10.1: the same image under two claims → reuse hit + risk floor.

    The second submission is a RECOMPRESSED copy (different bytes, same
    picture): byte-identical resubmission is handled by §6 content-hash
    dedupe (Phase 5, tested separately) and never reaches perceptual hashing.
    """
    img = Image.new("RGB", (80, 80), (10, 200, 60))
    for x in range(80):
        img.putpixel((x, 40), (0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    data = buf.getvalue()

    rebuf = io.BytesIO()
    Image.open(io.BytesIO(data)).save(rebuf, format="JPEG", quality=85)
    recompressed = rebuf.getvalue()
    assert recompressed != data

    _post(client, auth, data, "receipt_claim_A.jpg")
    second = _post(client, auth, recompressed, "receipt_claim_B.jpg")

    result = client.get(f"/v1/documents/{second}", headers=auth).json()
    assert result["cross_document"]["reused_image_hits"]
    assert result["risk_score"] >= CONFIG.hard_rules.cross_doc_reuse_floor


# ---------------------------------------------------------------------------
# Review API (§6) — verdict + queue
# ---------------------------------------------------------------------------

class TestReviewApi:
    def _make_review_job(self, job_id: str) -> None:
        get_job_store().create_job(JobRecord(
            job_id=job_id, status="needs_review",
            synthesis={"risk_score": 0.5, "risk_band": "review",
                       "forced_review": True,
                       "forced_review_reason": "test", "evidence_index": {}},
        ))

    def test_verdict_transitions_to_completed_and_audits(self, client, auth):
        self._make_review_job("rev_job_1")
        response = client.post(
            "/v1/documents/rev_job_1/review", headers=auth,
            json={"verdict": "confirmed_forged", "notes": "amount altered"},
        )
        assert response.status_code == 200
        assert response.json()["status"] == "completed"

        job = get_job_store().get_job("rev_job_1")
        assert job.status == "completed"
        assert job.review["verdict"] == "confirmed_forged"

        events = [e.event_type for e in get_job_store().list_audit("rev_job_1")]
        assert "review.verdict" in events
        assert "review.completed" in events

    def test_verdict_on_non_review_job_409(self, client, auth):
        get_job_store().create_job(JobRecord(job_id="rev_job_2", status="completed"))
        response = client.post(
            "/v1/documents/rev_job_2/review", headers=auth,
            json={"verdict": "cleared"},
        )
        assert response.status_code == 409

    def test_verdict_unknown_job_404(self, client, auth):
        assert client.post(
            "/v1/documents/nope/review", headers=auth, json={"verdict": "cleared"},
        ).status_code == 404

    def test_queue_pagination(self, client, auth):
        for i in range(3):
            self._make_review_job(f"rev_queue_{i}")
        page1 = client.get("/v1/review/queue?page=1&page_size=2", headers=auth).json()
        assert page1["total"] >= 3
        assert len(page1["items"]) == 2
        page2 = client.get("/v1/review/queue?page=2&page_size=2", headers=auth).json()
        ids_1 = {i["job_id"] for i in page1["items"]}
        ids_2 = {i["job_id"] for i in page2["items"]}
        assert not ids_1 & ids_2  # disjoint pages


# ---------------------------------------------------------------------------
# Co-location family exclusions (§10.4 add-on)
# ---------------------------------------------------------------------------

class TestCoLocationFamilyExclusions:
    """Modules that produce systematic false clusters on authentic documents
    are excluded from the _FAMILY map and must not trigger co-location.

    PNG exclusions:
    - png.noise_residual: fires on ALL text blocks vs background (false sensor noise)
    - png.inpainting: fires on whitespace between text lines
    - png.doctamper_textsleuth: MLLM fires on all text regions, imprecise localization

    JPEG exclusions:
    - jpeg.mantranet: fires 0.97–0.99 (full-image) on authentic JPEG receipts —
      inversely correlated; its region always covers any OCR token.
    - jpeg.mllm_rationale: stub MLLM lands on densest text region of any receipt
      (forged and authentic alike) — non-discriminating localization.

    Confidence gate:
    - Modules with confidence < _MIN_CONFIDENCE (0.50) are excluded even if in _FAMILY.
      Prevents low-reliability model outputs (e.g. TruFor conf=0.36 on an authentic
      receipt) from triggering the co_located_high_value_floor.
    """

    def _region(self, x0=0.1, y0=0.1, x1=0.9, y1=0.9, score=0.9):
        return {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "score": score}

    def _mod(self, module: str, sub_score: float, confidence: float = 0.8):
        return {
            "module": module,
            "sub_score": sub_score,
            "confidence": confidence,
            "evidence": {"tag": "PIXEL_MASK", "regions": [self._region()]},
        }

    def _extracted(self) -> dict:
        return {
            "img_width": 100, "img_height": 100,
            "word_bboxes": [{"text": "$1,200.00", "x0": 10, "y0": 10, "x1": 90, "y1": 90}],
        }

    def test_noise_residual_excluded_from_colocation(self):
        """png.noise_residual is not in _FAMILY → cannot form a cluster."""
        from fdp.synthesis.co_location import evaluate

        modules = [
            self._mod("png.noise_residual", sub_score=0.95, confidence=0.500),
            self._mod("png.mantranet",      sub_score=1.00, confidence=1.000),
        ]
        result = evaluate({0: modules}, {0: self._extracted()})
        assert result.high_value_hit is False, (
            "png.noise_residual must not form a co-location cluster"
        )

    def test_inpainting_excluded_from_colocation(self):
        """png.inpainting is not in _FAMILY → cannot form a cluster."""
        from fdp.synthesis.co_location import evaluate

        modules = [
            self._mod("png.inpainting", sub_score=0.89, confidence=0.450),
            self._mod("png.mantranet",  sub_score=1.00, confidence=1.000),
        ]
        result = evaluate({0: modules}, {0: self._extracted()})
        assert result.high_value_hit is False, (
            "png.inpainting must not form a co-location cluster"
        )

    def test_doctamper_textsleuth_excluded_from_colocation(self):
        """png.doctamper_textsleuth is not in _FAMILY → cannot form a cluster."""
        from fdp.synthesis.co_location import evaluate

        modules = [
            self._mod("png.doctamper_textsleuth", sub_score=0.90, confidence=0.70),
            self._mod("png.mantranet",             sub_score=1.00, confidence=1.00),
        ]
        result = evaluate({0: modules}, {0: self._extracted()})
        assert result.high_value_hit is False, (
            "png.doctamper_textsleuth must not form a co-location cluster"
        )

    def test_jpeg_mllm_rationale_excluded_from_colocation(self):
        """jpeg.mllm_rationale is not in _FAMILY → cannot form a co-location cluster."""
        from fdp.synthesis.co_location import evaluate

        modules = [
            self._mod("jpeg.mllm_rationale", sub_score=0.85, confidence=0.92),
            self._mod("jpeg.catnet",         sub_score=0.90, confidence=0.75),
        ]
        result = evaluate({0: modules}, {0: self._extracted()})
        assert result.high_value_hit is False, (
            "jpeg.mllm_rationale must not form a co-location cluster (excluded from _FAMILY)"
        )

    def test_jpeg_low_confidence_excluded_from_colocation(self):
        """Modules with confidence < _MIN_CONFIDENCE must not trigger the floor."""
        from fdp.synthesis.co_location import evaluate

        # TruFor (noise) at conf=0.36 + NADQ (coefficient) at conf=0.50 — realistic
        # values seen on authentic CORD receipts where TruFor fires spuriously.
        modules = [
            self._mod("jpeg.trufor", sub_score=0.78, confidence=0.36),  # below gate
            self._mod("jpeg.nadq",   sub_score=0.61, confidence=0.50),  # at gate
        ]
        result = evaluate({0: modules}, {0: self._extracted()})
        assert result.high_value_hit is False, (
            "Low-confidence TruFor (conf=0.36) must not trigger co_located_high_value_floor"
        )

    def test_jpeg_ela_coefficient_can_corroborate(self):
        """jpeg.ela (ela family) + jpeg.catnet (coefficient) are in _FAMILY with
        adequate confidence → can form a legitimate co-location cluster for forged JPEGs."""
        from fdp.synthesis.co_location import evaluate

        modules = [
            self._mod("jpeg.ela",    sub_score=0.45, confidence=1.00),  # deterministic
            self._mod("jpeg.catnet", sub_score=0.80, confidence=0.75),
        ]
        result = evaluate({0: modules}, {0: self._extracted()})
        assert result.high_value_hit is True, (
            "jpeg.ela (ela) + jpeg.catnet (coefficient) should co-locate for genuine forgeries"
        )

    def test_png_prnu_mantranet_can_corroborate(self):
        """png.prnu_noiseprint (noise) + png.mantranet (copymove) ARE in _FAMILY
        and can co-locate for genuine PNG forgeries."""
        from fdp.synthesis.co_location import evaluate

        modules = [
            self._mod("png.prnu_noiseprint", sub_score=0.80, confidence=0.70),
            self._mod("png.mantranet",       sub_score=1.00, confidence=1.00),
        ]
        result = evaluate({0: modules}, {0: self._extracted()})
        assert result.high_value_hit is True, (
            "png.prnu_noiseprint + png.mantranet should co-locate for genuine PNG forgeries"
        )
