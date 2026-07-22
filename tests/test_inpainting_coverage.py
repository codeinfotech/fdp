"""ROADMAP A4 / GAP #2 — the silent AI-inpainting pass-through.

The AI-inpainting (SDiFL/MLLM) detector class is a stub on every backend this
machine runs. Its forced-review safety net previously fired only when the band
was already ≠ clear, so a clean-looking inpainted document passed SILENTLY.

This suite pins the fix:
  1. an unavailable inpainting detector is surfaced as a degraded-coverage
     marker in the envelope (never a silent clean verdict);
  2. under the configured coverage policy, such a document routes to review
     even when the band is clear;
  3. a fully-covered clear document is NOT force-routed (no queue flooding).
"""

from __future__ import annotations

import pytest

from fdp.schemas.methods import ForgeryMethod
from fdp.store.blobs import LocalBlobStore  # noqa: F401 (parity with other tests)
from fdp.store.jobs import JobRecord, MemoryJobStore
from fdp.synthesis import (
    _forced_review,
    _inpainting_coverage,
    _inpainting_policy_routes,
    synthesize,
)
from fdp.synthesis.weights import load_weights


# ── coverage detection ──────────────────────────────────────────────────────

def test_coverage_unavailable_from_sdifl_signal():
    unavailable, missing, no_sensor = _inpainting_coverage(
        module_results=[],
        aigc_signals=[{"pipeline": "png", "signal": None,
                       "available": False, "no_sensor_class": True}],
    )
    assert unavailable is True
    assert missing == ["AI-inpainting / diffusion (SDiFL)"]
    assert no_sensor is True


def test_coverage_unavailable_from_mllm_module():
    unavailable, missing, _ = _inpainting_coverage(
        module_results=[{"module": "jpeg.mllm_rationale",
                         "forgery_method": ForgeryMethod.AI_INPAINTING,
                         "unavailable": True}],
        aigc_signals=[{"pipeline": "jpeg", "signal": 0.0,
                       "available": True, "no_sensor_class": False}],
    )
    assert unavailable is True
    assert "AI-inpainting / MLLM rationale" in missing


def test_coverage_full_when_sdifl_available():
    unavailable, missing, _ = _inpainting_coverage(
        module_results=[],
        aigc_signals=[{"pipeline": "png", "signal": 0.1,
                       "available": True, "no_sensor_class": True}],
    )
    assert unavailable is False
    assert missing == []


# ── policy routing matrix ───────────────────────────────────────────────────

@pytest.mark.parametrize("policy,no_sensor,pipelines,expected", [
    ("off",             True,  {"png"},          False),
    ("no_sensor_class", True,  {"png"},          True),
    ("no_sensor_class", False, {"png"},          False),   # sensor photo → not routed
    ("no_sensor_class", True,  {"jpeg"},         True),
    ("all_png",         False, {"png"},          True),
    ("all_png",         False, {"jpeg"},         False),
    ("all_image",       False, {"jpeg"},         True),
    ("all_image",       False, {"png"},          True),
    ("no_sensor_class", True,  set(),            False),   # no image pages
    ("bogus_value",     True,  {"png"},          False),   # unknown → conservative
])
def test_policy_routes_matrix(policy, no_sensor, pipelines, expected):
    assert _inpainting_policy_routes(policy, no_sensor, pipelines) is expected


# ── forced-review integration at the function level ─────────────────────────

def _png_signal(available: bool, no_sensor: bool) -> dict:
    return {"pipeline": "png", "signal": None if not available else 0.1,
            "available": available, "no_sensor_class": no_sensor}


def test_clear_band_no_sensor_unavailable_forces_review():
    """(b) An unavailable inpainting detector on a no-sensor clear-band doc
    routes to review under the default no_sensor_class policy."""
    forced, reason = _forced_review(
        module_results=[], aigc_signals=[_png_signal(False, True)],
        aggregate_confidence=0.6, risk_band="clear")
    assert forced is True
    assert "AI-inpainting detector" in reason
    assert "routed to review" in reason


def test_clear_band_fully_covered_not_forced():
    """(c) A fully-covered clear-band doc is NOT force-routed — no flooding."""
    forced, reason = _forced_review(
        module_results=[], aigc_signals=[_png_signal(True, True)],
        aggregate_confidence=0.6, risk_band="clear")
    assert forced is False
    assert reason is None


def test_clear_band_sensor_photo_unavailable_not_forced_under_default():
    """A camera-sensor (photo) clear-band doc with SDiFL unavailable does NOT
    route under the no_sensor_class default — the policy is targeted."""
    forced, _ = _forced_review(
        module_results=[], aigc_signals=[_png_signal(False, False)],
        aggregate_confidence=0.6, risk_band="clear")
    assert forced is False


def test_non_clear_band_unavailable_still_routes():
    """The pre-existing safety net is preserved: an already-elevated band with
    an unavailable detector still routes (independent of the clear-band policy)."""
    forced, reason = _forced_review(
        module_results=[], aigc_signals=[_png_signal(False, False)],
        aggregate_confidence=0.6, risk_band="review")
    assert forced is True
    assert "band already elevated" in reason


# ── aigc_trigger confidence gate (2026-07-15 forced-review-volume finding) ──
# The stub SDiFL's sub_score is a content-hash-seeded placeholder in
# [0.30, 0.85] with confidence capped at 0.35 (models/stub.py) — against
# aigc_trigger=0.50 that fires on ~64% of ALL documents regardless of content
# (uniform-draw math). aigc_trigger_conf (0.40) gates the signal so stub noise
# in that range can no longer force review on its own; a real detection
# (confidence >= 0.40) still does.

def test_aigc_high_signal_low_confidence_does_not_force():
    """Stub-range confidence (<0.40) on a high SDiFL signal must NOT trigger
    the AI-inpainting-suspected path — this is the exact stub-noise scenario
    the confidence gate exists to suppress."""
    forced, reason = _forced_review(
        module_results=[],
        aigc_signals=[{"pipeline": "jpeg", "signal": 0.80, "confidence": 0.35,
                       "available": True, "no_sensor_class": False}],
        aggregate_confidence=0.6, risk_band="clear")
    assert forced is False
    assert reason is None


def test_aigc_high_signal_high_confidence_still_forces():
    """A genuinely confident detection (>= aigc_trigger_conf) must still force
    review — the §10.5 mandate is preserved for real signal, only stub noise
    in the same numeric range is suppressed."""
    forced, reason = _forced_review(
        module_results=[],
        aigc_signals=[{"pipeline": "jpeg", "signal": 0.80, "confidence": 0.75,
                       "available": True, "no_sensor_class": False}],
        aggregate_confidence=0.6, risk_band="clear")
    assert forced is True
    assert "AI-inpainting suspected" in reason


def test_aigc_missing_confidence_key_treated_as_zero():
    """A signal dict with no confidence key at all (legacy/incomplete data)
    must not force review via aigc_hit -- absence is not evidence of a real
    detection."""
    forced, reason = _forced_review(
        module_results=[],
        aigc_signals=[{"pipeline": "jpeg", "signal": 0.80,
                       "available": True, "no_sensor_class": False}],
        aggregate_confidence=0.6, risk_band="clear")
    assert forced is False


def test_aigc_untrusted_pipeline_signal_does_not_force(monkeypatch):
    """ROADMAP C2: with aigc_trusted_pipelines narrowed to ["jpeg"], a
    high-confidence PNG signal must not trigger aigc_hit — this is the
    decoupling the C2 classifier's near-chance PNG AUC (0.464) requires,
    distinct from the stub-noise confidence gate above."""
    cfg = load_weights()
    monkeypatch.setattr(cfg.forced_review, "aigc_trusted_pipelines", ["jpeg"])
    forced, reason = _forced_review(
        module_results=[],
        aigc_signals=[{"pipeline": "png", "signal": 0.80, "confidence": 0.75,
                       "available": True, "no_sensor_class": False}],
        aggregate_confidence=0.6, risk_band="clear")
    assert forced is False
    assert reason is None


def test_aigc_trusted_pipeline_signal_still_forces(monkeypatch):
    """A trusted-pipeline signal DOES force review — trust scoping suppresses
    only the untrusted format's noise, never the §10.5 mandate itself. (The
    schema default is [jpeg, png] — byte-identical to pre-C2 behavior — while
    weights.yaml ships [jpeg], adopted 2026-07-20 after the mps A/B; this test
    pins the trusted path with an explicit value so it holds under both.)"""
    from fdp.synthesis.weights import ForcedReview
    assert ForcedReview().aigc_trusted_pipelines == ["jpeg", "png"]
    cfg = load_weights()
    monkeypatch.setattr(cfg.forced_review, "aigc_trusted_pipelines", ["jpeg", "png"])
    forced, reason = _forced_review(
        module_results=[],
        aigc_signals=[{"pipeline": "png", "signal": 0.80, "confidence": 0.75,
                       "available": True, "no_sensor_class": False}],
        aggregate_confidence=0.6, risk_band="clear")
    assert forced is True
    assert "AI-inpainting suspected" in reason


def test_ai_inpainting_module_result_also_confidence_gated():
    """The second aigc_hit path (module_results carrying the AI_INPAINTING
    forgery_method directly) is gated the same way."""
    low_conf_module = {
        "module": "jpeg.mllm_rationale", "forgery_method": ForgeryMethod.AI_INPAINTING,
        "confidence": 0.30, "sub_score": 0.8,
    }
    forced, reason = _forced_review(
        module_results=[low_conf_module], aigc_signals=[],
        aggregate_confidence=0.6, risk_band="clear")
    assert forced is False

    high_conf_module = {**low_conf_module, "confidence": 0.75}
    forced, reason = _forced_review(
        module_results=[high_conf_module], aigc_signals=[],
        aggregate_confidence=0.6, risk_band="clear")
    assert forced is True
    assert "AI-inpainting suspected" in reason


# ── end-to-end envelope marker via synthesize() ─────────────────────────────

def _clean_module() -> dict:
    """A benign, healthy-confidence module so aggregate confidence clears the
    low-confidence forced-review threshold — isolating the inpainting-coverage
    path as the only variable under test."""
    return {
        "module": "png.chunk_metadata",
        "forgery_method": ForgeryMethod.PNG_CHUNK_TAMPERING,
        "pipeline": "png", "page_index": 0,
        "sub_score": 0.0, "confidence": 0.8, "deterministic": True,
        "error": None, "evidence": {"tag": "METADATA_FLAG"},
    }


def _make_job(store: MemoryJobStore, job_id: str, *, available: bool,
              no_sensor: bool) -> None:
    store.create_job(JobRecord(
        job_id=job_id,
        status="processing",
        true_format="png",
        module_results=[_clean_module()],
        page_hashes=[],
        extracted_content=[],
        aigc_signals=[{"page_index": 0, "pipeline": "png",
                       "signal": None if not available else 0.1,
                       "available": available, "no_sensor_class": no_sensor}],
    ))


def test_envelope_carries_degraded_marker_when_unavailable():
    """(a) A PNG doc whose inpainting-class detector is stubbed → the envelope
    carries the degraded-coverage marker (never a silent clean verdict)."""
    store = MemoryJobStore()
    _make_job(store, "cov_unavail", available=False, no_sensor=True)
    synthesize("cov_unavail", store=store)
    job = store.get_job("cov_unavail")
    coverage = job.synthesis["coverage"]
    assert coverage is not None
    assert coverage["degraded"] is True
    assert "AI-inpainting / diffusion (SDiFL)" in coverage["missing"]
    # (b) and it landed in the review queue despite a clean band.
    assert job.status == "needs_review"
    assert job.synthesis["forced_review"] is True


def test_envelope_no_marker_when_covered():
    """(c) A fully-covered PNG doc → no coverage marker, not force-routed."""
    store = MemoryJobStore()
    _make_job(store, "cov_ok", available=True, no_sensor=True)
    synthesize("cov_ok", store=store)
    job = store.get_job("cov_ok")
    assert job.synthesis["coverage"] is None
    assert job.synthesis["forced_review"] is False
    assert job.status == "completed"
