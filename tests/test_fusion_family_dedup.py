"""
ROADMAP A6 / GAP #10 — correlated-family cap in the soft aggregation paths.

The co-location hard-rule path already refuses to count two DCT-coefficient
detectors as independent corroboration; the soft aggregate and learned head
did not, so ADQ/NADQ/BAG/ghost jointly inflated benign editor re-saves.

Regression anchor: tests/fixtures/benign_resave_receipt.jpg — a real receipt
photo (CORD, fit-pool side of the locked benchmark, never benchmark data)
saved q85 then re-saved q85, the classic "opened in an editor and saved with
defaults" pattern. Before this fix it crossed the review threshold on stacked
DCT signals (ELA 0.87 + BAG 0.79 + NADQ 0.37 + ghost, learned-head path);
it must read `clear` now.

Converse guarantee: a genuinely localized forgery (≤1 coefficient-family
member firing) is numerically UNCHANGED, and a forgery with redundant
coefficient hits keeps its band (observed on DocTamper FCD: review before →
review after; escalation beyond that is the co-location floor's job, where
coefficient+ELA counts as two independent families).
"""
from __future__ import annotations

import math
import pathlib

import pytest

from fdp.synthesis.fusion import correlated_family_drops, soft_aggregate
from fdp.synthesis.weights import load_weights

FIXTURES = pathlib.Path(__file__).parent / "fixtures"
BENIGN_RESAVE = FIXTURES / "benign_resave_receipt.jpg"


def _mod(module: str, sub: float, conf: float = 0.5,
         method: str = "Splicing") -> dict:
    return {"module": module, "forgery_method": method,
            "sub_score": sub, "confidence": conf, "error": None}


def _head_risk(head_scores: dict[str, float], cfg) -> float:
    from fdp.synthesis.calibration import calibrate
    logit = cfg.fusion_head_intercept + sum(
        c * head_scores.get(k, 0.0) for k, c in cfg.fusion_head.items())
    return calibrate(1.0 / (1.0 + math.exp(-logit)), cfg.calibration_curve)


def _pipeline_head_risk(data: bytes, dedup: bool) -> float:
    """Run the real JPEG classical pipeline + calibration + learned head,
    exactly as synthesize() does for a JPEG document."""
    from fdp.pipelines.common.context import PipelineContext
    from fdp.pipelines.jpeg import run_jpeg_cpu
    from fdp.synthesis import _calibrate_modules

    cfg = load_weights()
    ctx = PipelineContext(job_id="t", page_index=0, source_kind="native_image")
    mods = [r.model_dump(mode="json") for r in run_jpeg_cpu(data, ctx)]
    cal = _calibrate_modules(mods, cfg)
    head_scores = {m["module"]: float(m["sub_score"] or 0.0) for m in cal}
    if dedup:
        contrib = {k: cfg.fusion_head.get(k, 0.0) * v for k, v in head_scores.items()}
        for k in correlated_family_drops(head_scores, contrib):
            head_scores[k] = 0.0
    return _head_risk(head_scores, cfg)


# ── the regression case ──────────────────────────────────────────────────────

@pytest.mark.skipif(not BENIGN_RESAVE.exists(), reason="fixture not present")
def test_benign_resave_no_longer_crosses_review_on_stacked_dct():
    cfg = load_weights()
    data = BENIGN_RESAVE.read_bytes()
    before = _pipeline_head_risk(data, dedup=False)
    after = _pipeline_head_risk(data, dedup=True)
    # The pre-fix behavior this test was built from: stacked coefficient
    # signals push a benign re-save into the review band.
    assert before >= cfg.bands.tau_low, (
        "fixture no longer reproduces the stacked-DCT review case "
        f"(before={before:.3f}) — recalibration changed the landscape; "
        "rebuild the fixture or retire this half of the assert")
    assert after < cfg.bands.tau_low, (
        f"benign q85->q85 re-save still not clear after dedup (after={after:.3f})")
    assert after <= before


@pytest.mark.skipif(not BENIGN_RESAVE.exists(), reason="fixture not present")
def test_dedup_suppresses_redundant_family_members_only():
    """On the benign fixture ≥2 coefficient members fire; exactly one survives."""
    from fdp.pipelines.common.context import PipelineContext
    from fdp.pipelines.jpeg import run_jpeg_cpu
    from fdp.synthesis import _calibrate_modules

    cfg = load_weights()
    ctx = PipelineContext(job_id="t", page_index=0, source_kind="native_image")
    mods = [r.model_dump(mode="json") for r in run_jpeg_cpu(BENIGN_RESAVE.read_bytes(), ctx)]
    cal = _calibrate_modules(mods, cfg)
    scores = {m["module"]: float(m["sub_score"] or 0.0) for m in cal}
    contrib = {k: cfg.fusion_head.get(k, 0.0) * v for k, v in scores.items()}
    drops = correlated_family_drops(scores, contrib)
    assert drops, "expected redundant coefficient-family members to be dropped"
    coeff = {"jpeg.adq", "jpeg.nadq", "jpeg.bag", "jpeg.jpeg_ghost", "jpeg.catnet"}
    assert drops <= coeff, f"dedup must never touch non-coefficient modules: {drops}"
    firing = {m for m in coeff if scores.get(m, 0.0) >= 0.30 and contrib.get(m, 0.0) > 0}
    assert len(firing - drops) == 1, "exactly one family voice must survive"


# ── the converse guarantees ──────────────────────────────────────────────────

def test_localized_forgery_single_family_member_is_unchanged():
    """≤1 coefficient member firing → dedup is a no-op, bit-for-bit."""
    cfg = load_weights()
    modules = [
        _mod("jpeg.nadq", 0.90, 0.6),
        _mod("jpeg.ela", 0.90, 0.6, method="Direct pixel edit + re-save"),
        _mod("jpeg.exif_metadata", 0.0, 0.3, method="EXIF metadata forgery"),
    ]
    with_dedup = soft_aggregate(modules, cfg)
    no_dedup = soft_aggregate(modules, cfg.model_copy(
        update={"correlated_family_dedup": False}))
    assert with_dedup == no_dedup


def test_genuine_stacked_forgery_keeps_its_band():
    """A forgery where two coefficient members genuinely fire keeps the review
    band (measured on DocTamper FCD docs: review before -> review after).
    Escalation past review is owned by the co-location floor / hard rules,
    which this dedup does not touch."""
    cfg = load_weights()
    # Mirror of a measured FCD forged doc: ela 0.87, nadq 0.67, bag 0.79.
    head_scores = {"jpeg.ela": 0.87, "jpeg.nadq": 0.67, "jpeg.bag": 0.79,
                   "jpeg.jpeg_ghost": 0.0, "jpeg.catnet": 0.0}
    before = _head_risk(head_scores, cfg)
    contrib = {k: cfg.fusion_head.get(k, 0.0) * v for k, v in head_scores.items()}
    deduped = dict(head_scores)
    for k in correlated_family_drops(head_scores, contrib):
        deduped[k] = 0.0
    after = _head_risk(deduped, cfg)
    from fdp.synthesis.calibration import band_for
    assert band_for(before, cfg.bands.tau_low, cfg.bands.tau_high) == "review"
    assert band_for(after, cfg.bands.tau_low, cfg.bands.tau_high) == "review", (
        f"forgery band degraded by dedup: {after:.3f}")


def test_negative_coefficient_members_never_deduped():
    """jpeg_ghost has a negative learned coefficient — zeroing it would RAISE
    risk on benign docs. Members with non-positive contribution are exempt."""
    cfg = load_weights()
    scores = {"jpeg.jpeg_ghost": 0.65, "jpeg.bag": 0.79}
    contrib = {k: cfg.fusion_head.get(k, 0.0) * v for k, v in scores.items()}
    drops = correlated_family_drops(scores, contrib)
    assert "jpeg.jpeg_ghost" not in drops


def test_soft_aggregate_dedup_keeps_strongest_voice():
    """Three coefficient members firing → the SCORE equals the two-module
    aggregate of {strongest member, the ELA control} exactly; the aggregate
    CONFIDENCE still counts every module (a capped score must not change the
    §9.2 low-confidence laundering push)."""
    cfg = load_weights()
    ela = _mod("jpeg.ela", 0.5, 0.5, method="Direct pixel edit + re-save")
    stacked = [
        _mod("jpeg.adq", 0.95, 0.2, method="Splicing"),
        _mod("jpeg.nadq", 0.90, 0.6, method="Splicing"),
        _mod("jpeg.bag", 0.85, 0.4, method="Splicing"),
        ela,
    ]
    no_dedup_cfg = cfg.model_copy(update={"correlated_family_dedup": False})
    score, confidence = soft_aggregate(stacked, cfg)
    # strongest by w*c*s: nadq (same method weight, highest c*s)
    expected_score, _ = soft_aggregate(
        [_mod("jpeg.nadq", 0.90, 0.6, method="Splicing"), ela], no_dedup_cfg)
    assert score == expected_score
    _, expected_confidence = soft_aggregate(stacked, no_dedup_cfg)
    assert confidence == expected_confidence
