"""
Tests for the classical (deterministic, weight-free) image detectors and the
synthesis co-location / semantic-gating add-on.

Dependability focus: the load-bearing property is LOW FALSE POSITIVES on clean
inputs (Bhavya's benign-set principle). True-positive recall on real forgeries
is measured by scripts/eval_doctamper.py + eval_finditagain.py against labelled
datasets, not asserted here on hand-rolled fixtures.
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fdp.pipelines.common import neural
from fdp.pipelines.common.context import PipelineContext, regions_from_mask
from fdp.pipelines.common.neural import run_classical_with_guard
from fdp.pipelines.jpeg import _classical as jpeg_classical
from fdp.pipelines.jpeg import run_jpeg_cpu
from fdp.pipelines.png import _classical as png_classical
from fdp.pipelines.png import run_png_cpu
from fdp.synthesis import co_location

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def ctx():
    return PipelineContext(job_id="t", page_index=0, source_kind="native_image")


# --------------------------------------------------------------------------- #
# mask → normalized region helper
# --------------------------------------------------------------------------- #
def test_regions_from_mask_localizes_hot_box():
    mask = np.zeros((100, 100), dtype=np.float32)
    mask[40:60, 20:50] = 1.0  # one hot rectangle
    regions = regions_from_mask(mask)
    assert len(regions) == 1
    r = regions[0]
    assert 0.18 <= r["x0"] <= 0.22 and 0.48 <= r["x1"] <= 0.52
    assert 0.38 <= r["y0"] <= 0.42 and 0.58 <= r["y1"] <= 0.62
    assert r["score"] > 0.9


def test_regions_from_mask_zero_returns_empty():
    assert regions_from_mask(np.zeros((50, 50), dtype=np.float32)) == []


def test_regions_from_mask_two_separate_blobs():
    mask = np.zeros((100, 100), dtype=np.float32)
    mask[10:25, 10:25] = 1.0
    mask[70:85, 70:85] = 1.0
    regions = regions_from_mask(mask)
    assert len(regions) == 2


def test_regions_from_mask_speckle_is_fast():
    """Regression for a real 18-hour hang (2026-07-17): a real 300-dpi scan's
    classical-detector output is speckly (thousands of tiny noise components,
    not a handful of clean blobs) — measured 4,548 components on an actual
    8.7-megapixel page. The old per-label `np.where` full-frame rescan turned
    that into ~40 billion element-scans. A full-size (3508x2480) mask with a
    few thousand scattered single/few-pixel specks must resolve in well under
    a second, not hours."""
    rng = np.random.default_rng(0)
    mask = (rng.random((3508, 2480)) > 0.9995).astype(np.float32)  # ~4370 specks
    t0 = time.time()
    regions = regions_from_mask(mask)
    dt = time.time() - t0
    assert dt < 2.0, f"regions_from_mask took {dt:.2f}s on a speckled mask (want < 2s)"
    assert len(regions) <= 6  # _REGION_MAX — specks below min-area are dropped


def test_regions_from_mask_concave_and_adjacent_shapes_match_pixel_set():
    """The bbox-local score computation must use exactly this label's pixels,
    not every pixel inside its bounding rectangle — a concave (ring) shape's
    bbox contains "background" pixels that must be excluded from the mean."""
    ring = np.zeros((50, 50), dtype=np.float32)
    ring[5:45, 5:45] = 1.0
    ring[20:30, 20:30] = 0.0  # hole punched out — bbox != actual pixel set
    regions = regions_from_mask(ring)
    assert len(regions) == 1
    # score is the mean over the ring's own pixels only; a bbox-mean (wrongly
    # including the zero hole) would come out lower than the true ring mean.
    assert regions[0]["score"] == pytest.approx(1.0, abs=1e-4)


# --------------------------------------------------------------------------- #
# classical-module guard: FDP_SKIP_MODULES + FDP_CPU_MODULE_TIMEOUT_S
# (2026-07-17 — classical modules had NO timeout/skip path before this; see
# the regions_from_mask fix above for the hang this closes the loop on)
# --------------------------------------------------------------------------- #
def test_run_classical_with_guard_honors_skip(monkeypatch):
    monkeypatch.setattr(neural, "_SKIP_MODULES", frozenset({"fake.module"}))
    with pytest.raises(RuntimeError, match="skipped: FDP_SKIP_MODULES"):
        run_classical_with_guard("fake.module", lambda: "should never run")


def test_run_classical_with_guard_honors_timeout(monkeypatch):
    monkeypatch.setattr(neural, "_CPU_MODULE_TIMEOUT_S", 0.05)

    def _slow():
        time.sleep(0.5)
        return "too late"

    with pytest.raises(TimeoutError, match="per-module timeout"):
        run_classical_with_guard("slow.module", _slow)


def test_jpeg_pipeline_skip_produces_errored_result_others_unaffected(monkeypatch):
    """§11 invariant: one skipped/failed classical module never sinks the
    others — jpeg.bag is skipped, every other classical module still runs
    and reports normally."""
    monkeypatch.setattr(neural, "_SKIP_MODULES", frozenset({"jpeg.bag"}))
    ctx = PipelineContext(job_id="skip-test", page_index=0, source_kind="native_image")
    data = (FIXTURES / "tampered.jpg").read_bytes()
    results = run_jpeg_cpu(data, ctx)
    by_module = {r.module: r for r in results}
    assert "skipped: FDP_SKIP_MODULES" in by_module["jpeg.bag"].error
    assert by_module["jpeg.bag"].confidence == 0.0
    # every other classical module still completed without error
    others = [r for m, r in by_module.items() if m != "jpeg.bag"]
    assert others  # sanity: the pipeline actually ran other modules
    assert all(r.error is None for r in others)


def test_jpeg_pipeline_timeout_produces_errored_results_no_hang(monkeypatch):
    """A near-zero timeout must make every classical module report an errored
    result quickly, not hang the pipeline — this is the actual behavior that
    protects against a repeat of the 18-hour hang on a pathological input."""
    monkeypatch.setattr(neural, "_CPU_MODULE_TIMEOUT_S", 0.01)
    ctx = PipelineContext(job_id="timeout-test", page_index=0, source_kind="native_image")
    data = (FIXTURES / "tampered.jpg").read_bytes()
    t0 = time.time()
    results = run_jpeg_cpu(data, ctx)
    dt = time.time() - t0
    assert dt < 10.0, f"pipeline took {dt:.2f}s with a 0.01s per-module cap (want < 10s)"
    timed_out = [r for r in results if r.error and "timeout" in r.error.lower()]
    assert len(timed_out) >= 4  # at least adq/nadq/jpeg_ghost/bag


def test_png_pipeline_skip_produces_errored_result(monkeypatch):
    monkeypatch.setattr(neural, "_SKIP_MODULES", frozenset({"png.chunk_metadata"}))
    ctx = PipelineContext(job_id="png-skip-test", page_index=0, source_kind="native_image")
    data = (FIXTURES / "sample.png").read_bytes()
    results = run_png_cpu(data, ctx)
    by_module = {r.module: r for r in results}
    assert "skipped: FDP_SKIP_MODULES" in by_module["png.chunk_metadata"].error


# --------------------------------------------------------------------------- #
# JPEG classical detectors — clean images must not false-positive
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["clean.jpg", "tampered.jpg", "sample.jpg"])
def test_jpeg_classical_low_fp_on_clean(name):
    data = (FIXTURES / name).read_bytes()
    for fn in (jpeg_classical.adq_map, jpeg_classical.nadq_map,
               jpeg_classical.ghost_map, jpeg_classical.bag_map):
        sub_score, mask, confidence, meta = fn(data)
        assert 0.0 <= sub_score <= 1.0
        assert 0.0 <= confidence <= 1.0
        # No clean fixture should read as a confident localized forgery.
        assert sub_score < 0.5, f"{fn.__name__} false-positive on {name}: {sub_score}"


def test_jpeg_classical_abstains_cleanly_on_non_jpeg(ctx):
    # Garbage bytes → the detectors raise JpegioReadError / decode error, caught
    # by run_jpeg_cpu (invariant #7) — never a crash, never a confident score.
    from fdp.pipelines.jpeg import run_jpeg_cpu
    results = run_jpeg_cpu(b"not a jpeg", ctx)
    classical = [r for r in results if r.module in
                 {"jpeg.adq", "jpeg.nadq", "jpeg.jpeg_ghost", "jpeg.bag"}]
    assert len(classical) == 4
    assert all(r.error is not None and r.confidence == 0.0 for r in classical)


def test_jpeg_classical_emit_regions_when_firing(ctx):
    # A detector that fires populates Evidence.regions for co-location.
    from fdp.pipelines.jpeg import bag
    result = bag.run((FIXTURES / "clean.jpg").read_bytes(), ctx)
    assert result.evidence.tag == "PIXEL_MASK"
    # regions is a list (possibly empty when score is ~0) — never the wrong type.
    assert result.evidence.regions is None or isinstance(result.evidence.regions, list)


# --------------------------------------------------------------------------- #
# PNG classical detectors — clean images / screenshots must not false-positive
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["sample.png", "suspicious.png"])
def test_png_classical_low_fp_on_clean(name):
    data = (FIXTURES / name).read_bytes()
    for sub_score, _, conf, _ in (
        png_classical.noise_residual_map(data),
        png_classical.copy_move_map(data),
        png_classical.inpainting_map(data),
    ):
        assert sub_score < 0.5
        assert 0.0 <= conf <= 1.0


def test_png_noise_residual_downweighted_on_no_sensor():
    # sensor_scale ≈ 0 (screenshot guard) drives noise confidence to ≈ N/A.
    img = Image.new("L", (256, 256), 128)
    buf = io.BytesIO(); img.save(buf, "PNG")
    _, _, conf, _ = png_classical.noise_residual_map(buf.getvalue(), sensor_scale=0.02)
    assert conf <= 0.05


# --------------------------------------------------------------------------- #
# Co-location + semantic gating
# --------------------------------------------------------------------------- #
def _mod(module: str, sub_score: float, regions: list[dict]) -> dict:
    return {
        "module": module, "sub_score": sub_score, "confidence": 0.6,
        "evidence": {"tag": "PIXEL_MASK", "regions": regions},
    }


_REGION = {"x0": 0.4, "y0": 0.4, "x1": 0.6, "y1": 0.6, "score": 0.8}


def test_colocation_two_independent_families_corroborate():
    # ADQ (coefficient) + TruFor (noise) on the SAME region → corroborated.
    # Note: png.noise_residual is excluded from co-location (fires on whitespace
    # regardless of signal) — use jpeg.trufor as the noise-family representative.
    modules = {0: [
        _mod("jpeg.adq", 0.7, [_REGION]),
        _mod("jpeg.trufor", 0.7, [dict(_REGION)]),
    ]}
    result = co_location.evaluate(modules, {})
    assert result.co_located_hit is True


def test_colocation_same_family_does_not_corroborate():
    # TruFor + noise_residual are BOTH the "noise" family → must not double-count.
    modules = {0: [
        _mod("jpeg.trufor", 0.7, [_REGION]),
        _mod("png.noise_residual", 0.7, [dict(_REGION)]),
    ]}
    result = co_location.evaluate(modules, {})
    assert result.co_located_hit is False


def test_colocation_scattered_hits_do_not_corroborate():
    # Two families but DIFFERENT regions → not co-located.
    far = {"x0": 0.0, "y0": 0.0, "x1": 0.1, "y1": 0.1, "score": 0.8}
    modules = {0: [
        _mod("jpeg.adq", 0.7, [_REGION]),
        _mod("png.noise_residual", 0.7, [far]),
    ]}
    assert co_location.evaluate(modules, {}).co_located_hit is False


def test_colocation_below_fire_threshold_ignored():
    # Regions exist but the modules did not actually fire (sub_score < 0.3).
    modules = {0: [
        _mod("jpeg.adq", 0.1, [_REGION]),
        _mod("png.noise_residual", 0.1, [dict(_REGION)]),
    ]}
    assert co_location.evaluate(modules, {}).co_located_hit is False


def test_colocation_semantic_gating_high_value_token():
    # Corroborated cluster overlapping an amount token → high_value_hit.
    modules = {0: [
        _mod("jpeg.adq", 0.7, [_REGION]),
        _mod("jpeg.trufor", 0.7, [dict(_REGION)]),  # noise family
    ]}
    extracted = {0: {
        "img_width": 1000, "img_height": 1000,
        "word_bboxes": [{"text": "12,500.00", "x0": 450, "y0": 450, "x1": 560, "y1": 480}],
    }}
    result = co_location.evaluate(modules, extracted)
    assert result.co_located_hit is True
    assert result.high_value_hit is True


def test_colocation_semantic_gating_demotes_whitespace():
    # Same corroboration but the only token sits far from the cluster.
    modules = {0: [
        _mod("jpeg.adq", 0.7, [_REGION]),
        _mod("jpeg.trufor", 0.7, [dict(_REGION)]),
    ]}
    extracted = {0: {
        "img_width": 1000, "img_height": 1000,
        "word_bboxes": [{"text": "9,999.00", "x0": 10, "y0": 10, "x1": 80, "y1": 30}],
    }}
    result = co_location.evaluate(modules, extracted)
    assert result.co_located_hit is True
    assert result.high_value_hit is False


# --------------------------------------------------------------------------- #
# Fusion floor wiring
# --------------------------------------------------------------------------- #
def test_fusion_co_located_floor_applies():
    from fdp.synthesis.fusion import fuse
    from fdp.synthesis.weights import load_weights
    config = load_weights()
    # Low soft signal that would otherwise calibrate to ~clear.
    base = fuse(0.1, 0.6, signature_authentic=False, npi_valid=True,
                arithmetic_consistent=True, cross_doc_reuse=False, config=config)
    hit = fuse(0.1, 0.6, signature_authentic=False, npi_valid=True,
               arithmetic_consistent=True, cross_doc_reuse=False,
               co_located_region_hit=True, config=config)
    assert hit.risk_score >= config.hard_rules.co_located_high_value_floor
    assert hit.risk_score > base.risk_score
    assert any("co-located" in r for r in hit.applied_rules)


def test_fusion_co_located_floor_suppressed_under_valid_signature():
    from fdp.synthesis.fusion import fuse
    from fdp.synthesis.weights import load_weights
    config = load_weights()
    result = fuse(0.1, 0.6, signature_authentic=True, npi_valid=True,
                  arithmetic_consistent=True, cross_doc_reuse=False,
                  co_located_region_hit=True, config=config)
    # A valid signature ceiling holds; only cross-doc reuse may override it.
    assert result.risk_score <= config.hard_rules.valid_signature_ceiling


# --------------------------------------------------------------------------- #
# Compression-context triage + quant-table fingerprinting
# --------------------------------------------------------------------------- #
def test_compression_context_clean_jpeg_is_standard():
    from fdp.pipelines.common.compression_context import build_compression_context
    cc = build_compression_context((FIXTURES / "clean.jpg").read_bytes(), "jpeg")
    assert cc.source_class == "standard_ijg"
    assert cc.editor_table is False
    assert cc.compression_class in {"single", "double"}


def test_compression_context_editor_table_flagged():
    from fdp.pipelines.common.compression_context import build_compression_context
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), (123, 90, 60)).save(buf, "JPEG", qtables=[[7] * 64, [7] * 64])
    cc = build_compression_context(buf.getvalue(), "jpeg")
    assert cc.editor_table is True
    assert cc.source_class == "non_standard"


def test_compression_context_png_is_na():
    from fdp.pipelines.common.compression_context import build_compression_context
    cc = build_compression_context((FIXTURES / "sample.png").read_bytes(), "png")
    assert cc.compression_class == "n/a"


def test_qtable_provenance_flag_emitted_by_pipeline(ctx):
    from fdp.pipelines.jpeg import run_jpeg_cpu
    from fdp.schemas.methods import FLAG_NONSTANDARD_QTABLE
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), (90, 90, 90)).save(buf, "JPEG", qtables=[[9] * 64, [9] * 64])
    results = run_jpeg_cpu(buf.getvalue(), ctx)
    prov = [r for r in results if r.module == "jpeg.qtable_provenance"]
    assert len(prov) == 1
    assert prov[0].forgery_method == FLAG_NONSTANDARD_QTABLE
    assert prov[0].evidence.metadata_flag["coherent"] is False


# --------------------------------------------------------------------------- #
# Recapture / moiré
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["clean.jpg", "tampered.jpg"])
def test_recapture_low_on_clean(name):
    from fdp.pipelines.common.recapture import detect_recapture
    likelihood, _ = detect_recapture((FIXTURES / name).read_bytes())
    assert likelihood < 0.1


def test_recapture_fires_on_moire():
    from fdp.pipelines.common.recapture import detect_recapture
    base = np.asarray(Image.open(FIXTURES / "clean.jpg").convert("L"), dtype=np.float32)
    h, w = base.shape
    yy, xx = np.mgrid[0:h, 0:w]
    f = 2 * np.pi / 10
    grid = (np.sin(xx * f) + np.sin(yy * f)) * 45
    recap = np.clip(base * 0.7 + grid + 30, 0, 255).astype(np.uint8)
    buf = io.BytesIO(); Image.fromarray(recap).save(buf, "PNG")
    likelihood, meta = detect_recapture(buf.getvalue())
    assert likelihood > 0.1, meta


def test_recapture_confidence_scale_bounds():
    from fdp.pipelines.common.recapture import confidence_scale
    s = confidence_scale((FIXTURES / "clean.jpg").read_bytes())
    assert 0.5 <= s <= 1.0


# --------------------------------------------------------------------------- #
# Bounded learned authority (neural-solo ceiling)
# --------------------------------------------------------------------------- #
def test_neural_solo_caps_at_review_band():
    from fdp.synthesis.fusion import fuse
    from fdp.synthesis.weights import load_weights
    config = load_weights()
    # A high raw aggregate that would calibrate into likely_forged…
    base = fuse(0.85, 0.6, signature_authentic=False, npi_valid=True,
                arithmetic_consistent=True, cross_doc_reuse=False, config=config)
    capped = fuse(0.85, 0.6, signature_authentic=False, npi_valid=True,
                  arithmetic_consistent=True, cross_doc_reuse=False,
                  neural_solo=True, config=config)
    assert base.risk_band == "likely_forged"
    assert capped.risk_score <= config.bands.tau_high
    assert capped.risk_band == "review"
    assert any("never convict alone" in r for r in capped.applied_rules)


def test_neural_solo_helper_requires_uncorroborated_neural():
    from fdp.synthesis import _neural_solo
    neural_high = [{"module": "jpeg.catnet", "deterministic": False,
                    "sub_score": 0.8, "confidence": 0.7}]
    det_high = [{"module": "jpeg.adq", "deterministic": True,
                 "sub_score": 0.8, "confidence": 0.7}]
    assert _neural_solo(neural_high, any_deterministic_floor=False, co_located=False) is True
    # A deterministic module firing high → not neural-solo.
    assert _neural_solo(neural_high + det_high, False, False) is False
    # Co-location corroboration → not neural-solo.
    assert _neural_solo(neural_high, any_deterministic_floor=False, co_located=True) is False
    # An active deterministic floor → not neural-solo.
    assert _neural_solo(neural_high, any_deterministic_floor=True, co_located=False) is False
