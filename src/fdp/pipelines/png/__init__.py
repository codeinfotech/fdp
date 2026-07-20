"""
PNG Pipeline (§9.3) — deterministic CPU half + neural half via the §7 adapter.

CPU module: chunk_metadata (METADATA_FLAG). Neural modules (gpu queue):
PRNU/Noiseprint++, IML-ViT, ManTraNet, CFA/TruFor, DTD+TextSleuth. No DCT, no
ELA: JPEG-specific signals do not apply to lossless PNG and are never
instantiated here (§9.3).

Screenshot/synthetic-PNG guard: born-digital input has no sensor, so the
PRNU/CFA modules run with confidence ≈ 0 (N/A) instead of false-positing on
legitimate screenshots — see sensor_guard.py.

SDiFL also runs here for its diffusion-inpainting signal (§13: region
localization in the pipelines, fully-synthetic decision at synthesis). The
PNG frozen-method list has no MLLM AI-inpainting row, so the signal is
returned for synthesis rather than emitted as a ModuleResult; §10.5 still
forces human review when it crosses the trigger.
"""

from __future__ import annotations

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.common.neural import (
    errored_neural,
    infer_model,
    run_classical_with_guard,
)
from fdp.pipelines.png import (
    cfa_trufor,
    chunk_metadata,
    copy_move,
    doctamper_textsleuth,
    iml_vit,
    inpainting,
    jpeg_provenance,
    mantranet,
    noise_residual,
    prnu_noiseprint,
)
from fdp.pipelines.png.sensor_guard import NO_SENSOR_CONFIDENCE_SCALE, is_no_sensor_class
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import Evidence, ModuleResult


def _errored(module: str, method: str, tag: str,
             ctx: PipelineContext, exc: Exception) -> ModuleResult:
    # Invariant #7: catch, record, continue — never fail the job for one module.
    return ModuleResult(
        module=module,
        forgery_method=method,
        pipeline="png",
        page_index=ctx.page_index,
        sub_score=0.0,
        confidence=0.0,
        deterministic=True,
        error=f"{type(exc).__name__}: {exc}",
        evidence=Evidence(tag=tag),  # type: ignore[arg-type]
    )


def run_png_cpu(data: bytes, ctx: PipelineContext) -> list[ModuleResult]:
    results: list[ModuleResult] = []
    # Compression-context triage — "n/a" for lossless PNG (no quant history), but
    # set so the field is uniformly populated whenever an image pipeline ran.
    try:
        from fdp.pipelines.common.compression_context import build_compression_context
        ctx.compression_context = build_compression_context(data, "png")
    except Exception:
        pass
    try:
        results.append(run_classical_with_guard(
            "png.chunk_metadata", lambda: chunk_metadata.run(data, ctx)))
    except Exception as exc:
        results.append(_errored(
            "png.chunk_metadata", ForgeryMethod.PNG_CHUNK_TAMPERING,
            "METADATA_FLAG", ctx, exc,
        ))
    # ROADMAP B6: "JPEG-was-here" DCT-ghost provenance -- a residual 8x8
    # blocking-grid comb in an otherwise-lossless PNG is evidence the file
    # was once JPEG-compressed, which routes it past every JPEG-specific
    # detector entirely (triage routes by true format). Whole-document
    # signal, no localization, hence METADATA_FLAG not PIXEL_MASK.
    try:
        results.append(run_classical_with_guard(
            "png.jpeg_provenance", lambda: jpeg_provenance.run(data, ctx)))
    except Exception as exc:
        results.append(_errored(
            "png.jpeg_provenance", ForgeryMethod.RECOMPRESSION_LAUNDERING,
            "METADATA_FLAG", ctx, exc,
        ))
    # Classical pixel-domain detectors (deterministic, weight-free): real
    # splice/clone/erasure localization that runs in every backend, including
    # stub. No-sensor inputs (screenshots) downweight the noise-based methods to
    # ≈N/A via sensor_scale rather than false-positing (§9.3). Invariant #7 each.
    sensor_scale = NO_SENSOR_CONFIDENCE_SCALE if is_no_sensor_class(data) else 1.0
    for module, method, runner in [
        (noise_residual.MODULE, ForgeryMethod.SPLICING,
         lambda: noise_residual.run(data, ctx, sensor_scale)),
        (copy_move.MODULE, ForgeryMethod.COPY_MOVE,
         lambda: copy_move.run(data, ctx)),
        (inpainting.MODULE, ForgeryMethod.OBJECT_REMOVAL_BG_CLONING,
         lambda: inpainting.run(data, ctx)),
    ]:
        try:
            results.append(run_classical_with_guard(module, runner))
        except Exception as exc:
            results.append(_errored(module, method, "PIXEL_MASK", ctx, exc))

    # Recapture / moiré flag (records ctx.recapture_likelihood for the neural runner).
    try:
        from fdp.pipelines.common import recapture
        results.append(run_classical_with_guard(
            recapture.MODULE, lambda: recapture.run(data, ctx, "png")))
    except Exception as exc:
        results.append(_errored(
            "common.recapture", ForgeryMethod.PRINT_AND_RESCAN_LAUNDERING,
            "METADATA_FLAG", ctx, exc,
        ))
    return results


def run_png_neural(
    data: bytes, ctx: PipelineContext
) -> tuple[list[ModuleResult], float, float | None]:
    """Neural half of the PNG pipeline (gpu queue, §7 adapter).

    Returns (module results, raw SDiFL diffusion signal, SDiFL confidence) for
    synthesis. Invariant #7 throughout: a failed model becomes an errored
    ModuleResult.
    """
    results: list[ModuleResult] = []
    # §9.3 guard: no sensor → PRNU/CFA marked confidence≈0 (N/A), not skipped —
    # the N/A result is itself evidence that those signals were unavailable.
    sensor_scale = NO_SENSOR_CONFIDENCE_SCALE if is_no_sensor_class(data) else 1.0
    from fdp.pipelines.common import recapture
    r_scale = recapture.confidence_scale(data)

    for runner, module, method, tag in [
        (lambda: prnu_noiseprint.run(data, ctx, sensor_scale),
         prnu_noiseprint.MODULE, ForgeryMethod.SPLICING, "PIXEL_MASK"),
        (lambda: iml_vit.run(data, ctx),
         iml_vit.MODULE, ForgeryMethod.COPY_MOVE, "PIXEL_MASK"),
        (lambda: mantranet.run(data, ctx),
         mantranet.MODULE, ForgeryMethod.OBJECT_REMOVAL_BG_CLONING, "PIXEL_MASK"),
        (lambda: cfa_trufor.run(data, ctx, sensor_scale),
         cfa_trufor.MODULE, ForgeryMethod.CFA_BAYER_DISRUPTION, "PIXEL_MASK"),
        (lambda: doctamper_textsleuth.run(data, ctx),
         doctamper_textsleuth.MODULE, ForgeryMethod.TAMPERED_TEXT_PNG, "MASK_RATIONALE"),
    ]:
        try:
            r = runner()
            if r_scale < 1.0:
                r = r.model_copy(update={"confidence": round(r.confidence * r_scale, 4)})
            results.append(r)
        except Exception as exc:
            results.append(errored_neural(module, method, tag, "png", ctx, exc))

    # SDiFL is signal-only here (§13): no ModuleResult, just the score for synthesis.
    # 0.0 on failure (we tried, no diffusion signal); None when SDiFL is
    # UNAVAILABLE on this backend (e.g. mps — does not fit 16 GB), so synthesis
    # knows the diffusion detector never ran and must not read its absence as clean.
    aigc_signal: float | None = 0.0
    aigc_confidence: float | None = 0.0
    try:
        out = infer_model("SDiFL", data, ctx, "png")
        aigc_signal = None if out.unavailable else out.sub_score
        aigc_confidence = None if out.unavailable else out.confidence
    except Exception:
        pass
    return results, aigc_signal, aigc_confidence
