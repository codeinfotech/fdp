"""
JPEG Pipeline (§9.2) — deterministic CPU half + neural half via the §7 adapter.

CPU modules: ELA (PIXEL_MASK) and the EXIF cross-check (METADATA_FLAG).
Neural modules (gpu queue): CAT-Net, DocTamper/DTD, ManTraNet,
TruFor/Noiseprint++, and the MLLM rationale layer (+SDiFL signal).

Invariant #2: every module here receives the ORIGINAL JPEG bytes. ELA's
internal re-save is a throwaway differencing copy (see ela.py docstring);
nothing re-encoded ever replaces the original buffer.

Recompression reality (§9.2): the estimated save quality downweights the
confidence of the detectors that read the double-JPEG signal (CAT-Net, DTD —
ELA self-downweights internally); TruFor/Noiseprint++ keeps full confidence,
which is exactly the "lean on Noiseprint++ when laundered" behavior fusion needs.
"""

from __future__ import annotations

import io

from PIL import Image

from fdp.pipelines.common import recapture
from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.common.neural import errored_neural, run_classical_with_guard
from fdp.pipelines.jpeg import (
    adq,
    bag,
    catnet,
    doctamper,
    ela,
    exif_metadata,
    jpeg_ghost,
    mantranet,
    mllm_rationale,
    nadq,
    trufor,
)
from fdp.schemas.methods import FLAG_NONSTANDARD_QTABLE, ForgeryMethod
from fdp.schemas.results import Evidence, ModuleResult


def _errored(module: str, forgery_method: str, tag: str,
             ctx: PipelineContext, exc: Exception) -> ModuleResult:
    # Invariant #7: catch, record, continue — never fail the job for one module.
    return ModuleResult(
        module=module,
        forgery_method=forgery_method,
        pipeline="jpeg",
        page_index=ctx.page_index,
        sub_score=0.0,
        confidence=0.0,
        deterministic=True,
        error=f"{type(exc).__name__}: {exc}",
        evidence=Evidence(tag=tag),  # type: ignore[arg-type]
    )


def run_jpeg_cpu(data: bytes, ctx: PipelineContext) -> list[ModuleResult]:
    results: list[ModuleResult] = []

    # Compression-context triage (Bhavya Layer 1) — built once, attached to ctx so
    # every detector calibrates against this image's real compression history.
    try:
        from fdp.pipelines.common.compression_context import build_compression_context
        cc = build_compression_context(data, "jpeg")
        ctx.compression_context = cc
    except Exception:
        cc = None

    try:
        results.append(run_classical_with_guard("jpeg.ela", lambda: ela.run(data, ctx)))
    except Exception as exc:
        results.append(_errored(
            "jpeg.ela", ForgeryMethod.DIRECT_PIXEL_EDIT_RESAVE, "PIXEL_MASK", ctx, exc,
        ))
    try:
        results.append(run_classical_with_guard(
            "jpeg.exif_metadata", lambda: exif_metadata.run(data, ctx)))
    except Exception as exc:
        results.append(_errored(
            "jpeg.exif_metadata", ForgeryMethod.EXIF_METADATA_FORGERY,
            "METADATA_FLAG", ctx, exc,
        ))

    # Provenance flag: a non-standard (editor-class) quantization table on a doc
    # that should be a camera/scanner capture — a cheap, high-precision signal.
    if cc is not None and cc.editor_table:
        results.append(ModuleResult(
            module="jpeg.qtable_provenance",
            forgery_method=FLAG_NONSTANDARD_QTABLE,
            pipeline="jpeg",
            page_index=ctx.page_index,
            sub_score=0.45,
            confidence=0.7,
            deterministic=True,
            evidence=Evidence(tag="METADATA_FLAG", metadata_flag={
                "field": "quantization_table", "claimed": "scan/photo capture",
                "observed": cc.source_note, "coherent": False,
                "nearest_quality": cc.estimated_quality,
            }),
        ))

    # Classical coefficient-/pixel-domain detectors (deterministic, weight-free):
    # real splice/double-JPEG localization that runs in every backend, including
    # stub. Each is isolated per invariant #7 — one failing never sinks the job.
    for module, method, runner in [
        (adq.MODULE, ForgeryMethod.SPLICING, lambda: adq.run(data, ctx)),
        (nadq.MODULE, ForgeryMethod.SPLICING, lambda: nadq.run(data, ctx)),
        (jpeg_ghost.MODULE, ForgeryMethod.DIRECT_PIXEL_EDIT_RESAVE,
         lambda: jpeg_ghost.run(data, ctx)),
        (bag.MODULE, ForgeryMethod.SPLICING, lambda: bag.run(data, ctx)),
    ]:
        try:
            r = run_classical_with_guard(module, runner)
            # Compression-context gating: under benign whole-image double
            # compression a global comb/ghost is EXPECTED, so raise the bar for the
            # recompression-sensitive detectors (only localized inconsistency, which
            # coherence already isolates, should survive). Lower their confidence.
            if (cc is not None and cc.benign_double_compression
                    and module in (jpeg_ghost.MODULE, bag.MODULE)):
                r = r.model_copy(update={"confidence": round(r.confidence * 0.7, 4)})
            results.append(r)
        except Exception as exc:
            results.append(_errored(module, method, "PIXEL_MASK", ctx, exc))

    # Recapture / moiré flag (also records ctx.recapture_likelihood for the neural
    # runner to downweight pixel/coefficient confidence).
    try:
        results.append(run_classical_with_guard(
            recapture.MODULE, lambda: recapture.run(data, ctx, "jpeg")))
    except Exception as exc:
        results.append(_errored(
            recapture.MODULE, ForgeryMethod.PRINT_AND_RESCAN_LAUNDERING,
            "METADATA_FLAG", ctx, exc,
        ))
    return results


def _laundering_confidence_scale(data: bytes) -> float:
    """§9.2(b): downweight DCT-history detectors when recompression is likely."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            quality = ela.estimate_jpeg_quality(img)
    except Exception:
        return 1.0
    if quality is None:
        return 1.0
    if quality >= 90:
        return 1.0
    if quality >= 75:
        return 0.7
    return 0.4  # laundered territory — fusion will lean on Noiseprint++


def run_jpeg_neural(
    data: bytes, ctx: PipelineContext
) -> tuple[list[ModuleResult], float, float | None]:
    """Neural half of the JPEG pipeline (gpu queue, §7 adapter).

    Returns (module results, raw SDiFL diffusion signal, SDiFL confidence) for
    the synthesis-time fully-synthetic / forced-review decisions.
    mllm_rationale.run() never raises — SDiFL and ForgerySleuth failures are
    isolated there (see mllm_rationale.py).
    Invariant #7 throughout: a failed model becomes an errored ModuleResult.
    """
    results: list[ModuleResult] = []
    dct_scale = _laundering_confidence_scale(data)
    # Recapture launders the artifacts every pixel/coefficient model reads, so
    # downweight their confidence when a screen recapture is likely (cheap FFT,
    # recomputed here because cpu/neural may run on separate ctx instances).
    r_scale = recapture.confidence_scale(data)

    for runner, module, method in [
        (lambda: catnet.run(data, ctx, dct_scale),
         catnet.MODULE, ForgeryMethod.DIRECT_PIXEL_EDIT_RESAVE),
        (lambda: doctamper.run(data, ctx, dct_scale),
         doctamper.MODULE, ForgeryMethod.TAMPERED_TEXT_JPEG),
        (lambda: mantranet.run(data, ctx), mantranet.MODULE, ForgeryMethod.COPY_MOVE),
        (lambda: trufor.run(data, ctx),
         trufor.MODULE, ForgeryMethod.RECOMPRESSION_LAUNDERING),
    ]:
        try:
            r = runner()
            if r_scale < 1.0:
                r = r.model_copy(update={"confidence": round(r.confidence * r_scale, 4)})
            results.append(r)
        except Exception as exc:
            results.append(errored_neural(module, method, "PIXEL_MASK", "jpeg", ctx, exc))

    mllm_result, aigc_signal, aigc_confidence = mllm_rationale.run(data, ctx)
    results.append(mllm_result)
    return results, aigc_signal, aigc_confidence
