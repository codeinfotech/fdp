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

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.common.neural import errored_neural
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
from fdp.schemas.methods import ForgeryMethod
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
    try:
        results.append(ela.run(data, ctx))
    except Exception as exc:
        results.append(_errored(
            "jpeg.ela", ForgeryMethod.DIRECT_PIXEL_EDIT_RESAVE, "PIXEL_MASK", ctx, exc,
        ))
    try:
        results.append(exif_metadata.run(data, ctx))
    except Exception as exc:
        results.append(_errored(
            "jpeg.exif_metadata", ForgeryMethod.EXIF_METADATA_FORGERY,
            "METADATA_FLAG", ctx, exc,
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
            results.append(runner())
        except Exception as exc:
            results.append(_errored(module, method, "PIXEL_MASK", ctx, exc))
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


def run_jpeg_neural(data: bytes, ctx: PipelineContext) -> tuple[list[ModuleResult], float]:
    """Neural half of the JPEG pipeline (gpu queue, §7 adapter).

    Returns (module results, raw SDiFL diffusion signal for the synthesis-time
    fully-synthetic decision). mllm_rationale.run() never raises — SDiFL and
    ForgerySleuth failures are isolated there (see mllm_rationale.py).
    Invariant #7 throughout: a failed model becomes an errored ModuleResult.
    """
    results: list[ModuleResult] = []
    dct_scale = _laundering_confidence_scale(data)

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
            results.append(runner())
        except Exception as exc:
            results.append(errored_neural(module, method, "PIXEL_MASK", "jpeg", ctx, exc))

    mllm_result, aigc_signal = mllm_rationale.run(data, ctx)
    results.append(mllm_result)
    return results, aigc_signal
