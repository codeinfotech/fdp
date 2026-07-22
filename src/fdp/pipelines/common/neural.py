"""
Shared neural-module runner — §7 adapter call → ModuleResult.

Every neural pipeline module (jpeg/catnet.py, png/iml_vit.py, ...) is a thin
wrapper over this: resolve the logical model through the registry (backend is
config-driven — stub vs forensichub changes nothing here), run inference, save
the mask as evidence, emit a ModuleResult.

INVARIANT #2 enforced here: models that read compression history (CAT-Net,
DocTamper on JPEG) receive the ORIGINAL bytes with NO normalization step at
all. Everything else gets a separately normalized tensor attached — the
original buffer is preserved untouched in both paths (image_normalize never
re-encodes).
"""

from __future__ import annotations

import concurrent.futures
import io
import os

from PIL import Image

from fdp.models.base import ImageInput, InferContext, NeuralOutput
from fdp.models.registry import get_model
from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.common.image_normalize import normalize
from fdp.schemas.results import Evidence, ModuleResult

# §11 guards, applied at this choke point so every neural module gets them.
# Module-level (not config.py) to keep Phase 5 additive; env-overridable.
_MIN_MODEL_DIM = int(os.environ.get("FDP_MIN_MODEL_DIM", "32"))
_MAX_ASPECT_RATIO = float(os.environ.get("FDP_MAX_ASPECT_RATIO", "25"))
_MODEL_TIMEOUT_S = float(os.environ.get("FDP_MODEL_TIMEOUT_S", "30"))

# Classical (deterministic) module wall-clock ceiling (2026-07-17). Unlike
# neural inference, classical modules (ADQ/NADQ/ghost/BAG, recapture, chunk
# metadata, ...) previously had NO timeout at all — one real 300-dpi scan
# hung the whole eager-mode server for 18 hours with nothing to interrupt it.
_CPU_MODULE_TIMEOUT_S = float(os.environ.get("FDP_CPU_MODULE_TIMEOUT_S", "120"))

# Comma-separated module names to skip entirely (e.g. "jpeg.mantranet,png.mantranet").
# Skipped modules return confidence=0 without running inference — zero compute cost.
# Honored by both neural modules (run_neural_module, below) and classical ones
# (run_classical_with_guard) — the same env var covers both classes of module.
_SKIP_MODULES: frozenset[str] = frozenset(
    m.strip() for m in os.environ.get("FDP_SKIP_MODULES", "").split(",") if m.strip()
)

# §11 multilingual row: only the text-tamper detectors are downweighted —
# pixel/noise detectors are script-agnostic.
_TEXT_TAMPER_MODULES = {"jpeg.doctamper", "png.doctamper_textsleuth"}


def size_guard_reason(data: bytes) -> str | None:
    """§11 tiny/extreme-aspect row: reason string when the image is below the
    model minimum or beyond the aspect cap, else None. Header-only read — the
    pixels are never decoded here."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
    except Exception:
        return None  # undecodable — the model call will fail and be recorded
    if min(width, height) < _MIN_MODEL_DIM:
        return f"image {width}x{height} below model minimum {_MIN_MODEL_DIM}px"
    if max(width, height) / max(1, min(width, height)) > _MAX_ASPECT_RATIO:
        return f"aspect ratio {width}x{height} exceeds cap {_MAX_ASPECT_RATIO}"
    return None


def _infer_with_timeout(model, image: ImageInput, infer_ctx: InferContext) -> NeuralOutput:
    """§11 adversarial-hang row: per-module inference timeout. On expiry the
    worker thread is abandoned (Python can't kill it) but the pipeline task
    marks the module errored and continues — never the whole job."""
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = pool.submit(model.infer, image, infer_ctx)
    try:
        return future.result(timeout=_MODEL_TIMEOUT_S)
    except concurrent.futures.TimeoutError:
        raise TimeoutError(
            f"model inference exceeded per-module timeout {_MODEL_TIMEOUT_S}s"
        ) from None
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def run_classical_with_guard(module: str, fn):
    """Wrap a classical (deterministic) module's `run()` call the same way
    neural inference is guarded below: honors `FDP_SKIP_MODULES` and a hard
    wall-clock ceiling (`FDP_CPU_MODULE_TIMEOUT_S`, default 120s).

    Raises on skip or timeout — the caller's existing per-module try/except
    (`jpeg/__init__.py`'s `_errored`, `png/__init__.py`'s `_errored`) turns
    that into a correctly-tagged errored `ModuleResult`, exactly like any
    other module failure (invariant #7: one module's failure never fails the
    job). On timeout the worker thread is abandoned, same caveat as
    `_infer_with_timeout` below — Python can't force-kill a thread, but the
    pipeline task itself is unblocked and moves on.
    """
    if module in _SKIP_MODULES:
        raise RuntimeError("skipped: FDP_SKIP_MODULES")
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fn)
    try:
        return future.result(timeout=_CPU_MODULE_TIMEOUT_S)
    except concurrent.futures.TimeoutError:
        raise TimeoutError(
            f"classical module exceeded per-module timeout {_CPU_MODULE_TIMEOUT_S}s"
        ) from None
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def infer_model(model_name: str, data: bytes, ctx: PipelineContext,
                pipeline: str) -> NeuralOutput:
    """Run one logical model on the page's ORIGINAL bytes."""
    model = get_model(model_name)
    image = ImageInput(original_bytes=data, true_format=pipeline)
    # reads_compression_history is a per-model property, but compression
    # history only EXISTS when the input actually is a JPEG. DocTamper has
    # the property set and also runs on PNG: flagging its PNG calls as
    # compression-history sent raw PNG bytes down the adapter's
    # read-DCT-from-JPEG-bitstream path (jpegio parse failure → zero DCT map)
    # and, because normalize() was skipped, left image.normalized unset for
    # the adapter's PNG synthetic-re-encode branch — which therefore never ran
    # in production, only under the diagnostic script's hand-built
    # InferContext (see ROADMAP 2026-07-16 "adjacent finding").
    compression_history_input = model.reads_compression_history and pipeline == "jpeg"
    if not compression_history_input:
        # Separate normalized tensor for RGB/size needs; original_bytes is the
        # same object before and after (identity — see image_normalize.py).
        image = normalize(image)
    infer_ctx = InferContext(
        job_id=ctx.job_id,
        model_name=model_name,
        page_index=ctx.page_index,
        pipeline=pipeline,
        is_compression_history_model=compression_history_input,
    )
    return _infer_with_timeout(model, image, infer_ctx)


def run_neural_module(
    *,
    module: str,
    model_name: str,
    forgery_method: str,
    tag: str,
    pipeline: str,
    data: bytes,
    ctx: PipelineContext,
    confidence_scale: float = 1.0,
    rationale: str | None = None,
) -> ModuleResult:
    """One model → one ModuleResult with its mask persisted as evidence.

    confidence_scale < 1 implements quality-aware downweighting (e.g. the
    §9.3 no-sensor guard sets PRNU/CFA confidence ≈ 0 instead of letting them
    false-positive on screenshots).
    """
    # FDP_SKIP_MODULES: zero-weight or broken modules declared not-to-run.
    if module in _SKIP_MODULES:
        return errored_neural(module, forgery_method, tag, pipeline, ctx,
                              RuntimeError("skipped: FDP_SKIP_MODULES"))

    # §11 tiny/extreme-aspect: below the model minimum, the module reports
    # confidence=0 (N/A) without running inference — never a spurious score.
    guard = size_guard_reason(data)
    if guard is not None:
        return ModuleResult(
            module=module,
            forgery_method=forgery_method,
            pipeline=pipeline,  # type: ignore[arg-type]
            page_index=ctx.page_index,
            sub_score=0.0,
            confidence=0.0,
            deterministic=False,
            error=f"size_guard: {guard}",
            evidence=Evidence(tag=tag),  # type: ignore[arg-type]
        )

    # §11 multilingual: non-Latin pages downweight text-tamper models only.
    if module in _TEXT_TAMPER_MODULES:
        confidence_scale *= ctx.text_tamper_scale

    output = infer_model(model_name, data, ctx, pipeline)

    mask_uri = None
    regions = None
    if output.pixel_mask is not None:
        mask_uri = ctx.save_mask(module.split(".")[-1], output.pixel_mask)
        # Localized regions for synthesis co-location (§10.4 add-on) — the same
        # mask, reduced to normalized hot-region boxes the classical detectors
        # also emit, so neural and classical findings can corroborate spatially.
        from fdp.pipelines.common.context import regions_from_mask
        regions = regions_from_mask(output.pixel_mask)

    evidence = Evidence(
        tag=tag,  # type: ignore[arg-type]
        pixel_mask_uri=mask_uri,
        regions=regions,
        rationale=(rationale or output.rationale) if tag == "MASK_RATIONALE" else None,
    )
    return ModuleResult(
        module=module,
        forgery_method=forgery_method,
        pipeline=pipeline,  # type: ignore[arg-type]
        page_index=ctx.page_index,
        sub_score=output.sub_score,
        confidence=max(0.0, min(1.0, output.confidence * confidence_scale)),
        deterministic=False,
        # Carry the capability-fallback flag through to synthesis so an
        # unavailable inpainting-class detector reads as a coverage GAP, not a
        # (placeholder) clean score (§10.5, ROADMAP A4 / GAP #2).
        unavailable=output.unavailable,
        evidence=evidence,
    )


def errored_neural(module: str, forgery_method: str, tag: str, pipeline: str,
                   ctx: PipelineContext, exc: Exception) -> ModuleResult:
    # Invariant #7: a failed model is recorded and skipped, never fatal.
    return ModuleResult(
        module=module,
        forgery_method=forgery_method,
        pipeline=pipeline,  # type: ignore[arg-type]
        page_index=ctx.page_index,
        sub_score=0.0,
        confidence=0.0,
        deterministic=False,
        error=f"{type(exc).__name__}: {exc}",
        evidence=Evidence(tag=tag),  # type: ignore[arg-type]
    )
