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

from fdp.models.base import ImageInput, InferContext, NeuralOutput
from fdp.models.registry import get_model
from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.common.image_normalize import normalize
from fdp.schemas.results import Evidence, ModuleResult


def infer_model(model_name: str, data: bytes, ctx: PipelineContext,
                pipeline: str) -> NeuralOutput:
    """Run one logical model on the page's ORIGINAL bytes."""
    model = get_model(model_name)
    image = ImageInput(original_bytes=data, true_format=pipeline)
    if not model.reads_compression_history:
        # Separate normalized tensor for RGB/size needs; original_bytes is the
        # same object before and after (identity — see image_normalize.py).
        image = normalize(image)
    infer_ctx = InferContext(
        job_id=ctx.job_id,
        model_name=model_name,
        page_index=ctx.page_index,
        pipeline=pipeline,
        is_compression_history_model=model.reads_compression_history,
    )
    return model.infer(image, infer_ctx)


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
    output = infer_model(model_name, data, ctx, pipeline)

    mask_uri = None
    if output.pixel_mask is not None:
        mask_uri = ctx.save_mask(module.split(".")[-1], output.pixel_mask)

    evidence = Evidence(
        tag=tag,  # type: ignore[arg-type]
        pixel_mask_uri=mask_uri,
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
