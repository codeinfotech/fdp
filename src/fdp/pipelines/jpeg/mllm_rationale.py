"""
MLLM hybrid (ForgerySleuth/FakeShield) + SDiFL → MASK_RATIONALE (§9.2).

NAMING DECISION — settled per ARCHITECTURE.md §13 / FORGERY_METHODS.md: this
one module fires for two distinct Reference rows, and the emitted
`forgery_method` depends on the trigger:

- "AI inpainting / generative fill"  — when the diffusion/inpainting signal is
  the driver (SDiFL score at or above the configured low trigger).
- "Explainable / investigator-ready detection" — when the module is invoked
  purely to add a written rationale to another module's hit (no diffusion
  signal above trigger).

The SDiFL score is also returned raw: region localization happens here in the
pipeline, but the fully-synthetic DECISION fuses it with registry + arithmetic
at synthesis (§10.2 / §13 discrepancy 3). Any score above the trigger puts the
document in the AIForge-Doc collapse zone (AUC 0.98 → 0.56) and §10.5 forces
human review regardless of the numeric risk score.
"""

from __future__ import annotations

from fdp.pipelines.common.context import PipelineContext
from fdp.pipelines.common.neural import infer_model, run_neural_module
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import ModuleResult
from fdp.synthesis.weights import load_weights

MODULE = "jpeg.mllm_rationale"
MLLM_MODEL = "ForgerySleuth"   # shared MLLM instance — see §9.4
SDIFL_MODEL = "SDiFL"


def run(data: bytes, ctx: PipelineContext) -> tuple[ModuleResult, float]:
    """Returns (module result, raw SDiFL diffusion signal for synthesis)."""
    trigger = load_weights().forced_review.aigc_trigger

    sdifl = infer_model(SDIFL_MODEL, data, ctx, "jpeg")
    diffusion_driven = sdifl.sub_score >= trigger

    if diffusion_driven:
        method = ForgeryMethod.AI_INPAINTING
        rationale_prefix = (
            f"SDiFL diffusion-signature signal {sdifl.sub_score:.2f} ≥ trigger "
            f"{trigger:.2f} — AIForge-Doc collapse zone, score not trusted, "
            "human review forced. "
        )
    else:
        method = ForgeryMethod.EXPLAINABLE_DETECTION
        rationale_prefix = ""

    result = run_neural_module(
        module=MODULE,
        model_name=MLLM_MODEL,
        forgery_method=method,
        tag="MASK_RATIONALE",
        pipeline="jpeg",
        data=data,
        ctx=ctx,
    )
    if rationale_prefix:
        result.evidence.rationale = rationale_prefix + (result.evidence.rationale or "")
        # The diffusion signal drives the finding, not the MLLM's own score.
        result.sub_score = max(result.sub_score, sdifl.sub_score)
    return result, sdifl.sub_score
