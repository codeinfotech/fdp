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


def run(data: bytes, ctx: PipelineContext) -> tuple[ModuleResult, float | None, float | None]:
    """Returns (module result, raw SDiFL diffusion signal, SDiFL confidence).

    SDiFL and ForgerySleuth are isolated: a ForgerySleuth failure never loses
    the SDiFL signal (which synthesis needs for the forced-review decision).
    The returned signal is None when SDiFL is UNAVAILABLE on this backend (e.g.
    mps — it does not fit 16 GB), so synthesis does not read its absence as clean.

    The confidence is SDiFL's own (not ForgerySleuth's): under the stub backend
    it is capped at 0.35 (models/stub.py `_CONF_HI`), which the forced_review
    aigc_trigger_conf gate uses to distinguish stub noise from a real model's
    detection (§10.5 mandate is about trusting a REAL diffusion signal, not a
    content-hash-seeded placeholder in the same numeric range as the trigger).
    """
    from fdp.pipelines.common.neural import errored_neural

    trigger = load_weights().forced_review.aigc_trigger

    # SDiFL runs first and independently. sdifl_score (local, for the rationale/
    # method choice) stays 0.0 on failure OR unavailability; sdifl_signal (returned
    # to synthesis) is None ONLY when the detector was unavailable — distinct from
    # a 0.0 "ran, no diffusion signal". sdifl_confidence mirrors the same None-on-
    # unavailable / 0.0-on-error-or-ran semantics.
    sdifl_score: float = 0.0
    sdifl_signal: float | None = 0.0
    sdifl_confidence: float | None = 0.0
    try:
        sdifl = infer_model(SDIFL_MODEL, data, ctx, "jpeg")
        if sdifl.unavailable:
            sdifl_signal = None
            sdifl_confidence = None
        else:
            sdifl_score = sdifl.sub_score
            sdifl_signal = sdifl.sub_score
            sdifl_confidence = sdifl.confidence
    except Exception:
        pass

    diffusion_driven = sdifl_score >= trigger
    method = ForgeryMethod.AI_INPAINTING if diffusion_driven else ForgeryMethod.EXPLAINABLE_DETECTION
    rationale_prefix = (
        f"SDiFL diffusion-signature signal {sdifl_score:.2f} ≥ trigger "
        f"{trigger:.2f} — AIForge-Doc collapse zone, score not trusted, "
        "human review forced. "
        if diffusion_driven else ""
    )

    # ForgerySleuth wrapped separately so its failure doesn't lose sdifl_score.
    try:
        result = run_neural_module(
            module=MODULE,
            model_name=MLLM_MODEL,
            forgery_method=method,
            tag="MASK_RATIONALE",
            pipeline="jpeg",
            data=data,
            ctx=ctx,
        )
    except Exception as exc:
        result = errored_neural(MODULE, method, "MASK_RATIONALE", "jpeg", ctx, exc)

    # Always write rationale text when the diffusion signal drove the finding,
    # even if ForgerySleuth errored — so evidence.rationale carries the signal.
    if rationale_prefix:
        result.evidence.rationale = rationale_prefix + (result.evidence.rationale or "")
    if diffusion_driven and result.error is None:
        result.sub_score = max(result.sub_score, sdifl_score)

    return result, sdifl_signal, sdifl_confidence
