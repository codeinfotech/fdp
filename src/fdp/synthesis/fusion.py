"""
Calibrated rule-based fusion → RISK SCORE (§10.4).

DECISION (per spec): rules, not a learned meta-classifier.
- The DocForge-Bench calibration gap means a meta-classifier trained on
  benchmark scores would inherit and launder that miscalibration into one
  opaque number.
- This output goes to claims investigators and potentially adjudication: a
  rule stack ("invalid NPI → risk floor 0.8") is inspectable and contestable;
  a learned blend is not.
- Deterministic signals are high-precision and deserve to be HARD CONSTRAINTS,
  not soft features a learner might dilute.

Order of application:
1. Confidence-weighted soft aggregation of module sub_scores
   (Σ wᵢ·confidenceᵢ·sub_scoreᵢ / Σ wᵢ·confidenceᵢ) rolled up per §10.3,
   weights from synthesis/weights.yaml. Laundered/low-quality inputs carry low
   confidence and self-downweight (§9.2).
2. Calibration curve (calibration.py) on the soft aggregate.
3. Hard rules applied to the CALIBRATED value — floors/ceilings are statements
   about the FINAL risk_score ("invalid NPI → risk floor 0.8" must mean the
   delivered score is ≥ 0.8), so they go after calibration; calibrating after
   the floor would silently lower it.
   - Valid cryptographic signature, nothing changed after signing → ceiling 0.2.
     Per §10.4.1 only a cross-document reuse hit may override this ceiling:
     the npi/arithmetic floors are suppressed under a valid signature, the
     reuse floor is not.
   - Invalid NPI / registry lookup fails → floor 0.8.
   - Arithmetic internally inconsistent → floor 0.6.
   - Cross-document image reuse hit → floor 0.7.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from fdp.synthesis.calibration import band_for, calibrate
from fdp.synthesis.weights import FusionConfig, load_weights


@dataclass
class FusionResult:
    risk_score: float
    risk_band: str
    raw_soft: float                 # pre-calibration soft aggregate
    calibrated: float               # post-calibration, pre-hard-rules
    aggregate_confidence: float     # weighted mean confidence of the inputs
    applied_rules: list[str] = field(default_factory=list)


def soft_aggregate(
    modules: list[dict], config: FusionConfig | None = None
) -> tuple[float, float]:
    """Confidence-weighted soft aggregation (§10.4.2).

    Returns (score, aggregate_confidence). Errored modules carry confidence 0
    and drop out of the score automatically (invariant #7), but still pull the
    aggregate confidence down — a job where half the detectors failed should
    look less certain, and §10.5 routes low confidence to human review.
    """
    config = config or load_weights()
    score_num = score_den = 0.0
    conf_num = conf_den = 0.0
    for m in modules:
        w = config.weight_for(m.get("forgery_method", ""))
        c = float(m.get("confidence", 0.0))
        s = float(m.get("sub_score", 0.0))
        score_num += w * c * s
        score_den += w * c
        conf_num += w * c
        conf_den += w
    score = score_num / score_den if score_den > 0 else 0.0
    confidence = conf_num / conf_den if conf_den > 0 else 0.0
    return score, confidence


def fuse(
    raw_soft: float,
    aggregate_confidence: float,
    *,
    signature_authentic: bool,      # signed, valid, nothing changed after signing
    npi_valid: bool | None,         # None = no provider id found / lookup unavailable
    arithmetic_consistent: bool | None,  # None = not enough amounts to check
    cross_doc_reuse: bool,
    config: FusionConfig | None = None,
) -> FusionResult:
    config = config or load_weights()
    rules = config.hard_rules
    applied: list[str] = []

    risk = calibrate(raw_soft, config.calibration_curve)
    calibrated = risk

    if signature_authentic:
        risk = min(risk, rules.valid_signature_ceiling)
        applied.append(
            f"valid signature, no post-sign change -> risk ceiling {rules.valid_signature_ceiling}"
        )
        # Only cross-document reuse may override the ceiling (§10.4.1).
        if cross_doc_reuse:
            risk = max(risk, rules.cross_doc_reuse_floor)
            applied.append(
                f"cross-document image reuse -> risk floor {rules.cross_doc_reuse_floor} "
                "(overrides signature ceiling)"
            )
    else:
        if npi_valid is False:
            risk = max(risk, rules.invalid_npi_floor)
            applied.append(
                f"provider registry lookup failed -> risk floor {rules.invalid_npi_floor}"
            )
        if arithmetic_consistent is False:
            risk = max(risk, rules.arithmetic_inconsistent_floor)
            applied.append(
                "arithmetic internally inconsistent -> "
                f"risk floor {rules.arithmetic_inconsistent_floor}"
            )
        if cross_doc_reuse:
            risk = max(risk, rules.cross_doc_reuse_floor)
            applied.append(
                f"cross-document image reuse -> risk floor {rules.cross_doc_reuse_floor}"
            )

    risk = max(0.0, min(1.0, risk))
    return FusionResult(
        risk_score=risk,
        risk_band=band_for(risk, config.bands.tau_low, config.bands.tau_high),
        raw_soft=raw_soft,
        calibrated=calibrated,
        aggregate_confidence=aggregate_confidence,
        applied_rules=applied,
    )
