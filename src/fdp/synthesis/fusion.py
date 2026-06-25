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
   - Consumer/online PDF editor or re-export engine produced the file
     (the "Sejda flattening" class) → floor 0.85. WHY a hard rule and not a
     soft signal: a flattened re-export leaves a single clean revision, so the
     structural modules (object_tree, xref_revisions, signature) confidently
     score 0 at high confidence. Confidence-weighted soft aggregation then
     DILUTES any lone editor/font signal into those zeros (a 0.7 hit collapses
     to ~0.06) and the document reads "clear". An authoritative claims document
     is never legitimately produced by a consumer editor, so this deterministic
     producer signal is promoted to a hard constraint. Suppressed under a valid
     signature, like the npi/arithmetic floors.
   - Born-digital generation engine (WeasyPrint, wkhtmltopdf, …) WITH a
     synthetic font tell (unembedded Type0/CID or renderer-default Nimbus/URW
     fonts) → floor 0.85. The corroboration guard is enforced upstream in
     synthesis._born_digital_synthetic() — engine alone does NOT fire here
     (prevents false-positives on legitimate PyFPDF-generated EHR documents).
     Same dilution trap as the hostile-editor case: the structural modules score
     a confident 0 on a clean-but-AI-generated doc, and the lone font signal
     dilutes away. The hard floor is the only escape. Suppressed under a valid
     signature like the other floors.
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
    hostile_editor_detected: bool = False,  # consumer/online editor / re-export engine
    fully_synthetic_detected: bool = False,  # born-digital engine + synthetic font tell
    care_critical_violation: bool = False,   # CARE critical business rule fired
    co_located_region_hit: bool = False,     # ≥2 independent image detectors on a
                                             # high-value token (co_location.py)
    neural_solo: bool = False,               # the only high signal is a lone learned
                                             # model — uncorroborated (bounded authority)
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
        if hostile_editor_detected:
            risk = max(risk, rules.hostile_editor_floor)
            applied.append(
                "consumer/online PDF editor or re-export engine produced the file "
                f"(structural edit trace erased) -> risk floor {rules.hostile_editor_floor}"
            )
        if fully_synthetic_detected:
            risk = max(risk, rules.fully_synthetic_floor)
            applied.append(
                "born-digital generation engine + synthetic fonts (no brand identity) "
                f"-> risk floor {rules.fully_synthetic_floor}"
            )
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
        if care_critical_violation:
            risk = max(risk, rules.care_critical_floor)
            applied.append(
                "CARE critical business rule fired (GST math / QR / words≠figures / GSTIN) "
                f"-> risk floor {rules.care_critical_floor}"
            )
        if co_located_region_hit:
            risk = max(risk, rules.co_located_high_value_floor)
            applied.append(
                "≥2 independent image detectors co-located on a high-value token "
                f"-> risk floor {rules.co_located_high_value_floor}"
            )
        if cross_doc_reuse:
            risk = max(risk, rules.cross_doc_reuse_floor)
            applied.append(
                f"cross-document image reuse -> risk floor {rules.cross_doc_reuse_floor}"
            )

    # Bounded learned authority: a single learned model must never reach
    # `likely_forged` on its own. When the only high signal is an uncorroborated
    # neural detector (no deterministic signal high, no co-location), cap the score
    # at the top of the review band so it force-routes to a human instead of
    # auto-convicting — the DocForge-Bench gap means a lone neural score is a
    # ranking signal, not a verdict. Deterministic floors above are unaffected
    # (neural_solo is computed false whenever any of them is active).
    if neural_solo and risk > config.bands.tau_high:
        risk = config.bands.tau_high
        applied.append(
            "uncorroborated lone neural signal -> capped at review band "
            f"({config.bands.tau_high}); learned models never convict alone"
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
