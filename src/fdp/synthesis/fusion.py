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
   - Barcode-decoded identity field (name/DOB/amount/policy number) disagrees
     with the visible document → floor 0.85. The barcode is self-contained
     ground truth for this document class (§ CARE rules 24, 64-66), so a
     confirmed mismatch outranks the generic CARE-critical floor (0.65).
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
from fdp.synthesis.co_location import _FAMILY as _REGION_FAMILY
from fdp.synthesis.weights import FusionConfig, load_weights

# ── Correlated-family de-duplication (ROADMAP A6 / GAP #10) ─────────────────
# The co-location hard-rule path already refuses to count two detectors of the
# same signal family as independent corroboration (co_location._FAMILY). The
# SOFT paths had no such de-correlation: ADQ+NADQ+BAG+ghost all read the same
# DCT-recompression physics, so a benign editor re-save that tickles the family
# once used to contribute three-to-four times to the aggregate (and additively
# in the learned head). Fix: per correlated family, the family speaks ONCE,
# with its strongest voice — among members that actually fire, only the largest
# contribution survives; the rest are suppressed (not treated as abstentions).
# A genuinely localized forgery is unaffected (≤1 family member firing → no
# change) and keeps its escalation via the co-location floor, where
# coefficient+ELA/noise counts as two independent families.
_DEDUP_FAMILIES = {"coefficient"}
_DEDUP_FIRE = 0.30   # same "actually fired" bar as co_location._MIN_FIRE


def correlated_family_drops(
    scores: dict[str, float], contribution: dict[str, float]
) -> set[str]:
    """Module names to suppress: for each correlated family, every firing
    member except the one with the largest (positive) contribution."""
    drops: set[str] = set()
    for fam in _DEDUP_FAMILIES:
        firing = [
            m for m, f in _REGION_FAMILY.items()
            if f == fam and scores.get(m, 0.0) >= _DEDUP_FIRE
            and contribution.get(m, 0.0) > 0
        ]
        if len(firing) >= 2:
            keep = max(firing, key=lambda m: contribution[m])
            drops.update(m for m in firing if m != keep)
    return drops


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

    Returns (score, aggregate_confidence). Score: errored/abstaining modules
    (confidence=0) drop out automatically (invariant #7 — contributing 0 to
    score_num is correct; they add nothing). Aggregate confidence: only modules
    that provided a meaningful confidence reading (conf > 0.05) count. This
    separates two distinct cases:
      - Errored module (conf=0, error set): should lower overall confidence
        → but only if actually errored, not if it ran cleanly and found nothing.
      - Successful abstention (sub=0, conf≈0): module ran, found no signal;
        NOT evidence of uncertainty, so it should NOT pull aggregate confidence
        down. ManTraNet returning conf=0 on a clean image is a clean verdict.
      - Intentionally low-confidence stub (conf=0.15–0.35): stub MLLM has no
        real discriminative ability; its low confidence should down-weight its
        SCORE contribution, not trigger a low-confidence forced-review.
    So conf_den only accumulates for modules with conf > 0.05. Truly errored
    modules (with the `error` field set) still have their weight contribute to
    conf_den to lower the aggregate (a job where detectors failed IS uncertain).
    """
    config = config or load_weights()
    score_num = score_den = 0.0
    conf_num = conf_den = 0.0
    _MEANINGFUL_CONF_THRESHOLD = 0.05

    # Correlated-family de-dup (A6): the family speaks once, strongest voice.
    drops: set[str] = set()
    if config.correlated_family_dedup:
        scores = {m.get("module", ""): float(m.get("sub_score", 0.0)) for m in modules}
        contrib = {
            m.get("module", ""): (
                config.weight_for(m.get("forgery_method", ""), m.get("module", ""))
                * float(m.get("confidence", 0.0)) * float(m.get("sub_score", 0.0))
            )
            for m in modules
        }
        drops = correlated_family_drops(scores, contrib)

    for m in modules:
        w = config.weight_for(m.get("forgery_method", ""), m.get("module", ""))
        c = float(m.get("confidence", 0.0))
        s = float(m.get("sub_score", 0.0))
        # A6 dedup suppresses the SCORE contribution of redundant same-family
        # voices only. Their confidence readings are real measurements and
        # still count toward aggregate confidence below — the §9.2 laundering
        # push (low-confidence forced review) must not change because a
        # redundant detector's score was capped.
        if m.get("module", "") not in drops:
            score_num += w * c * s
            score_den += w * c
        # For aggregate confidence: errored modules degrade confidence;
        # successful abstentions (conf=0, no error) do not.
        if m.get("error"):
            conf_den += w       # errored: counts as zero confidence
        elif c > _MEANINGFUL_CONF_THRESHOLD:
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
    barcode_mismatch: bool = False,          # barcode-decoded identity field disagrees
                                             # with the visible document (self-contained
                                             # ground truth — stronger than a generic
                                             # CARE-critical hit, see weights.yaml)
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
        if barcode_mismatch:
            risk = max(risk, rules.barcode_mismatch_floor)
            applied.append(
                "barcode-decoded identity field disagrees with the visible document "
                f"-> risk floor {rules.barcode_mismatch_floor}"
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
