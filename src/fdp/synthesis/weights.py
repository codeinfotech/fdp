"""
Loader for synthesis/weights.yaml (§10.4) — fusion weights, hard-rule
floors/ceilings, calibration curve, decision bands, forced-review thresholds.

Lives in its own module (not __init__) so pipeline code (e.g. the JPEG MLLM
module, which needs the AIGC trigger) can import the config without pulling
the whole synthesis package and risking import cycles.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

_WEIGHTS_PATH = Path(__file__).parent / "weights.yaml"
_MODULE_CAL_PATH = Path(__file__).parent / "module_calibration.yaml"
_FUSION_HEAD_PATH = Path(__file__).parent / "fusion_head.yaml"


class HardRules(BaseModel):
    valid_signature_ceiling: float = 0.2
    invalid_npi_floor: float = 0.8
    arithmetic_inconsistent_floor: float = 0.6
    cross_doc_reuse_floor: float = 0.7
    hostile_editor_floor: float = 0.85     # consumer/online editor / re-export engine
    fully_synthetic_floor: float = 0.85   # born-digital engine + synthetic font tell
    care_critical_floor: float = 0.65     # CARE critical rule fired (GST math, QR, words≠figures)
    co_located_high_value_floor: float = 0.7  # ≥2 independent image detectors on the
                                          # same region, overlapping a high-value token
    barcode_mismatch_floor: float = 0.85  # barcode-decoded identity field (name/DOB/
                                          # amount/policy number) disagrees with the
                                          # visible document. The barcode is
                                          # self-contained ground truth, so a confirmed
                                          # mismatch is stronger evidence than a generic
                                          # CARE-critical hit (0.65) — it should read
                                          # likely_forged, not just review.


class Bands(BaseModel):
    tau_low: float = 0.30
    tau_high: float = 0.65


class ForcedReview(BaseModel):
    aigc_trigger: float = 0.50
    aigc_trigger_conf: float = 0.40    # confidence gate for aigc_trigger — the
                                        # stub SDiFL's sub_score is a content-hash-
                                        # seeded placeholder in [0.30, 0.85] with
                                        # confidence capped at 0.35 (models/stub.py);
                                        # against a 0.50 trigger that fires on ~64%
                                        # of documents regardless of content. Only
                                        # trust the AIForge-Doc collapse-zone routing
                                        # when confidence is also >= 0.40 (above the
                                        # stub's ceiling), matching the same
                                        # stub-vs-real distinction text_tamper_trigger_conf
                                        # already makes for DocTamper.
    low_confidence_threshold: float = 0.28
    text_tamper_trigger: float = 0.85    # DocTamper/DTD high fire → route to human (§10.5)
    text_tamper_trigger_conf: float = 0.85  # confidence gate for high-fire trigger —
                                         # DocTamper fires ~0.9 on ALL document images;
                                         # only route when confidence is also high so that
                                         # low-discrimination uniform activations don't
                                         # force every authentic receipt to review.
    text_tamper_corroborate: float = 0.60  # moderate specialist fire, needs corroboration
    corroborate_other: float = 0.50      # an independent pixel detector must also fire
    corroborate_conf: float = 0.40       # corroborating module confidence gate (localized)
    # §10.5 / ROADMAP A4 + GAP #2 — when the AI-inpainting (SDiFL/MLLM) detector
    # class is UNAVAILABLE on the running backend, a clean-looking band cannot be
    # trusted in the AIForge-Doc collapse zone. This policy decides which
    # CLEAR-band documents are force-routed to human review anyway (docs already
    # in review/likely_forged route regardless). A review-workload vs. coverage
    # tradeoff — configurable; conservative default routes only the no-sensor
    # class (screenshots + born-digital renders), where AI generation/inpainting
    # is most plausible and pixel forensics is already N/A.
    #   off              — degraded-coverage marker only, never auto-route (0% vol)
    #   no_sensor_class  — route clear no-sensor image docs (~18% corpus on mps)
    #   all_png          — route all clear PNG docs (~41%)
    #   all_image        — route every clear image doc (~68%; "review everything")
    inpainting_unavailable_policy: str = "no_sensor_class"
    # ROADMAP C2 (2026-07-16): which pipelines' aigc_signals entries are TRUSTED
    # for the fully-synthetic aigc_score (fully_synthetic.py) and the aigc_hit
    # forced-review trigger (below). On the mps backend the SDiFL logical-model
    # slot is served by the C2 interim inpainting classifier, which measured
    # real signal on JPEG (AUC 0.877) but near-chance on PNG (AUC 0.464,
    # eval_c2_inpaint_classifier.py) — an untrusted PNG score pooled into a
    # shared max()/any() trigger with JPEG's real signal is pure noise (false
    # forced-reviews on clean PNGs), not a real detection. Default keeps BOTH
    # pipelines trusted (byte-identical to pre-C2 behavior, appropriate for the
    # stub backend and for a future SDiFL/inpainting model validated on both
    # formats); narrow to ["jpeg"] once a pipeline is running C2 (or any other
    # format-asymmetric detector) in the SDiFL slot. This does NOT affect
    # _inpainting_coverage()'s unavailable/no_sensor tracking (ROADMAP A4/GAP#2)
    # — that's backend-capability coverage, a different question from whether a
    # score that DID run is trusted.
    aigc_trusted_pipelines: list[str] = Field(default_factory=lambda: ["jpeg", "png"])


class CrossDocument(BaseModel):
    hamming_threshold: int = 8


class Arithmetic(BaseModel):
    abs_tol: float = 0.01
    rel_tol: float = 0.01
    min_confidence: float = 0.50
    # ROADMAP B8: the flat-amounts fallback's low-confidence downgrade also
    # requires a minimum duplicate-amounts ratio — see weights.yaml for the
    # fit-pool measurement behind this value.
    duplicate_ratio_threshold: float = 0.30


class FusionConfig(BaseModel):
    method_weights: dict[str, float] = Field(default_factory=dict)
    # Per-module weight overrides keyed by module name (e.g. "png.iml_vit").
    # Takes precedence over method_weights when the module name is present.
    # Allows PNG modules to have independent weights from same-method-name JPEG
    # modules (e.g. "Copy-move": 0.0 silences jpeg.mantranet but png.iml_vit
    # needs its own non-zero weight since AUC 0.83 on PNG).
    module_weights: dict[str, float] = Field(default_factory=dict)
    default_weight: float = 0.8
    hard_rules: HardRules = Field(default_factory=HardRules)
    calibration_curve: list[list[float]] = Field(
        default_factory=lambda: [[0.0, 0.0], [1.0, 0.92]]
    )
    bands: Bands = Field(default_factory=Bands)
    forced_review: ForcedReview = Field(default_factory=ForcedReview)
    cross_document: CrossDocument = Field(default_factory=CrossDocument)
    arithmetic: Arithmetic = Field(default_factory=Arithmetic)
    # Per-module calibration: module_key → [[raw, calibrated], ...] control points.
    # Populated from module_calibration.yaml; empty dict = identity (no-op).
    module_calibration: dict[str, list[list[float]]] = Field(default_factory=dict)
    # ROADMAP B3 source-conditioned calibration: source_class → {module → curve}.
    # Looked up BEFORE module_calibration (most-specific first); falls back to the
    # global curve when a (source_class, module) pair has no source-specific curve.
    # Empty = pure global calibration (byte-identical to pre-B3 behaviour).
    source_module_calibration: dict[str, dict[str, list[list[float]]]] = Field(
        default_factory=dict
    )
    # Learned fusion head: per-module coefficients for a logistic soft-aggregate
    # alternative. Empty = disabled (use confidence-weighted rule-based aggregate).
    # DEVIATION from §10.4 (user-authorized, hybrid mode keeps all hard rules).
    use_learned_head: bool = False
    fusion_head: dict[str, float] = Field(default_factory=dict)   # module → coefficient
    fusion_head_intercept: float = 0.0
    # ROADMAP A6: de-duplicate correlated-family signals (the DCT coefficient
    # family: ADQ/NADQ/BAG/ghost/CAT-Net) in the soft aggregate and learned
    # head — the family speaks once, with its strongest member. Kill switch
    # for eval comparisons; the co-location hard-rule path is unaffected.
    correlated_family_dedup: bool = True

    def weight_for(self, forgery_method: str, module: str = "") -> float:
        """Return the effective weight for a module result.

        Precedence: module_weights[module] > method_weights[forgery_method]
        > default_weight. Module-level overrides allow PNG detectors to have
        their own weight independent of same-method-name JPEG detectors.
        """
        if module and module in self.module_weights:
            return self.module_weights[module]
        return self.method_weights.get(forgery_method, self.default_weight)


@lru_cache(maxsize=1)
def load_weights() -> FusionConfig:
    with open(_WEIGHTS_PATH, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    # Merge optional per-module calibration (module_calibration.yaml).
    if _MODULE_CAL_PATH.exists():
        with open(_MODULE_CAL_PATH, encoding="utf-8") as f:
            cal = yaml.safe_load(f) or {}
        raw["module_calibration"] = cal.get("module_curves", {})
        raw["source_module_calibration"] = cal.get("source_curves", {})

    # Merge optional learned fusion head (fusion_head.yaml).
    if _FUSION_HEAD_PATH.exists():
        with open(_FUSION_HEAD_PATH, encoding="utf-8") as f:
            head = yaml.safe_load(f) or {}
        if head.get("coefficients"):
            raw["use_learned_head"] = True
            raw["fusion_head"] = head["coefficients"]
            raw["fusion_head_intercept"] = float(head.get("intercept", 0.0))

    return FusionConfig.model_validate(raw)
