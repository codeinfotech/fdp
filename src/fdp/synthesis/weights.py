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


class Bands(BaseModel):
    tau_low: float = 0.30
    tau_high: float = 0.65


class ForcedReview(BaseModel):
    aigc_trigger: float = 0.50
    low_confidence_threshold: float = 0.40
    text_tamper_trigger: float = 0.85    # DocTamper/DTD high fire → route to human (§10.5)
    text_tamper_corroborate: float = 0.60  # moderate specialist fire, needs corroboration
    corroborate_other: float = 0.50      # an independent pixel detector must also fire


class CrossDocument(BaseModel):
    hamming_threshold: int = 8


class Arithmetic(BaseModel):
    abs_tol: float = 0.01
    rel_tol: float = 0.01
    min_confidence: float = 0.50


class FusionConfig(BaseModel):
    method_weights: dict[str, float] = Field(default_factory=dict)
    default_weight: float = 0.8
    hard_rules: HardRules = Field(default_factory=HardRules)
    calibration_curve: list[list[float]] = Field(
        default_factory=lambda: [[0.0, 0.0], [1.0, 0.92]]
    )
    bands: Bands = Field(default_factory=Bands)
    forced_review: ForcedReview = Field(default_factory=ForcedReview)
    cross_document: CrossDocument = Field(default_factory=CrossDocument)
    arithmetic: Arithmetic = Field(default_factory=Arithmetic)

    def weight_for(self, forgery_method: str) -> float:
        return self.method_weights.get(forgery_method, self.default_weight)


@lru_cache(maxsize=1)
def load_weights() -> FusionConfig:
    with open(_WEIGHTS_PATH, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return FusionConfig.model_validate(raw)
