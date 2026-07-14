"""
Pydantic v2 data contracts — the spine of the system (ARCHITECTURE.md §5).

Every module writes a ModuleResult; Synthesis aggregates them into DocumentResult.
All output tags required by the Reference are represented in Evidence.tag.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class RejectionReason(BaseModel):
    reason: str
    detail: str | None = None


class Evidence(BaseModel):
    tag: Literal[
        "PIXEL_MASK",
        "BYTE_OBJECT_RANGE",
        "METADATA_FLAG",
        "MASK_RATIONALE",
        "REVISION_CHAIN",
        "SIGNATURE_FLAG",
        "RISK_SCORE",
    ]
    pixel_mask_uri: str | None = None
    byte_object_range: list[dict] | None = None
    metadata_flag: dict | None = None
    rationale: str | None = None
    revision_chain: dict | None = None
    signature_flag: dict | None = None
    # Spatial substrate for synthesis co-location (§10.4 add-on): the hot
    # regions a PIXEL_MASK/MASK_RATIONALE module fired on, in NORMALIZED page
    # coordinates (0..1, top-left origin). Each entry: {x0, y0, x1, y1, score}.
    # Optional and additive — None means "no localized regions" (e.g. metadata
    # flags, or a module that produced a mask but no concentrated hot area).
    regions: list[dict] | None = None


class ModuleResult(BaseModel):
    module: str
    forgery_method: str
    pipeline: Literal["pdf", "jpeg", "png", "synthesis"]
    page_index: int | None = None
    sub_score: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: Evidence
    deterministic: bool
    error: str | None = None
    explanation: str | None = None
    # True when a StubForensicModel was substituted as a capability fallback
    # (the real model is unavailable on this backend — e.g. the 7B MLLM/SDiFL
    # class on mps). Distinct from error (the module ran cleanly, but on a stub):
    # consumers must NOT read the placeholder sub_score as analysis, and
    # synthesis treats an unavailable inpainting-class detector as a coverage
    # GAP, never as a clean verdict (§10.5, ROADMAP A4 / GAP #2).
    unavailable: bool = False

    @model_validator(mode="after")
    def _populate_explanation(self) -> "ModuleResult":
        if self.explanation is None:
            from fdp.schemas.methods import METHOD_EXPLANATIONS
            self.explanation = METHOD_EXPLANATIONS.get(self.forgery_method)
        return self


class PageResult(BaseModel):
    page_index: int
    source_kind: Literal[
        "native_text", "embedded_image", "scanned_image", "native_image"
    ]
    modules: list[ModuleResult]
    page_risk: float = Field(ge=0.0, le=1.0)
    page_band: Literal["clear", "review", "likely_forged"]


class DocumentResult(BaseModel):
    job_id: str
    status: Literal[
        "queued", "processing", "completed", "rejected", "error", "needs_review"
    ]
    true_format: str | None = None
    rejection: RejectionReason | None = None
    pages: list[PageResult]
    cross_document: dict | None = None
    fully_synthetic: dict | None = None
    care_assessment: dict | None = None   # CARE business-rules score + findings
    risk_score: float | None = Field(default=None, ge=0.0, le=1.0)
    risk_band: Literal["clear", "review", "likely_forged"] | None = None
    # Pre-calibration aggregate + its confidence — exposed (additive) so the
    # measured-authority tooling (scripts/fit_calibration.py) can fit the
    # calibration curve on raw ranking scores vs. ground-truth labels.
    raw_soft: float | None = Field(default=None, ge=0.0, le=1.0)
    aggregate_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    forced_review: bool
    forced_review_reason: str | None = None
    # Detection-coverage transparency (§10.5, ROADMAP A4 / GAP #2): when a
    # designated detector class (e.g. AI-inpainting / SDiFL) is unavailable on
    # the running backend, this marks the document's assessment as degraded so a
    # clean-looking band is never silently trusted. None = full coverage.
    # Shape: {"degraded": bool, "missing": [str], "note": str}.
    coverage: dict | None = None
    evidence_index: dict
    audit_ref: str
    created_at: datetime
    completed_at: datetime | None = None
