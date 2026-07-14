"""
CARE business-rules data models.

CareFinding — one rule's verdict (flagged / passed / na / error).
CareResult  — full CARE assessment: score (%), category, all findings.
RuleRecord  — one entry from rulebook.yaml (loaded at import time).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

_RULEBOOK_PATH = Path(__file__).parent / "rulebook.yaml"


class RuleRecord(BaseModel):
    id: int
    theme: str
    theme_weight: int
    feature: str
    feature_weight: int
    overall_weightage: float       # % of 100 total
    scope: Literal[
        "forensic_mapped", "barcode", "intra_doc", "needs_reference"
    ]
    checker_id: str
    enabled: bool = True
    is_critical: bool = False


class RulebookConfig(BaseModel):
    bands: dict[str, float] = Field(
        default_factory=lambda: {"low_max": 30.0, "medium_max": 60.0}
    )
    rules: list[RuleRecord] = Field(default_factory=list)


@lru_cache(maxsize=1)
def load_rulebook() -> RulebookConfig:
    with open(_RULEBOOK_PATH, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return RulebookConfig.model_validate(raw)


class CareFinding(BaseModel):
    rule_id: int
    theme: str
    feature: str
    overall_weightage: float       # % contribution if this rule fires
    result: Literal["flagged", "passed", "na", "error"]
    claimed: str | None = None     # what the document shows
    expected: str | None = None    # what it should be
    basis: str | None = None       # human-readable explanation


class CareResult(BaseModel):
    score: float                   # 0.0..100.0 — Σ weightage where flagged
    category: Literal["Low", "Medium", "High"]
    findings: list[CareFinding] = Field(default_factory=list)
    critical_violations: list[str] = Field(default_factory=list)  # checker_ids
    kie_engine: str = "none"       # which extraction engine was used
    reference_used: bool = False   # whether an external reference_record was provided
    rules_run: int = 0
    rules_flagged: int = 0
    rules_na: int = 0
    rules_errored: int = 0
    # True when any checker crashed: the assessment is incomplete, not clean.
    degraded: bool = False


__all__ = ["RuleRecord", "RulebookConfig", "load_rulebook",
           "CareFinding", "CareResult"]
