"""
CARE business-rules engine package.

Public API:
    evaluate(fields, module_results, cross_document, pdf_docinfo,
             reference_record, kie_engine) -> CareResult
"""

from fdp.synthesis.care_rules.evaluator import evaluate
from fdp.synthesis.care_rules.models import (
    CareFinding,
    CareResult,
    RuleRecord,
    RulebookConfig,
    load_rulebook,
)

__all__ = [
    "evaluate",
    "CareFinding",
    "CareResult",
    "RuleRecord",
    "RulebookConfig",
    "load_rulebook",
]
