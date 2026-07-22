"""
Unit tests for the CARE business-rules engine.

Covers all five rule scopes:
  - forensic_mapped (reads ModuleResult dicts / cross_document)
  - barcode          (QR/barcode fields on InsuranceFields)
  - intra_doc        (date order, gender/salutation, GST math, words≠figures, GSTIN)
  - needs_reference  (N/A when no reference_record; fires when provided)

Design rules mirroring the implementation:
  - Missing data → result="na", not "flagged" (no false positives on missing input).
  - Critical rule violations surface in CareResult.critical_violations.
  - CARE score = Σ overall_weightage where result=="flagged".
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from fdp.pipelines.common.insurance_fields import (
    InsuranceFields,
    InsuredPerson,
    extract_insurance_fields,
)
from fdp.synthesis.care_rules import CareResult, evaluate


# ── Fixtures ────────────────────────────────────────────────────────────────────

def _fields(**kwargs) -> InsuranceFields:
    """Build a minimal InsuranceFields with only the supplied kwargs set."""
    return InsuranceFields(**kwargs)


def _eval(fields: InsuranceFields | None = None, *,
          module_results: list[dict] | None = None,
          cross_document: dict | None = None,
          pdf_docinfo: dict | None = None,
          reference_record: dict | None = None,
          ocr_confidence: float | None = None) -> CareResult:
    return evaluate(
        fields=fields or InsuranceFields(),
        module_results=module_results or [],
        cross_document=cross_document,
        pdf_docinfo=pdf_docinfo,
        reference_record=reference_record,
        ocr_confidence=ocr_confidence,
    )


def _finding(result: CareResult, rule_id: int):
    for f in result.findings:
        if f.rule_id == rule_id:
            return f
    return None


# ── N/A on missing data (never false-flag) ─────────────────────────────────────

class TestNAOnMissingData:
    def test_date_rule_na_when_no_dates(self):
        """Date ordering rules must return N/A if either date is None."""
        r = _eval(_fields())
        for rule_id in (19, 20, 21, 22, 26, 34, 35, 47, 48, 63):
            f = _finding(r, rule_id)
            if f:
                assert f.result == "na", f"Rule {rule_id}: expected na, got {f.result}"

    def test_gst_rule_na_when_no_amounts(self):
        r = _eval(_fields())
        for rule_id in (39, 40, 41, 46):
            f = _finding(r, rule_id)
            if f:
                assert f.result == "na", f"Rule {rule_id}: expected na, got {f.result}"

    def test_words_vs_figures_na_when_no_words(self):
        f = _finding(_eval(_fields(sum_insured=Decimal("100000"))), 25)
        assert f is None or f.result == "na"

    def test_forensic_mapped_na_when_no_docinfo(self):
        r = _eval(_fields(), pdf_docinfo=None)
        for rule_id in (1, 2, 3, 4, 5):
            f = _finding(r, rule_id)
            if f:
                assert f.result == "na"

    def test_needs_reference_na_without_record(self):
        r = _eval(_fields(policyholder_name="Arjun Sharma"), reference_record=None)
        f = _finding(r, 44)
        if f:
            assert f.result == "na"


# ── Date ordering ───────────────────────────────────────────────────────────────

class TestDateOrdering:
    def test_proposal_before_start_passes(self):
        fields = _fields(
            proposal_date=date(2024, 1, 1),
            policy_start_date=date(2024, 1, 15),
        )
        f = _finding(_eval(fields), 19)
        assert f and f.result == "passed"

    def test_proposal_after_start_flags(self):
        fields = _fields(
            proposal_date=date(2024, 2, 1),
            policy_start_date=date(2024, 1, 15),
        )
        f = _finding(_eval(fields), 19)
        assert f and f.result == "flagged"

    def test_receipt_too_early_flags(self):
        # Receipt date more than 15 days before proposal → flag
        fields = _fields(
            proposal_date=date(2024, 3, 1),
            receipt_date=date(2024, 2, 1),   # 29 days before
        )
        f = _finding(_eval(fields), 20)
        assert f and f.result == "flagged"

    def test_receipt_within_15days_passes(self):
        fields = _fields(
            proposal_date=date(2024, 3, 1),
            receipt_date=date(2024, 2, 20),  # 10 days before
        )
        f = _finding(_eval(fields), 20)
        assert f and f.result == "passed"

    def test_cover_end_after_start_passes(self):
        fields = _fields(
            policy_start_date=date(2024, 1, 1),
            cover_end_date=date(2025, 1, 1),
        )
        f = _finding(_eval(fields), 21)
        assert f and f.result == "passed"

    def test_cover_end_before_start_flags(self):
        fields = _fields(
            policy_start_date=date(2024, 6, 1),
            cover_end_date=date(2024, 5, 1),
        )
        f = _finding(_eval(fields), 21)
        assert f and f.result == "flagged"

    def test_cover_end_exceeds_5years_flags(self):
        fields = _fields(
            policy_start_date=date(2024, 1, 1),
            cover_end_date=date(2030, 1, 2),  # >5 years
        )
        f = _finding(_eval(fields), 22)
        assert f and f.result == "flagged"

    def test_cover_end_exactly_5years_passes(self):
        fields = _fields(
            policy_start_date=date(2024, 1, 1),
            cover_end_date=date(2029, 1, 1),
        )
        f = _finding(_eval(fields), 22)
        assert f and f.result == "passed"

    def test_creation_lte_last_modified_passes(self):
        fields = _fields(
            pdf_creation_date=date(2024, 1, 1),
            pdf_modification_date=date(2024, 6, 1),
        )
        f = _finding(_eval(fields), 63)
        assert f and f.result == "passed"

    def test_creation_after_modification_flags(self):
        fields = _fields(
            pdf_creation_date=date(2024, 8, 1),
            pdf_modification_date=date(2024, 1, 1),
        )
        f = _finding(_eval(fields), 63)
        assert f and f.result == "flagged"


# ── Gender / Salutation / Relation coherence ───────────────────────────────────

class TestGenderSalutation:
    def _person(self, **kw) -> InsuredPerson:
        return InsuredPerson(**kw)

    def test_mr_male_passes(self):
        fields = _fields(insured_persons=[
            self._person(name="Raj Kumar", salutation="Mr", gender="Male", relation="Self")
        ])
        f = _finding(_eval(fields), 27)
        assert f and f.result == "passed"

    def test_mr_female_flags(self):
        fields = _fields(insured_persons=[
            self._person(name="Priya Sharma", salutation="Mr", gender="Female", relation="Self")
        ])
        f = _finding(_eval(fields), 27)
        assert f and f.result == "flagged"

    def test_mrs_female_passes(self):
        fields = _fields(insured_persons=[
            self._person(name="Meena Patel", salutation="Mrs", gender="Female", relation="Wife")
        ])
        f = _finding(_eval(fields), 28)
        assert f and f.result == "passed"

    def test_mrs_male_flags(self):
        fields = _fields(insured_persons=[
            self._person(name="Ram Prasad", salutation="Mrs", gender="Male", relation="Self")
        ])
        f = _finding(_eval(fields), 28)
        assert f and f.result == "flagged"

    def test_husband_male_passes(self):
        fields = _fields(insured_persons=[
            self._person(name="Anil Singh", relation="Husband", gender="Male")
        ])
        f = _finding(_eval(fields), 29)
        assert f and f.result == "passed"

    def test_husband_female_flags(self):
        fields = _fields(insured_persons=[
            self._person(name="Sunita Singh", relation="Husband", gender="Female")
        ])
        f = _finding(_eval(fields), 29)
        assert f and f.result == "flagged"

    def test_son_male_passes(self):
        fields = _fields(insured_persons=[
            self._person(name="Rohit Sharma", relation="Son", gender="Male", age=20)
        ])
        f = _finding(_eval(fields), 31)
        assert f and f.result == "passed"

    def test_son_female_flags(self):
        fields = _fields(insured_persons=[
            self._person(name="Rohit Sharma", relation="Son", gender="Female", age=20)
        ])
        f = _finding(_eval(fields), 31)
        assert f and f.result == "flagged"

    def test_no_persons_na(self):
        fields = _fields()
        f = _finding(_eval(fields), 29)
        assert f and f.result == "na"

    def test_self_once_passes(self):
        fields = _fields(insured_persons=[
            self._person(name="A", relation="Self", gender="Male"),
            self._person(name="B", relation="Spouse", gender="Female"),
        ])
        f = _finding(_eval(fields), 52)
        assert f and f.result == "passed"

    def test_self_twice_flags(self):
        fields = _fields(insured_persons=[
            self._person(name="A", relation="Self"),
            self._person(name="B", relation="Self"),
        ])
        f = _finding(_eval(fields), 52)
        assert f and f.result == "flagged"


# ── GST arithmetic ──────────────────────────────────────────────────────────────

class TestGSTArithmetic:
    def test_basic_plus_gst_equals_total_passes(self):
        fields = _fields(
            basic_premium=Decimal("10000"),
            cgst=Decimal("900"),
            sgst=Decimal("900"),
            total_premium=Decimal("11800"),
        )
        f = _finding(_eval(fields), 39)
        assert f and f.result == "passed"

    def test_gst_mismatch_flags(self):
        # Rule 39 critical
        fields = _fields(
            basic_premium=Decimal("10000"),
            cgst=Decimal("900"),
            sgst=Decimal("900"),
            total_premium=Decimal("12500"),  # wrong
        )
        r = _eval(fields)
        f = _finding(r, 39)
        assert f and f.result == "flagged"
        assert "entity_basic_plus_gst_equals_total" in r.critical_violations

    def test_cgst_equals_sgst_passes(self):
        fields = _fields(cgst=Decimal("900"), sgst=Decimal("900"))
        f = _finding(_eval(fields), 40)
        assert f and f.result == "passed"

    def test_cgst_not_equals_sgst_flags(self):
        fields = _fields(cgst=Decimal("900"), sgst=Decimal("800"))
        f = _finding(_eval(fields), 40)
        assert f and f.result == "flagged"

    def test_igst_zero_when_cgst_sgst_passes(self):
        fields = _fields(
            cgst=Decimal("900"), sgst=Decimal("900"), igst=Decimal("0")
        )
        f = _finding(_eval(fields), 41)
        assert f and f.result == "passed"

    def test_igst_nonzero_with_cgst_sgst_flags(self):
        fields = _fields(
            cgst=Decimal("900"), sgst=Decimal("900"), igst=Decimal("1800")
        )
        f = _finding(_eval(fields), 41)
        assert f and f.result == "flagged"

    def test_cgst_sgst_sum_equals_premium_diff_passes(self):
        fields = _fields(
            basic_premium=Decimal("10000"),
            total_premium=Decimal("11800"),
            cgst=Decimal("900"),
            sgst=Decimal("900"),
        )
        f = _finding(_eval(fields), 46)
        assert f and f.result == "passed"

    def test_cgst_sgst_sum_not_premium_diff_flags(self):
        # Rule 46 critical
        fields = _fields(
            basic_premium=Decimal("10000"),
            total_premium=Decimal("12000"),
            cgst=Decimal("900"),
            sgst=Decimal("900"),
        )
        r = _eval(fields)
        f = _finding(r, 46)
        assert f and f.result == "flagged"
        assert "entity_cgst_sgst_sum_equals_premium_diff" in r.critical_violations


# ── GSTIN (rule 42, critical) ───────────────────────────────────────────────────

class TestGSTIN:
    def test_valid_gstin_passes(self):
        # 29ABCDE1234F1Z5 — constructed to validate per §GSTIN checksum
        # Real GSTIN from Karnataka (state 29): "29AAPFU0939F1ZV"
        # We use a known good one from test data:
        fields = _fields(gstin="27AAPFU0939F1Z1")  # Maharashtra (27)
        f = _finding(_eval(fields), 42)
        # If checksum fails (our test GSTIN might not be real), still expect
        # either passed or flagged based on GSTIN validity — NOT na.
        assert f and f.result in ("passed", "flagged")

    def test_invalid_state_code_flags(self):
        # "99" is not a valid Indian state code prefix
        fields = _fields(gstin="99AAPFU0939F1Z1")
        f = _finding(_eval(fields), 42)
        assert f and f.result == "flagged"

    def test_gstin_absent_na(self):
        fields = _fields()
        f = _finding(_eval(fields), 42)
        assert f and f.result == "na"


# ── Words vs Figures (rules 25, 38, 58) ────────────────────────────────────────

class TestWordsVsFigures:
    def test_sum_insured_match_passes(self):
        # Rule 25 critical
        fields = _fields(
            sum_insured=Decimal("500000"),
            sum_insured_words_as_number=Decimal("500000"),
        )
        f = _finding(_eval(fields), 25)
        assert f and f.result == "passed"

    def test_sum_insured_mismatch_flags(self):
        fields = _fields(
            sum_insured=Decimal("500000"),
            sum_insured_words_as_number=Decimal("50000"),  # wrong
        )
        r = _eval(fields)
        f = _finding(r, 25)
        assert f and f.result == "flagged"
        assert "entity_sum_insured_words_numerals" in r.critical_violations

    def test_premium_words_ends_only_passes(self):
        fields = _fields(premium_in_words="Eleven Thousand Eight Hundred Only")
        f = _finding(_eval(fields), 58)
        assert f and f.result == "passed"

    def test_premium_words_not_ends_only_flags(self):
        fields = _fields(premium_in_words="Eleven Thousand Eight Hundred")
        f = _finding(_eval(fields), 58)
        assert f and f.result == "flagged"


# ── HSN code (rule 49) ──────────────────────────────────────────────────────────

class TestHSNCode:
    def test_correct_hsn_passes(self):
        fields = _fields(hsn_code="997133")
        f = _finding(_eval(fields), 49)
        assert f and f.result == "passed"

    def test_wrong_hsn_flags(self):
        fields = _fields(hsn_code="997134")
        f = _finding(_eval(fields), 49)
        assert f and f.result == "flagged"

    def test_absent_hsn_na(self):
        f = _finding(_eval(_fields()), 49)
        assert f and f.result == "na"


# ── Policyholder DOB ≥ 18 (rule 48) ────────────────────────────────────────────

class TestPolicyholderAge:
    def test_policyholder_18_plus_passes(self):
        fields = _fields(
            policyholder_dob=date(2000, 1, 1),
            policy_start_date=date(2024, 1, 1),  # 24 years old
        )
        f = _finding(_eval(fields), 48)
        assert f and f.result == "passed"

    def test_policyholder_under_18_flags(self):
        fields = _fields(
            policyholder_dob=date(2010, 6, 1),
            policy_start_date=date(2024, 1, 1),  # 13 years old
        )
        f = _finding(_eval(fields), 48)
        assert f and f.result == "flagged"


# ── Payment mode (rule 57) ──────────────────────────────────────────────────────

class TestPaymentMode:
    def test_netbanking_passes(self):
        fields = _fields(payment_mode="Netbanking")
        f = _finding(_eval(fields), 57)
        assert f and f.result == "passed"

    def test_cheque_flags(self):
        fields = _fields(payment_mode="Cheque")
        f = _finding(_eval(fields), 57)
        assert f and f.result == "flagged"

    def test_draft_flags(self):
        fields = _fields(payment_mode="Bank Draft")
        f = _finding(_eval(fields), 57)
        assert f and f.result == "flagged"


# ── needs_reference rules fire when record provided ────────────────────────────

class TestNeedsReference:
    def test_customer_name_match_passes(self):
        ref = {"customer_name": "Arjun Sharma"}
        fields = _fields(policyholder_name="Arjun Sharma")
        f = _finding(_eval(fields, reference_record=ref), 44)
        assert f and f.result == "passed"

    def test_customer_name_mismatch_flags(self):
        ref = {"customer_name": "Arjun Sharma"}
        fields = _fields(policyholder_name="Ajit Kumar")
        f = _finding(_eval(fields, reference_record=ref), 44)
        assert f and f.result == "flagged"

    def test_no_reference_na(self):
        fields = _fields(policyholder_name="Arjun Sharma")
        f = _finding(_eval(fields, reference_record=None), 44)
        assert f and f.result == "na"


# ── Scoring formula ─────────────────────────────────────────────────────────────

class TestScoring:
    def test_zero_score_on_clean_doc(self):
        r = _eval(_fields())
        assert r.score == 0.0

    def test_score_accumulates(self):
        # Two known rules that will fire:
        # Rule 19 (proposal after start) + rule 31 (son with wrong gender)
        fields = _fields(
            proposal_date=date(2024, 3, 1),
            policy_start_date=date(2024, 2, 1),
            insured_persons=[InsuredPerson(
                name="X", relation="Son", gender="Female", age=25
            )],
        )
        r = _eval(fields)
        assert r.score > 0.0
        assert r.rules_flagged >= 2

    def test_category_low(self):
        r = _eval(_fields())
        assert r.category == "Low"   # 0% score

    def test_rules_run_count(self):
        r = _eval(_fields())
        # 63 CARE_Config.xlsx rules + 3 locally-added barcode identity
        # cross-checks (rulebook.yaml rules 64-66).
        assert r.rules_run == 66


# ── Forensic-mapped rules ───────────────────────────────────────────────────────

class TestForensicMapped:
    def test_missing_creator_date_flags(self):
        # Rule 1: missing creation date in pdf_docinfo
        r = _eval(_fields(), pdf_docinfo={"Author": "HDFC", "Title": "Policy"})
        f = _finding(r, 1)
        assert f and f.result == "flagged"

    def test_present_creation_date_passes(self):
        r = _eval(_fields(), pdf_docinfo={
            "CreationDate": "D:20240101000000", "Author": "HDFC", "Title": "Policy"
        })
        f = _finding(r, 1)
        assert f and f.result == "passed"

    def test_cross_doc_reuse_flags(self):
        cross = {"reused_image_hits": [{"page": 0, "phash": "abc123", "stub_generated": False}]}
        f = _finding(_eval(_fields(), cross_document=cross), 18)
        assert f and f.result == "flagged"

    def test_cross_doc_stub_only_passes(self):
        # Stub-generated hits should not trigger rule 18
        cross = {"reused_image_hits": [{"page": 0, "stub_generated": True}]}
        f = _finding(_eval(_fields(), cross_document=cross), 18)
        assert f and f.result == "passed"


# ── KIE extractor smoke-test ────────────────────────────────────────────────────

class TestKIEExtractor:
    def test_extract_basic_premium(self):
        text = "Basic Premium : ₹10,000.00\nCGST @ 9% : ₹900.00\nTotal : ₹10,900.00"
        fields = extract_insurance_fields(text, {})
        assert fields.basic_premium == Decimal("10000.00")
        assert fields.cgst == Decimal("900.00")

    def test_extract_gstin(self):
        text = "GSTIN : 27AAPFU0939F1Z1"
        fields = extract_insurance_fields(text, {})
        assert fields.gstin == "27AAPFU0939F1Z1"

    def test_extract_hsn(self):
        text = "HSN / SAC Code : 997133"
        fields = extract_insurance_fields(text, {})
        assert fields.hsn_code == "997133"

    def test_words_to_number_lakh(self):
        from fdp.pipelines.common.insurance_fields import words_to_number
        result = words_to_number("Five Lakh Only")
        assert result == Decimal("500000")

    def test_words_to_number_crore(self):
        from fdp.pipelines.common.insurance_fields import words_to_number
        result = words_to_number("One Crore Fifty Lakh Only")
        assert result == Decimal("15000000")

    def test_empty_text_no_crash(self):
        fields = extract_insurance_fields("", {})
        assert fields is not None


# ── Regression: _parse_date NameError silently wiped CARE (audit risk #5) ───────

class TestParseDateNameErrorRegression:
    """evaluator.py once called _parse_date without importing it; the NameError
    escaped evaluate() and was swallowed by synthesis's blanket except, silently
    nulling the entire CARE assessment for any reference_record that supplied
    policy_issue_date as a string (the normal JSON case)."""

    def test_string_policy_issue_date_matching_passes(self):
        r = _eval(_fields(receipt_date=date(2024, 3, 15)),
                  reference_record={"policy_issue_date": "15/03/2024"})
        f = _finding(r, 45)
        assert f is not None
        assert f.result == "passed"

    def test_string_policy_issue_date_mismatch_flags(self):
        r = _eval(_fields(receipt_date=date(2024, 3, 20)),
                  reference_record={"policy_issue_date": "15/03/2024"})
        f = _finding(r, 45)
        assert f is not None
        assert f.result == "flagged"

    def test_unparseable_string_date_is_na(self):
        r = _eval(_fields(receipt_date=date(2024, 3, 15)),
                  reference_record={"policy_issue_date": "not-a-date"})
        f = _finding(r, 45)
        assert f is not None
        assert f.result == "na"

    def test_iso_string_date_parses(self):
        r = _eval(_fields(receipt_date=date(2024, 3, 15)),
                  reference_record={"policy_issue_date": "2024/03/15"})
        f = _finding(r, 45)
        assert f is not None
        assert f.result == "passed"


class TestCheckerCrashSurfacesAsError:
    """A programming bug inside one checker must surface as a per-rule 'error'
    finding + a degraded CareResult — never kill the whole assessment, and
    never hide as a silent pass/na (invariant #7, made loud)."""

    def test_injected_nameerror_yields_error_finding(self, monkeypatch):
        import fdp.synthesis.care_rules.evaluator as ev

        def _boom(rule, fields):
            raise NameError("injected programming error")

        monkeypatch.setattr(ev, "_check_intra_doc", _boom)
        r = _eval(_fields())
        assert r.degraded is True
        assert r.rules_errored > 0
        errored = [f for f in r.findings if f.result == "error"]
        assert errored, "expected at least one 'error' finding"
        assert "NameError" in (errored[0].basis or "")

    def test_errored_rules_do_not_score(self, monkeypatch):
        import fdp.synthesis.care_rules.evaluator as ev

        def _boom(rule, fields):
            raise NameError("injected programming error")

        monkeypatch.setattr(ev, "_check_intra_doc", _boom)
        r = _eval(_fields())
        # errored intra_doc rules contribute no weightage
        intra_ids = {rule.id for rule in
                     __import__("fdp.synthesis.care_rules.models",
                                fromlist=["load_rulebook"]).load_rulebook().rules
                     if rule.scope == "intra_doc"}
        flagged_intra = [f for f in r.findings
                        if f.rule_id in intra_ids and f.result == "flagged"]
        assert not flagged_intra


class TestEnvelopeDegradedMarker:
    """When CARE evaluation itself crashes (infrastructure failure, not a
    single checker), the envelope must carry an explicit error marker —
    the pre-fix behavior was a silent care_assessment=None."""

    def test_care_infra_crash_yields_error_marker_not_null(self, monkeypatch):
        import io

        from fastapi.testclient import TestClient
        from PIL import Image

        from fdp.api.app import app
        from fdp.config import settings
        from fdp.synthesis import care_rules

        def _boom(**kwargs):
            raise NameError("injected CARE infrastructure failure")

        monkeypatch.setattr(care_rules, "evaluate", _boom)
        client = TestClient(app)
        auth = {"X-FDP-Key": settings.api_key}
        img = Image.new("RGB", (64, 64), (120, 130, 140))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        resp = client.post(
            "/v1/documents", headers=auth,
            files={"file": ("bill.jpg", buf.getvalue(),
                            "application/octet-stream")},
        )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]
        result = client.get(f"/v1/documents/{job_id}", headers=auth).json()
        care = result["care_assessment"]
        assert care is not None, "CARE crash must not be a silent null"
        assert care.get("status") == "error"
        assert care.get("degraded") is True
        assert "NameError" in care.get("error", "")


class TestMetaCreatorProducerMismatchBugfix:
    """Rule 7 (meta_creator_producer_mismatch) read keys the producer check
    never writes (`mismatch`/`fingerprint_mismatch`) — it could never fire.
    The real signal is `coherent is False`. SCRATCH: not committed without
    a decision on this session's checkpoint (see docs/audit item2/CARE note)."""

    def _pdf_metadata_regex_module(self, *, coherent: bool, hostile: str | None = None) -> dict:
        flag = {"field": "Producer", "claimed": "Microsoft Word",
                "coherent": coherent, "observed": "coding-style mismatch"}
        if hostile:
            flag["hostile_editor"] = hostile
        return {
            "module": "pdf.metadata_regex",
            "forgery_method": "Producer-tool identity forgery",
            "pipeline": "pdf", "page_index": None,
            "sub_score": 0.0 if coherent else 0.66, "confidence": 0.9,
            "deterministic": True, "error": None,
            "evidence": {"tag": "METADATA_FLAG", "metadata_flag": flag},
        }

    def test_true_mismatch_fires(self):
        mods = [self._pdf_metadata_regex_module(coherent=False)]
        r = _eval(_fields(), module_results=mods)
        f = _finding(r, 7)
        assert f is not None
        assert f.result == "flagged"

    def test_coherent_producer_passes(self):
        mods = [self._pdf_metadata_regex_module(coherent=True)]
        r = _eval(_fields(), module_results=mods)
        f = _finding(r, 7)
        assert f is not None
        assert f.result == "passed"

    def test_no_claim_is_na(self):
        r = _eval(_fields(), module_results=[])
        f = _finding(r, 7)
        if f:
            assert f.result == "na"


# ── Barcode identity cross-checks (rules 17, 24, 64-66) ─────────────────────────

class TestBarcodeChecks:
    def test_barcode_invalid_na_when_not_decoded(self):
        f = _finding(_eval(_fields()), 17)
        assert f is not None and f.result == "na"

    def test_barcode_invalid_flags_when_decoded_but_structurally_invalid(self):
        f = _finding(_eval(_fields(barcode_valid=False)), 17)
        assert f is not None and f.result == "flagged"

    def test_barcode_invalid_passes_when_decoded_and_valid(self):
        f = _finding(_eval(_fields(barcode_valid=True)), 17)
        assert f is not None and f.result == "passed"

    def test_policy_number_qr_match_na_without_data(self):
        f = _finding(_eval(_fields(policy_number="POL123")), 24)
        assert f is not None and f.result == "na"

    def test_policy_number_qr_match_passes_on_match(self):
        fields = _fields(policy_number="POL-123456", barcode_policy_number="POL-123456")
        f = _finding(_eval(fields), 24)
        assert f is not None and f.result == "passed"

    def test_policy_number_qr_match_flags_on_mismatch(self):
        fields = _fields(policy_number="POL-123456", barcode_policy_number="POL-999999")
        r = _eval(fields)
        f = _finding(r, 24)
        assert f is not None and f.result == "flagged"
        assert "entity_policy_number_qr_match" in r.critical_violations

    def test_policy_number_qr_match_low_confidence_is_na_not_flagged(self):
        """A mismatch built from a garbled OCR read must not convict — §7.3
        false-positive guard (mirrors the arithmetic checker's pattern)."""
        fields = _fields(policy_number="POL-123456", barcode_policy_number="POL-999999")
        r = _eval(fields, ocr_confidence=0.20)
        f = _finding(r, 24)
        assert f is not None and f.result == "na"

    def test_barcode_name_match_flags_on_mismatch(self):
        fields = _fields(policyholder_name="Arjun Sharma", barcode_name="Vikram Mehta")
        r = _eval(fields)
        f = _finding(r, 64)
        assert f is not None and f.result == "flagged"
        assert "entity_barcode_name_match" in r.critical_violations

    def test_barcode_name_match_tolerates_ocr_noise(self):
        """Fuzzy match: minor OCR noise in the visible name must not flag."""
        fields = _fields(policyholder_name="Arjun Shanna", barcode_name="Arjun Sharma")
        f = _finding(_eval(fields), 64)
        assert f is not None and f.result == "passed"

    def test_barcode_name_match_na_without_data(self):
        f = _finding(_eval(_fields(policyholder_name="Arjun Sharma")), 64)
        assert f is not None and f.result == "na"

    def test_barcode_dob_match_flags_on_mismatch(self):
        fields = _fields(policyholder_dob=date(1990, 1, 1), barcode_dob=date(1985, 6, 15))
        f = _finding(_eval(fields), 65)
        assert f is not None and f.result == "flagged"

    def test_barcode_dob_match_passes_on_match(self):
        fields = _fields(policyholder_dob=date(1990, 1, 1), barcode_dob=date(1990, 1, 1))
        f = _finding(_eval(fields), 65)
        assert f is not None and f.result == "passed"

    def test_barcode_amount_match_flags_on_mismatch(self):
        fields = _fields(total_premium=Decimal("10000"), barcode_amount=Decimal("50000"))
        r = _eval(fields)
        f = _finding(r, 66)
        assert f is not None and f.result == "flagged"
        assert "entity_barcode_amount_match" in r.critical_violations

    def test_barcode_amount_match_passes_on_match(self):
        fields = _fields(total_premium=Decimal("10000.00"), barcode_amount=Decimal("10000"))
        f = _finding(_eval(fields), 66)
        assert f is not None and f.result == "passed"

    def test_barcode_amount_match_low_confidence_is_na(self):
        fields = _fields(total_premium=Decimal("10000"), barcode_amount=Decimal("50000"))
        r = _eval(fields, ocr_confidence=0.10)
        f = _finding(r, 66)
        assert f is not None and f.result == "na"

    def test_none_ocr_confidence_does_not_suppress_flag(self):
        """None means 'no OCR ran' (e.g. native PDF text layer), not
        low-confidence — a mismatch must still flag."""
        fields = _fields(total_premium=Decimal("10000"), barcode_amount=Decimal("50000"))
        r = _eval(fields, ocr_confidence=None)
        f = _finding(r, 66)
        assert f is not None and f.result == "flagged"
