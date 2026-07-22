"""
CARE business-rules evaluator (§CARE).

evaluate() is the single entry point.  It:
  1. Loads the rulebook (63 rules, data-driven from rulebook.yaml).
  2. For each enabled rule, dispatches to the appropriate checker by scope:
       forensic_mapped  → reads existing ModuleResult/cross_document data
       barcode          → reads InsuranceFields.qr_content / .barcode_valid /
                           .barcode_name / .barcode_dob / .barcode_amount /
                           .barcode_policy_number vs the visible fields
       intra_doc        → deterministic field checks on InsuranceFields
       needs_reference  → uses reference_record dict when provided, else N/A
  3. Collects CareFinding per rule (flagged / passed / na).
  4. Computes the weighted CARE score (Σ overall_weightage where flagged).
  5. Returns CareResult.

Design rules (same as arithmetic.py):
  - Never raise: missing data → "na", not a crash (invariant #7). A checker
    that crashes anyway (a programming bug, not missing data) yields a
    per-rule "error" finding and marks the CareResult degraded — loud in the
    envelope, never a silent null.
  - Missing data is never a false flag: N/A preserves innocent-until-proven.
  - Pure function: no I/O, no side effects.
  - PII discipline: findings name field names and computed values only,
    never raw document prose.
"""

from __future__ import annotations

import difflib
import re
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any

from fdp.pipelines.common.insurance_fields import (
    InsuranceFields,
    _GSTIN_STATE_CODES,
    _parse_date,
    gstin_checksum_valid,
    gstin_state_code,
    words_to_number,
)
from fdp.synthesis.care_rules.models import (
    CareFinding,
    CareResult,
    RuleRecord,
    load_rulebook,
)

_ABS_TOL = Decimal("0.02")    # ₹0.02 rounding tolerance for GST math
_PCT_TOL = Decimal("0.001")   # 0.1% relative tolerance


# ── Helpers ────────────────────────────────────────────────────────────────────

def _na(rule: RuleRecord, basis: str = "data not available") -> CareFinding:
    return CareFinding(
        rule_id=rule.id, theme=rule.theme, feature=rule.feature,
        overall_weightage=rule.overall_weightage,
        result="na", basis=basis,
    )


def _flag(rule: RuleRecord, claimed: str | None = None,
          expected: str | None = None, basis: str | None = None) -> CareFinding:
    return CareFinding(
        rule_id=rule.id, theme=rule.theme, feature=rule.feature,
        overall_weightage=rule.overall_weightage,
        result="flagged", claimed=claimed, expected=expected, basis=basis,
    )


def _pass(rule: RuleRecord) -> CareFinding:
    return CareFinding(
        rule_id=rule.id, theme=rule.theme, feature=rule.feature,
        overall_weightage=rule.overall_weightage, result="passed",
    )


def _dates_ok(*dates: date | None) -> bool:
    return all(d is not None for d in dates)


def _amount_close(a: Decimal | None, b: Decimal | None) -> bool:
    if a is None or b is None:
        return False
    diff = abs(a - b)
    rel = _PCT_TOL * max(abs(a), abs(b), Decimal("1"))
    return diff <= max(_ABS_TOL, rel)


# ── forensic_mapped checkers ───────────────────────────────────────────────────

def _meta_docinfo(module_results: list[dict]) -> dict:
    """Extract PDF docinfo dict from the pdf.metadata_regex module results."""
    for m in module_results:
        if m.get("module") == "pdf.metadata_regex":
            flag = (m.get("evidence") or {}).get("metadata_flag") or {}
            claimed = flag.get("claimed") or {}
            if isinstance(claimed, dict):
                return claimed
            # fallback: docinfo might be in pdf_docinfo on extractedcontent
    return {}


def _meta_producer_flag(module_results: list[dict]) -> dict:
    """Extract the producer/creator metadata_flag dict."""
    for m in module_results:
        if m.get("module") == "pdf.metadata_regex" and \
                m.get("forgery_method", "").lower().startswith("producer"):
            return (m.get("evidence") or {}).get("metadata_flag") or {}
    # fallback: look for any metadata_regex with producer info
    for m in module_results:
        if m.get("module") == "pdf.metadata_regex":
            flag = (m.get("evidence") or {}).get("metadata_flag") or {}
            if "claimed" in flag:
                return flag
    return {}


def _has_neural_sub_score(module_results: list[dict], min_score: float = 0.5,
                           methods: set[str] | None = None) -> bool:
    for m in module_results:
        if not m.get("deterministic") and not m.get("error"):
            if methods and m.get("forgery_method") not in methods:
                continue
            if float(m.get("sub_score", 0.0)) >= min_score:
                return True
    return False


def _check_forensic_mapped(
    rule: RuleRecord,
    module_results: list[dict],
    cross_document: dict,
    pdf_docinfo: dict,
) -> CareFinding:
    cid = rule.checker_id

    # ── Metadata presence checks (rules 1–6, 8) ──────────────────────────
    if cid == "meta_missing_creation_date":
        val = pdf_docinfo.get("CreationDate")
        if not pdf_docinfo:
            return _na(rule)
        return _pass(rule) if val else _flag(
            rule, claimed="absent", expected="present",
            basis="PDF /CreationDate field is missing"
        )

    if cid == "meta_missing_author":
        if not pdf_docinfo:
            return _na(rule)
        val = pdf_docinfo.get("Author") or pdf_docinfo.get("/Author")
        return _pass(rule) if val else _flag(
            rule, claimed="absent", expected="present",
            basis="PDF /Author field is missing"
        )

    if cid == "meta_missing_modification_date":
        if not pdf_docinfo:
            return _na(rule)
        val = pdf_docinfo.get("ModDate") or pdf_docinfo.get("/ModDate")
        return _pass(rule) if val else _flag(
            rule, claimed="absent", expected="present",
            basis="PDF /ModDate field is missing"
        )

    if cid == "meta_missing_title":
        if not pdf_docinfo:
            return _na(rule)
        val = pdf_docinfo.get("Title") or pdf_docinfo.get("/Title")
        return _pass(rule) if val else _flag(
            rule, claimed="absent", expected="present",
            basis="PDF /Title field is missing"
        )

    if cid == "meta_missing_creator":
        if not pdf_docinfo:
            return _na(rule)
        val = pdf_docinfo.get("Creator") or pdf_docinfo.get("/Creator")
        return _pass(rule) if val else _flag(
            rule, claimed="absent", expected="present",
            basis="PDF /Creator field is missing"
        )

    if cid == "meta_missing_producer":
        pflag = _meta_producer_flag(module_results)
        if not pflag:
            return _na(rule)
        claimed = pflag.get("claimed")
        return _pass(rule) if claimed else _flag(
            rule, claimed="absent", expected="present",
            basis="PDF /Producer field is missing"
        )

    if cid == "meta_suspicious_title":
        if not pdf_docinfo:
            return _na(rule)
        title = pdf_docinfo.get("Title") or pdf_docinfo.get("/Title") or ""
        generic = bool(re.search(
            r"\b(?:untitled|document\d*|new\s*document|test|temp|copy)\b",
            title, re.IGNORECASE
        ))
        return _flag(rule, claimed=title, basis="generic/suspicious title text") \
            if generic else _pass(rule)

    # ── Metadata relationship checks (rules 7, 9–11) ─────────────────────
    if cid == "meta_creator_producer_mismatch":
        pflag = _meta_producer_flag(module_results)
        if pflag.get("claimed") is None:
            return _na(rule)
        # BUGFIX (audit discrepancy log #14): the producer check writes
        # `coherent`/`hostile_editor`, never `mismatch`/`fingerprint_mismatch` —
        # this rule could never fire. `coherent is False` is the real signal.
        mismatch = not pflag.get("coherent", True)
        return _flag(rule, basis=pflag.get("observed")
                     or "Creator and Producer fields reference different tools") \
            if mismatch else _pass(rule)

    if cid == "meta_creation_mod_date_mismatch":
        # Read from the METADATA_MANIPULATION module result's observed field
        for m in module_results:
            if m.get("forgery_method", "").lower().startswith("metadata"):
                flag = (m.get("evidence") or {}).get("metadata_flag") or {}
                coherent = flag.get("coherent", True)
                observed = flag.get("observed", "")
                if not coherent:
                    return _flag(rule, basis=observed or "timestamp mismatch")
                return _pass(rule)
        return _na(rule)

    if cid in ("meta_suspicious_creator", "meta_suspicious_producer"):
        pflag = _meta_producer_flag(module_results)
        if not pflag:
            return _na(rule)
        hostile = pflag.get("hostile_editor") or pflag.get("fingerprint_mismatch")
        sub_score = 0.0
        for m in module_results:
            if m.get("module") == "pdf.metadata_regex" and \
                    "producer" in m.get("forgery_method", "").lower():
                sub_score = float(m.get("sub_score", 0.0))
        # Fire if hostile editor detected OR high sub_score from the forensic module
        suspicious = hostile or sub_score >= 0.5
        if pflag.get("claimed") is None:
            return _na(rule)
        return _flag(
            rule, claimed=pflag.get("claimed"),
            basis="hostile editor / suspicious producer fingerprint"
        ) if suspicious else _pass(rule)

    # ── Tampering Analytics (rules 12–16) ─────────────────────────────────
    _TAMPER_METHOD_MAP = {
        "tamper_digital_overlapping": {"Direct text/object editing", "Incremental update attacks"},
        "tamper_font_anomaly": {"Font resource tampering"},
        "tamper_color_anomaly": {"Direct pixel edit + re-save", "Splicing"},
        "tamper_noise_variation": {"Splicing", "Recompression laundering", "Copy-move"},
        "tamper_geometry_variation": {
            "Direct pixel edit + re-save", "Splicing", "Copy-move",
            "Object removal + background cloning",
        },
    }
    if cid in _TAMPER_METHOD_MAP:
        methods = _TAMPER_METHOD_MAP[cid]
        fired = _has_neural_sub_score(module_results, min_score=0.55, methods=methods)
        return _flag(rule, basis=f"forensic detector hit (methods: {', '.join(methods)})") \
            if fired else _pass(rule)

    # ── Duplicates (rule 18) ───────────────────────────────────────────────
    if cid == "duplicates_reuse":
        hits = cross_document.get("reused_image_hits") or []
        real_hits = [h for h in hits if not h.get("stub_generated")]
        return _flag(
            rule, claimed=f"{len(real_hits)} real reuse hit(s)",
            basis="perceptual-hash match across claims corpus"
        ) if real_hits else _pass(rule)

    return _na(rule, "unrecognised forensic_mapped checker_id")


# ── barcode checkers ───────────────────────────────────────────────────────────

# Below this, a visible field's own OCR read is too unreliable to assert a
# hard barcode↔visible mismatch (mirrors text_ocr_crosscheck.py's
# _MIN_OCR_CONFIDENCE = 0.45 for the same "don't convict on garbled OCR"
# reasoning). A mismatch built on a low-confidence read is left indeterminate
# (na) rather than flagged — §10.5 forced-review still catches these via the
# aggregate confidence path; it just doesn't get a hard CARE floor.
_MIN_OCR_CONFIDENCE_FOR_BARCODE = 0.45

_NAME_SIMILARITY_THRESHOLD = 0.82  # fuzzy match tolerance for OCR noise


def _name_similar(a: str, b: str) -> bool:
    an = re.sub(r"\s+", " ", a.strip().lower())
    bn = re.sub(r"\s+", " ", b.strip().lower())
    if not an or not bn:
        return False
    return an == bn or difflib.SequenceMatcher(None, an, bn).ratio() >= _NAME_SIMILARITY_THRESHOLD


def _check_barcode(
    rule: RuleRecord, fields: InsuranceFields, ocr_confidence: float | None = None,
) -> CareFinding:
    """`barcode` scope: rule 17 (structural validity) plus the identity-field
    cross-checks (rule 24 + the barcode-vs-visible extensions below). The
    barcode is self-contained ground truth for an insurance/claim document
    (confirmed against the reference source) — a field the barcode carries
    that disagrees with the same field OCR'd/extracted from the visible
    document is a near-deterministic tamper signal, gated on OCR confidence
    to avoid convicting a garbled scan (see _MIN_OCR_CONFIDENCE_FOR_BARCODE).
    """
    cid = rule.checker_id
    # None (no OCR ran, e.g. native PDF text layer) is NOT low-confidence —
    # mirrors amounts_confidence's documented semantics in content_extract.py.
    low_conf = ocr_confidence is not None and ocr_confidence < _MIN_OCR_CONFIDENCE_FOR_BARCODE

    if cid == "barcode_invalid":
        if fields.barcode_valid is None:
            return _na(rule, "barcode/QR not decoded")
        return _flag(
            rule, claimed="invalid", basis="barcode decoded but structurally invalid"
        ) if not fields.barcode_valid else _pass(rule)

    if cid == "entity_policy_number_qr_match":
        barcode_pno = fields.barcode_policy_number or fields.qr_content
        if barcode_pno is None or fields.policy_number is None:
            return _na(rule, "barcode policy number or visible policy number not available")
        pno = re.sub(r"\s+", "", fields.policy_number).upper()
        qr_clean = re.sub(r"\s+", "", barcode_pno).upper()
        match = pno in qr_clean or qr_clean in pno
        if not match and low_conf:
            return _na(rule, "visible policy number read at low OCR confidence")
        return _pass(rule) if match else _flag(
            rule, claimed=fields.policy_number, expected="matches barcode",
            basis="policy number does not match the barcode-decoded value"
        )

    if cid == "entity_barcode_name_match":
        if fields.barcode_name is None or fields.policyholder_name is None:
            return _na(rule, "barcode name or visible policyholder name not available")
        match = _name_similar(fields.barcode_name, fields.policyholder_name)
        if not match and low_conf:
            return _na(rule, "visible policyholder name read at low OCR confidence")
        return _pass(rule) if match else _flag(
            rule, expected="matches barcode",
            basis="policyholder name does not match the barcode-decoded value",
        )

    if cid == "entity_barcode_dob_match":
        if fields.barcode_dob is None or fields.policyholder_dob is None:
            return _na(rule, "barcode DOB or visible policyholder DOB not available")
        match = fields.barcode_dob == fields.policyholder_dob
        if not match and low_conf:
            return _na(rule, "visible date of birth read at low OCR confidence")
        return _pass(rule) if match else _flag(
            rule, expected="matches barcode",
            basis="policyholder date of birth does not match the barcode-decoded value",
        )

    if cid == "entity_barcode_amount_match":
        visible = fields.total_premium or fields.sum_insured
        if fields.barcode_amount is None or visible is None:
            return _na(rule, "barcode amount or visible amount not available")
        match = _amount_close(fields.barcode_amount, visible)
        if not match and low_conf:
            return _na(rule, "visible amount read at low OCR confidence")
        return _pass(rule) if match else _flag(
            rule, claimed=str(visible), expected=str(fields.barcode_amount),
            basis="document amount does not match the barcode-decoded value",
        )

    return _na(rule, "unrecognised barcode checker_id")


# ── intra_doc checkers ─────────────────────────────────────────────────────────

def _check_intra_doc(rule: RuleRecord, fields: InsuranceFields) -> CareFinding:  # noqa: C901
    cid = rule.checker_id

    # ── Date ordering ──────────────────────────────────────────────────────
    if cid == "entity_proposal_date_lte_start":
        if not _dates_ok(fields.proposal_date, fields.policy_start_date):
            return _na(rule)
        ok = fields.proposal_date <= fields.policy_start_date
        return _pass(rule) if ok else _flag(
            rule, claimed=str(fields.proposal_date),
            expected=f"≤ {fields.policy_start_date}",
            basis="Proposal date is after Policy Start date",
        )

    if cid == "entity_receipt_date_pd_minus15":
        if not _dates_ok(fields.receipt_date, fields.proposal_date):
            return _na(rule)
        earliest = fields.proposal_date - timedelta(days=15)
        ok = fields.receipt_date >= earliest
        return _pass(rule) if ok else _flag(
            rule, claimed=str(fields.receipt_date),
            expected=f"≥ {earliest} (ProposalDate − 15 days)",
            basis="Receipt date is more than 15 days before Proposal date",
        )

    if cid == "entity_cover_end_valid_duration":
        if not _dates_ok(fields.policy_start_date, fields.cover_end_date):
            return _na(rule)
        ok = fields.cover_end_date > fields.policy_start_date
        return _pass(rule) if ok else _flag(
            rule, claimed=str(fields.cover_end_date),
            expected=f"> {fields.policy_start_date}",
            basis="Cover End date is not after Cover Start date",
        )

    if cid == "entity_cover_end_not_more_5yr":
        if not _dates_ok(fields.policy_start_date, fields.cover_end_date):
            return _na(rule)
        max_end = date(
            fields.policy_start_date.year + 5,
            fields.policy_start_date.month,
            fields.policy_start_date.day,
        )
        ok = fields.cover_end_date <= max_end
        return _pass(rule) if ok else _flag(
            rule, claimed=str(fields.cover_end_date),
            expected=f"≤ {max_end}",
            basis="Cover End date exceeds 5 years from Cover Start",
        )

    if cid == "entity_invoice_date_gte_proposal":
        if not _dates_ok(fields.invoice_date, fields.proposal_date):
            return _na(rule)
        ok = fields.invoice_date >= fields.proposal_date
        return _pass(rule) if ok else _flag(
            rule, claimed=str(fields.invoice_date),
            expected=f"≥ {fields.proposal_date}",
            basis="Invoice date is before Proposal date",
        )

    if cid == "entity_insured_dob_lte_proposal":
        # Policyholder's DOB must be before the proposal date
        dob = fields.policyholder_dob
        if not _dates_ok(dob, fields.proposal_date):
            return _na(rule)
        ok = dob <= fields.proposal_date
        return _pass(rule) if ok else _flag(
            rule, claimed=str(dob),
            expected=f"≤ {fields.proposal_date}",
            basis="Insured person DOB is after Proposal date",
        )

    if cid == "entity_policyholder_dob_18yr":
        dob = fields.policyholder_dob
        if not _dates_ok(dob, fields.policy_start_date):
            return _na(rule)
        eighteen = date(dob.year + 18, dob.month, dob.day)
        ok = eighteen <= fields.policy_start_date
        return _pass(rule) if ok else _flag(
            rule, claimed=str(dob),
            expected="policyholder must be ≥ 18 years at Cover Start",
            basis="Policyholder DOB is less than 18 years before Cover Start",
        )

    if cid == "entity_age_from_dob":
        # Compare stated age (from insured_persons) with calculated age from DOB
        ref_date = fields.proposal_date or date.today()
        mismatch = False
        for p in fields.insured_persons:
            if p.dob and p.age is not None:
                calculated = (ref_date - p.dob).days // 365
                if abs(calculated - p.age) > 1:
                    mismatch = True
                    break
        if not fields.insured_persons or all(
            p.dob is None or p.age is None for p in fields.insured_persons
        ):
            return _na(rule)
        return _flag(
            rule, basis="Stated age does not match calculated age from DOB"
        ) if mismatch else _pass(rule)

    if cid == "entity_insured_age_25_for_son_daughter":
        flagged = False
        for p in fields.insured_persons:
            if p.relation in ("Son", "Daughter"):
                ref = fields.proposal_date or date.today()
                age = (p.age or
                       ((ref - p.dob).days // 365 if p.dob else None))
                if age is not None and age < 25:
                    flagged = True
                    break
        son_daughter = [p for p in fields.insured_persons
                        if p.relation in ("Son", "Daughter")]
        if not son_daughter:
            return _na(rule, "no Son/Daughter insured person found")
        if all(p.age is None and p.dob is None for p in son_daughter):
            return _na(rule)
        return _flag(
            rule, basis="Son/Daughter insured person is under 25 years"
        ) if flagged else _pass(rule)

    # ── Metadata date vs policy dates (rules 34, 35, 63) ──────────────────
    if cid == "entity_metadata_creation_lte_policy_start":
        if not _dates_ok(fields.pdf_creation_date, fields.policy_start_date):
            return _na(rule)
        ok = fields.pdf_creation_date <= fields.policy_start_date
        return _pass(rule) if ok else _flag(
            rule, claimed=str(fields.pdf_creation_date),
            expected=f"≤ {fields.policy_start_date}",
            basis="PDF creation date is after policy start date",
        )

    if cid == "entity_metadata_modified_lte_policy_start":
        if not _dates_ok(fields.pdf_modification_date, fields.policy_start_date):
            return _na(rule)
        ok = fields.pdf_modification_date <= fields.policy_start_date
        return _pass(rule) if ok else _flag(
            rule, claimed=str(fields.pdf_modification_date),
            expected=f"≤ {fields.policy_start_date}",
            basis="PDF modification date is after policy start date",
        )

    if cid == "entity_creation_lte_last_modified":
        cd, md = fields.pdf_creation_date, fields.pdf_modification_date
        if not _dates_ok(cd, md):
            return _na(rule)
        ok = cd <= md
        return _pass(rule) if ok else _flag(
            rule, claimed=str(cd), expected=f"≤ {md}",
            basis="PDF creation date is after last modified date",
        )

    # ── Gender / salutation / relation coherence ───────────────────────────
    _SAL_MALE = {"mr", "master"}
    _SAL_FEMALE = {"mrs", "ms", "miss"}

    def _sal_gender_mismatch(persons: list) -> bool:
        for p in persons:
            if p.salutation and p.gender:
                sl = p.salutation.lower().rstrip(".")
                if sl in _SAL_MALE and p.gender == "Female":
                    return True
                if sl in _SAL_FEMALE and p.gender == "Male":
                    return True
        return False

    if cid == "entity_salutation_mr_male":
        if not fields.insured_persons:
            return _na(rule)
        for p in fields.insured_persons:
            if p.salutation and p.salutation.lower().startswith("mr") and \
                    p.gender == "Female":
                return _flag(
                    rule, claimed=f"Mr {p.name}", expected="gender=Male",
                    basis="Salutation 'Mr' used with Female gender",
                )
        return _pass(rule)

    if cid == "entity_salutation_female_title":
        if not fields.insured_persons:
            return _na(rule)
        for p in fields.insured_persons:
            sal = (p.salutation or "").lower().rstrip(".")
            if sal in _SAL_FEMALE and p.gender == "Male":
                return _flag(
                    rule, claimed=f"{p.salutation} {p.name}", expected="gender=Female",
                    basis=f"Female salutation '{p.salutation}' used with Male gender",
                )
        return _pass(rule)

    if cid == "entity_relation_husband_male":
        for p in fields.insured_persons:
            if p.relation == "Husband" and p.gender == "Female":
                return _flag(
                    rule, claimed=f"Husband={p.name}",
                    expected="gender=Male",
                    basis="Relation 'Husband' used with Female gender",
                )
        return _pass(rule) if fields.insured_persons else _na(rule)

    if cid == "entity_relation_wife_female":
        for p in fields.insured_persons:
            if p.relation == "Wife" and p.gender == "Male":
                return _flag(
                    rule, claimed=f"Wife={p.name}",
                    expected="gender=Female",
                    basis="Relation 'Wife' used with Male gender",
                )
        return _pass(rule) if fields.insured_persons else _na(rule)

    if cid == "entity_relation_son_daughter_gender":
        for p in fields.insured_persons:
            if p.relation == "Son" and p.gender == "Female":
                return _flag(rule, basis="Relation 'Son' used with Female gender")
            if p.relation == "Daughter" and p.gender == "Male":
                return _flag(rule, basis="Relation 'Daughter' used with Male gender")
        son_daughter = [p for p in fields.insured_persons
                        if p.relation in ("Son", "Daughter")]
        return _pass(rule) if son_daughter else _na(rule)

    if cid == "entity_relation_father_mother_gender":
        for p in fields.insured_persons:
            if p.relation == "Father" and p.gender == "Female":
                return _flag(rule, basis="Relation 'Father' used with Female gender")
            if p.relation == "Mother" and p.gender == "Male":
                return _flag(rule, basis="Relation 'Mother' used with Male gender")
        fm = [p for p in fields.insured_persons if p.relation in ("Father", "Mother")]
        return _pass(rule) if fm else _na(rule)

    if cid == "entity_gender_salutation_relation_consistency":
        if not fields.insured_persons:
            return _na(rule)
        mismatch = _sal_gender_mismatch(fields.insured_persons)
        return _flag(
            rule, basis="Gender/salutation/relation incoherence across insured persons"
        ) if mismatch else _pass(rule)

    if cid == "entity_salutation_master_boy":
        # "Master" = Mr for unmarried boy under 18
        for p in fields.insured_persons:
            if (p.salutation or "").lower().rstrip(".") == "master":
                if p.gender == "Female":
                    return _flag(
                        rule, claimed=f"Master {p.name}",
                        basis="'Master' salutation used with Female gender"
                    )
        return _pass(rule)

    if cid == "entity_gender_salutation_fields_required":
        missing = []
        for p in fields.insured_persons:
            if not p.gender:
                missing.append(f"{p.name or '?'}: missing gender")
            if not p.salutation:
                missing.append(f"{p.name or '?'}: missing salutation")
        if not fields.insured_persons:
            return _na(rule)
        return _flag(
            rule, claimed="; ".join(missing),
            basis="Gender or salutation fields absent for one or more insured persons"
        ) if missing else _pass(rule)

    # ── GST arithmetic (rules 39, 40, 41, 46) ─────────────────────────────
    if cid == "entity_basic_plus_gst_equals_total":
        bp = fields.basic_premium
        total = fields.total_premium
        if bp is None or total is None:
            return _na(rule)
        gst = (fields.cgst or Decimal(0)) + (fields.sgst or Decimal(0)) + \
              (fields.igst or Decimal(0))
        if gst == 0 and fields.cgst is None and fields.sgst is None and \
                fields.igst is None:
            return _na(rule, "GST fields not found")
        expected_total = bp + gst
        ok = _amount_close(expected_total, total)
        return _pass(rule) if ok else _flag(
            rule, claimed=str(total),
            expected=str(expected_total),
            basis=f"Basic({bp}) + GST({gst}) ≠ Total({total})",
        )

    if cid == "entity_cgst_equals_sgst":
        if fields.cgst is None or fields.sgst is None:
            return _na(rule)
        ok = _amount_close(fields.cgst, fields.sgst)
        return _pass(rule) if ok else _flag(
            rule, claimed=f"CGST={fields.cgst}, SGST={fields.sgst}",
            expected="CGST = SGST",
            basis="Central GST and State GST must be identical values",
        )

    if cid == "entity_igst_zero_when_cgst_sgst":
        # If CGST and SGST are present and non-zero, IGST should be zero/absent
        if fields.cgst is None and fields.sgst is None:
            return _na(rule)
        has_cgst_sgst = (fields.cgst or Decimal(0)) > 0 or \
                        (fields.sgst or Decimal(0)) > 0
        igst_nonzero = fields.igst is not None and fields.igst > 0
        if has_cgst_sgst and igst_nonzero:
            return _flag(
                rule, claimed=f"IGST={fields.igst}",
                expected="IGST=0 when CGST/SGST are present",
                basis="IGST should not appear alongside CGST+SGST",
            )
        return _pass(rule)

    if cid == "entity_cgst_sgst_sum_equals_premium_diff":
        if fields.basic_premium is None or fields.total_premium is None:
            return _na(rule)
        if fields.cgst is None or fields.sgst is None:
            return _na(rule)
        diff = fields.total_premium - fields.basic_premium
        gst_sum = fields.cgst + fields.sgst
        ok = _amount_close(diff, gst_sum)
        return _pass(rule) if ok else _flag(
            rule, claimed=str(gst_sum),
            expected=str(diff),
            basis=f"CGST({fields.cgst})+SGST({fields.sgst}) ≠ TotalPremium−BasicPremium({diff})",
        )

    # ── GSTIN (rule 42) ────────────────────────────────────────────────────
    if cid == "entity_gstin_state_code":
        if not fields.gstin:
            return _na(rule)
        code = gstin_state_code(fields.gstin)
        if code not in _GSTIN_STATE_CODES:
            return _flag(
                rule, claimed=fields.gstin, expected="valid 2-digit state code prefix",
                basis=f"GSTIN state code '{code}' is not a recognised Indian state code",
            )
        if not gstin_checksum_valid(fields.gstin):
            return _flag(
                rule, claimed=fields.gstin,
                basis="GSTIN check-digit validation failed",
            )
        return _pass(rule)

    # ── HSN code (rule 49) ─────────────────────────────────────────────────
    if cid == "entity_hsn_997133":
        if not fields.hsn_code:
            return _na(rule)
        ok = fields.hsn_code.strip() == "997133"
        return _pass(rule) if ok else _flag(
            rule, claimed=fields.hsn_code, expected="997133",
            basis="Insurance services HSN code must be 997133",
        )

    # ── Words vs figures (rules 25, 38, 58) ───────────────────────────────
    if cid == "entity_sum_insured_words_numerals":
        fig = fields.sum_insured
        words_num = fields.sum_insured_words_as_number
        if fig is None or words_num is None:
            return _na(rule)
        ok = _amount_close(fig, words_num)
        return _pass(rule) if ok else _flag(
            rule, claimed=f"figures={fig}", expected=f"words={words_num}",
            basis="Sum Insured in words does not match the numeric figure",
        )

    if cid == "entity_premium_words_figures":
        fig = fields.total_premium or fields.basic_premium
        words_num = fields.premium_words_as_number
        if fig is None or words_num is None:
            return _na(rule)
        ok = _amount_close(fig, words_num)
        return _pass(rule) if ok else _flag(
            rule, claimed=f"figures={fig}", expected=f"words={words_num}",
            basis="Premium amount in words does not match figures",
        )

    if cid == "entity_premium_words_ends_only":
        if not fields.premium_in_words:
            return _na(rule)
        ok = bool(re.search(r"\bonly\.?\s*$", fields.premium_in_words, re.IGNORECASE))
        return _pass(rule) if ok else _flag(
            rule, claimed=fields.premium_in_words,
            expected="... Only",
            basis="Premium in words should end with 'Only'",
        )

    # ── Sum insured shape (rules 50, 56) ───────────────────────────────────
    if cid == "entity_cumulative_bonus_50pct":
        si = fields.sum_insured
        cb = fields.cumulative_bonus
        if si is None or cb is None:
            return _na(rule)
        limit = si * Decimal("0.50")
        ok = cb <= limit
        return _pass(rule) if ok else _flag(
            rule, claimed=str(cb), expected=f"≤ 50% of Sum Insured ({limit})",
            basis="Cumulative bonus exceeds 50% of base Sum Insured",
        )

    if cid == "entity_sum_insured_multiple":
        if fields.sum_insured is None:
            return _na(rule)
        si_int = int(fields.sum_insured)
        ok = si_int % 500 == 0 or si_int % 1000 == 0
        return _pass(rule) if ok else _flag(
            rule, claimed=str(fields.sum_insured),
            expected="multiple of 500 or 1000",
            basis="Sum Insured is not a multiple of 500 or 1000",
        )

    # ── Nominee (rule 37) ──────────────────────────────────────────────────
    if cid == "entity_nominee_under18_appointee":
        if fields.nominee_age is None:
            return _na(rule)
        if fields.nominee_age < 18:
            if fields.appointee_details_present is False:
                return _flag(
                    rule, claimed=f"nominee age={fields.nominee_age}",
                    expected="appointee details present for minor nominee",
                    basis="Nominee is under 18 but appointee details are absent",
                )
        return _pass(rule)

    # ── Presence checks ────────────────────────────────────────────────────
    if cid == "entity_stamp_duty_present":
        if fields.stamp_duty_present is None:
            return _na(rule)
        return _pass(rule) if fields.stamp_duty_present else _flag(
            rule, basis="Stamp duty paid details not found in document"
        )

    if cid == "entity_agent_contact_present":
        if fields.agent_contact_present is None:
            return _na(rule)
        return _pass(rule) if fields.agent_contact_present else _flag(
            rule, basis="Agent contact details not found in document"
        )

    if cid == "entity_self_once_insured":
        self_persons = [p for p in fields.insured_persons if p.relation == "Self"]
        if not fields.insured_persons:
            return _na(rule)
        return _flag(
            rule, claimed=f"{len(self_persons)} 'Self' entries",
            expected="exactly one",
            basis="More than one insured person listed as 'Self'",
        ) if len(self_persons) > 1 else _pass(rule)

    # ── Premium frequency / instalment (rules 53, 54) ─────────────────────
    if cid == "entity_annual_freq_instalment_zero":
        freq = (fields.premium_frequency or "").lower()
        if not freq:
            return _na(rule)
        if "annual" in freq and fields.instalment_option:
            return _flag(
                rule,
                basis="Annual frequency selected but instalment option is also active",
            )
        return _pass(rule)

    if cid == "entity_instalment_excludes_annual":
        freq = (fields.premium_frequency or "").lower()
        if fields.instalment_option is None:
            return _na(rule)
        if fields.instalment_option and "annual" in freq:
            return _flag(
                rule, claimed=freq,
                basis="Instalment option selected but frequency is Annual",
            )
        return _pass(rule)

    # ── Payment mode (rule 57) ─────────────────────────────────────────────
    if cid == "entity_payment_mode_no_cheque_draft":
        pm = (fields.payment_mode or "").lower()
        if not pm:
            return _na(rule)
        disallowed = {"cheque", "draft"}
        if any(d in pm for d in disallowed):
            return _flag(
                rule, claimed=fields.payment_mode,
                expected="Card / Netbanking only",
                basis="Payment mode Cheque/Draft is not permitted",
            )
        return _pass(rule)

    # ── Unknown / placeholder ──────────────────────────────────────────────
    if cid == "entity_unknown_51":
        return _na(rule, "rule text unknown — see rulebook.yaml id=51")

    return _na(rule, f"no checker implemented for '{cid}'")


# ── needs_reference checkers ───────────────────────────────────────────────────

def _check_needs_reference(
    rule: RuleRecord,
    fields: InsuranceFields,
    reference_record: dict,
) -> CareFinding:
    cid = rule.checker_id

    if cid == "entity_customer_id_name":
        ref_name = reference_record.get("customer_name")
        ref_id = reference_record.get("customer_id")
        doc_name = fields.policyholder_name
        if not ref_name or not doc_name:
            return _na(rule)
        ok = re.sub(r"\s+", " ", ref_name.lower().strip()) == \
             re.sub(r"\s+", " ", doc_name.lower().strip())
        return _pass(rule) if ok else _flag(
            rule, claimed=doc_name, expected=ref_name,
            basis="Customer name on document does not match master record",
        )

    if cid == "entity_cash_collection_date_policy_issue":
        ref_issue = reference_record.get("policy_issue_date")
        if not ref_issue or not fields.receipt_date:
            return _na(rule)
        issue_date = (ref_issue if isinstance(ref_issue, date)
                      else _parse_date(str(ref_issue)))
        if not issue_date:
            return _na(rule)
        ok = fields.receipt_date == issue_date
        return _pass(rule) if ok else _flag(
            rule, claimed=str(fields.receipt_date),
            expected=str(issue_date),
            basis="Cash payment collection date does not match policy issue date",
        )

    if cid == "entity_sum_insured_benefit_table":
        allowed = reference_record.get("allowed_sum_insured_values")
        if not allowed or fields.sum_insured is None:
            return _na(rule)
        si_int = int(fields.sum_insured)
        ok = si_int in [int(v) for v in allowed]
        return _pass(rule) if ok else _flag(
            rule, claimed=str(fields.sum_insured),
            expected="value from benefit table",
            basis="Sum Insured is not in the permitted benefit table",
        )

    if cid == "entity_office_city_reference":
        ref_city = reference_record.get("office_city")
        if not ref_city or not fields.office_city:
            return _na(rule)
        ok = ref_city.lower().strip() == fields.office_city.lower().strip()
        return _pass(rule) if ok else _flag(
            rule, claimed=fields.office_city, expected=ref_city,
            basis="Office city on document does not match reference",
        )

    return _na(rule, "reference_record provided but no checker for this rule")


# ── Main entry point ───────────────────────────────────────────────────────────

def evaluate(
    fields: InsuranceFields,
    module_results: list[dict],
    cross_document: dict | None,
    pdf_docinfo: dict | None,
    reference_record: dict | None,
    kie_engine: str = "none",
    ocr_confidence: float | None = None,
) -> CareResult:
    """Run all enabled CARE rules and return a CareResult.

    fields           — InsuranceFields extracted from the document.
    module_results   — flat list of ModuleResult dicts from all pipelines.
    cross_document   — synthesis §10.1 cross-doc dict (reused_image_hits).
    pdf_docinfo      — raw PDF docinfo dict (CreationDate, Author, etc.);
                       None for image documents.
    reference_record — optional external policy master record dict;
                       rules scoped needs_reference are N/A without it.
    kie_engine       — name of the KIE engine used (for audit).
    ocr_confidence   — document-level min numeric-token OCR confidence
                       (ExtractedContent.amounts_confidence, min'd across
                       pages); None on the native-PDF-text-layer path where
                       no OCR ran. Gates the barcode↔visible mismatch
                       checkers (see _check_barcode) so a garbled scan is
                       routed to review instead of a hard floor.
    """
    rulebook = load_rulebook()
    cross_doc = cross_document or {}
    docinfo = pdf_docinfo or {}

    findings: list[CareFinding] = []
    score = 0.0
    critical_violations: list[str] = []

    for rule in rulebook.rules:
        if not rule.enabled:
            findings.append(_na(rule, "rule disabled"))
            continue

        scope = rule.scope
        try:
            if scope == "forensic_mapped":
                finding = _check_forensic_mapped(rule, module_results, cross_doc, docinfo)
            elif scope == "barcode":
                finding = _check_barcode(rule, fields, ocr_confidence)
            elif scope == "intra_doc":
                finding = _check_intra_doc(rule, fields)
            elif scope == "needs_reference":
                if reference_record is not None:
                    finding = _check_needs_reference(rule, fields, reference_record)
                else:
                    finding = _na(rule, "reference_record not provided")
            else:
                finding = _na(rule, f"unknown scope '{scope}'")
        except Exception as exc:  # noqa: BLE001 — one buggy checker must not
            # kill the other 62 rules; but a crash is a bug, not missing data,
            # so it surfaces as "error", never a silent na/pass.
            finding = CareFinding(
                rule_id=rule.id, theme=rule.theme, feature=rule.feature,
                overall_weightage=rule.overall_weightage,
                result="error",
                basis=f"checker crashed: {type(exc).__name__}: {exc}",
            )

        findings.append(finding)
        if finding.result == "flagged":
            score += rule.overall_weightage
            if rule.is_critical:
                critical_violations.append(rule.checker_id)

    bands = rulebook.bands
    if score <= bands.get("low_max", 30.0):
        category = "Low"
    elif score <= bands.get("medium_max", 60.0):
        category = "Medium"
    else:
        category = "High"

    flagged = sum(1 for f in findings if f.result == "flagged")
    na = sum(1 for f in findings if f.result == "na")
    errored = sum(1 for f in findings if f.result == "error")

    return CareResult(
        score=round(score, 4),
        category=category,
        findings=findings,
        critical_violations=critical_violations,
        kie_engine=kie_engine,
        reference_used=reference_record is not None,
        rules_run=len(rulebook.rules),
        rules_flagged=flagged,
        rules_na=na,
        rules_errored=errored,
        degraded=errored > 0,
    )


__all__ = ["evaluate"]
