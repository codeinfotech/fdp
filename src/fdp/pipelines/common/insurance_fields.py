"""
Insurance-specific key-information extraction (KIE).

Builds an InsuranceFields snapshot from an ExtractedContent (raw_text + rows).
Uses label-anchored regex patterns to pull named fields from the document text.
All patterns are heuristic — missing data → None (never raises, never guesses).

KIE engine seam: the default is RegexKieEngine (deterministic, CPU, no extra
deps). Docling and VLM adapters can be swapped in by setting FDP_KIE_ENGINE:
  regex   (default)
  docling (requires `pip install fdp[kie]`)
  vlm     (stub — wires the Qwen2.5-VL seam for future use; Apache-2.0)
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

# ── GSTIN helpers ──────────────────────────────────────────────────────────────

# GSTIN = 2-digit state code + 10-char PAN + 1-digit entity + 1 'Z' + 1 check
_GSTIN_RE = re.compile(r"\b(\d{2}[A-Z]{5}\d{4}[A-Z][A-Z\d]Z[A-Z\d])\b")

# State code → state name mapping (India, as of 2024)
_GSTIN_STATE_CODES: dict[str, str] = {
    "01": "Jammu & Kashmir", "02": "Himachal Pradesh", "03": "Punjab",
    "04": "Chandigarh", "05": "Uttarakhand", "06": "Haryana",
    "07": "Delhi", "08": "Rajasthan", "09": "Uttar Pradesh",
    "10": "Bihar", "11": "Sikkim", "12": "Arunachal Pradesh",
    "13": "Nagaland", "14": "Manipur", "15": "Mizoram",
    "16": "Tripura", "17": "Meghalaya", "18": "Assam",
    "19": "West Bengal", "20": "Jharkhand", "21": "Odisha",
    "22": "Chhattisgarh", "23": "Madhya Pradesh", "24": "Gujarat",
    "25": "Daman & Diu", "26": "Dadra & Nagar Haveli",
    "27": "Maharashtra", "28": "Andhra Pradesh", "29": "Karnataka",
    "30": "Goa", "31": "Lakshadweep", "32": "Kerala",
    "33": "Tamil Nadu", "34": "Puducherry", "35": "Andaman & Nicobar",
    "36": "Telangana", "37": "Andhra Pradesh (New)",
    "38": "Ladakh", "97": "Other Territory", "99": "Centre",
}


def gstin_state_code(gstin: str) -> str | None:
    """Return the 2-char state code from a GSTIN string, or None."""
    if len(gstin) >= 2:
        return gstin[:2]
    return None


def gstin_checksum_valid(gstin: str) -> bool:
    """Validate the GSTIN check digit (same algorithm as PAN/GSTIN spec)."""
    if not _GSTIN_RE.fullmatch(gstin.strip()):
        return False
    chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    total = 0
    for i, c in enumerate(gstin[:-1]):
        val = chars.index(c) if c in chars else 0
        factor = 2 if i % 2 else 1
        product = val * factor
        total += (product // 36) + (product % 36)
    expected = (36 - (total % 36)) % 36
    return chars[expected] == gstin[-1]


# ── Date helpers ───────────────────────────────────────────────────────────────

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

_DATE_PATTERNS = [
    re.compile(r"\b(\d{1,2})[/\-\.](\d{1,2})[/\-\.](\d{4})\b"),
    re.compile(r"\b(\d{4})[/\-\.](\d{1,2})[/\-\.](\d{1,2})\b"),
    re.compile(
        r"\b(\d{1,2})\s*(?:st|nd|rd|th)?\s+"
        r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[,\s]*(\d{4})\b",
        re.IGNORECASE,
    ),
]


def _parse_date(text: str) -> date | None:
    if not text:
        return None
    s = text.strip()
    for p in _DATE_PATTERNS:
        m = p.search(s)
        if not m:
            continue
        g = m.groups()
        try:
            if g[0].isdigit() and g[1].isdigit() and g[2].isdigit():
                a, b, c = int(g[0]), int(g[1]), int(g[2])
                if c > 1900:  # DD/MM/YYYY
                    return date(c, b, a)
                else:  # YYYY/MM/DD
                    return date(a, b, c)
            else:
                # "15 Jan 2024"
                d, month_s, y = int(g[0]), g[1].lower()[:3], int(g[2])
                m_num = _MONTHS.get(month_s)
                if m_num:
                    return date(y, m_num, d)
        except (ValueError, TypeError):
            continue
    return None


def _parse_decimal(text: str) -> Decimal | None:
    if not text:
        return None
    # Strip currency symbols/prefixes: ₹ $ € £ and "Rs." / "Rs" / "INR"
    s = re.sub(r"(?:Rs\.?|INR)", "", text.strip(), flags=re.IGNORECASE)
    s = re.sub(r"[₹$€£,\s]", "", s)
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


# ── Words-to-number (Indian lakh/crore aware) ─────────────────────────────────

_WORD_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    "hundred": 100, "thousand": 1_000, "lakh": 100_000, "lakhs": 100_000,
    "crore": 10_000_000, "crores": 10_000_000,
}


def words_to_number(text: str) -> Decimal | None:
    """Convert an Indian-English amount string to Decimal.
    E.g. "Five Lakh Fifty Thousand Only" → 550000
    Returns None when parsing fails or the input contains non-numeric words."""
    tokens = re.sub(r"[^a-z\s]", "", text.lower()).split()
    tokens = [t for t in tokens if t not in ("and", "only", "rupees", "paise", "rs")]
    if not tokens:
        return None
    total = Decimal(0)
    current = Decimal(0)
    for tok in tokens:
        v = _WORD_UNITS.get(tok)
        if v is None:
            return None  # unknown token → can't parse
        v = Decimal(v)
        if v == 100:
            current *= v
        elif v in (1_000, 100_000, 10_000_000):
            current += total if current == 0 else 0
            current *= v if current else v
            total += current
            current = Decimal(0)
        else:
            current += v
    return total + current if total + current > 0 else None


# ── InsuranceFields model ──────────────────────────────────────────────────────

class InsuredPerson(BaseModel):
    name: str | None = None
    relation: str | None = None    # Self / Spouse / Son / Daughter / Father / Mother
    gender: str | None = None      # Male / Female
    salutation: str | None = None  # Mr / Mrs / Ms / Miss / Master / Dr
    dob: date | None = None
    age: int | None = None


class InsuranceFields(BaseModel):
    # ── Dates ──────────────────────────────────────────────────────────────
    proposal_date: date | None = None
    policy_start_date: date | None = None      # Cover Start / Commencement Date
    cover_end_date: date | None = None
    receipt_date: date | None = None
    invoice_date: date | None = None
    pdf_creation_date: date | None = None      # from PDF metadata (via docinfo)
    pdf_modification_date: date | None = None

    # ── Policyholder / insured ─────────────────────────────────────────────
    policyholder_name: str | None = None
    policyholder_dob: date | None = None
    policyholder_gender: str | None = None
    policyholder_salutation: str | None = None
    insured_persons: list[InsuredPerson] = Field(default_factory=list)

    # ── Nominee ────────────────────────────────────────────────────────────
    nominee_name: str | None = None
    nominee_age: int | None = None
    appointee_details_present: bool | None = None

    # ── Premium & GST ──────────────────────────────────────────────────────
    basic_premium: Decimal | None = None
    cgst: Decimal | None = None
    sgst: Decimal | None = None
    igst: Decimal | None = None
    total_premium: Decimal | None = None
    premium_in_words: str | None = None
    premium_words_as_number: Decimal | None = None  # parsed from premium_in_words

    # ── Sum insured ────────────────────────────────────────────────────────
    sum_insured: Decimal | None = None
    sum_insured_in_words: str | None = None
    sum_insured_words_as_number: Decimal | None = None
    cumulative_bonus: Decimal | None = None

    # ── Identifiers ────────────────────────────────────────────────────────
    policy_number: str | None = None
    gstin: str | None = None
    hsn_code: str | None = None
    payment_mode: str | None = None    # Card / Netbanking / Cheque / Draft / Cash

    # ── Barcode ────────────────────────────────────────────────────────────
    # qr_content is PII-redacted to the policy-number-like token only (never
    # the full decoded payload — see barcode_decode.py); the other parsed
    # fields below are the same PII class already stored on this model
    # (policyholder_name, policyholder_dob, ...), so storing them here is
    # consistent with the existing posture.
    qr_content: str | None = None      # decoded barcode's policy-number token
    barcode_valid: bool | None = None  # None = not decoded; False = decoded
                                        # but structurally invalid (unparsable)
    barcode_name: str | None = None
    barcode_dob: date | None = None
    barcode_policy_number: str | None = None
    barcode_amount: Decimal | None = None
    barcode_gender: str | None = None

    # ── Misc ───────────────────────────────────────────────────────────────
    premium_frequency: str | None = None    # Annual / Monthly / Quarterly / Half-Yearly
    instalment_option: bool | None = None   # True if instalment option selected
    stamp_duty_present: bool | None = None
    agent_contact_present: bool | None = None
    office_city: str | None = None

    # ── PDF docinfo (when available, populated from extraction layer) ───────
    pdf_docinfo: dict = Field(default_factory=dict)


# ── Extraction patterns ────────────────────────────────────────────────────────

# Label-anchored: look for a keyword then capture the value that follows.
_F_SEP = r"(?:\s*[:\-]\s*|\s+)"   # flexible separator: " : ", ": ", " - ", or whitespace
_F_DATE = _F_SEP + r"(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{4}|\d{4}[/\-\.]\d{1,2}[/\-\.]\d{1,2}|\d{1,2}\s+\w{3,9}\s+\d{4})"
# Currency prefix: ₹ / $ / € / £ / Rs. / Rs / INR (all optional, stripped by _parse_decimal)
_F_CURR = r"(?:Rs\.?\s*|INR\s*|[₹$€£]\s*)?"
_F_AMOUNT = _F_SEP + r"(" + _F_CURR + r"[\d,]+(?:\.\d{1,2})?)"
_F_WORDS = _F_SEP + r"([\w\s]+?)(?:\s*only\.?|$|\n)"

_PATTERNS: dict[str, tuple[str, str]] = {
    "proposal_date": (
        r"(?:Proposal\s*Date|Date\s*of\s*Proposal)" + _F_DATE, "date"),
    "policy_start_date": (
        r"(?:Policy\s*Start\s*Date|Cover\s*Start\s*Date|"
        r"Commencement\s*Date|Risk\s*Commencement)" + _F_DATE, "date"),
    "cover_end_date": (
        r"(?:Cover\s*End\s*Date|Policy\s*End\s*Date|Expiry\s*Date)" + _F_DATE, "date"),
    "receipt_date": (
        r"(?:Receipt\s*Date|Payment\s*Date|Date\s*of\s*Receipt)" + _F_DATE, "date"),
    "invoice_date": (
        r"(?:Invoice\s*Date|Tax\s*Invoice\s*Date|Date\s*of\s*Invoice)" + _F_DATE, "date"),
    "policy_number": (
        r"(?:Policy\s*No\.?|Policy\s*Number|Policy\s*#)\s*[:\-]?\s*([A-Z0-9\-/]+)", "text"),
    "basic_premium": (
        r"(?:Basic\s*Premium|Base\s*Premium)" + _F_AMOUNT, "decimal"),
    "cgst": (r"(?:CGST|Central\s*GST)(?:\s*@\s*[\d.]+%\s*)?" + _F_AMOUNT, "decimal"),
    "sgst": (r"(?:SGST|State\s*GST)(?:\s*@\s*[\d.]+%\s*)?" + _F_AMOUNT, "decimal"),
    "igst": (r"(?:IGST|Integrated\s*GST)(?:\s*@\s*[\d.]+%\s*)?" + _F_AMOUNT, "decimal"),
    "total_premium": (
        r"(?:Total\s*Premium|Net\s*Premium|Gross\s*Premium)" + _F_AMOUNT, "decimal"),
    "sum_insured": (
        r"(?:Sum\s*Insured|Sum\s*Assured|Coverage\s*Amount)" + _F_AMOUNT, "decimal"),
    "premium_in_words": (
        r"(?:Premium\s*in\s*Words?|Amount\s*in\s*Words?)" + _F_WORDS, "words"),
    "sum_insured_in_words": (
        r"(?:Sum\s*Insured\s*in\s*Words?)" + _F_WORDS, "words"),
    "hsn_code": (r"(?:HSN\s*Code?|SAC\s*Code?)\s*[:\-]?\s*(\d{6,8})", "text"),
    "payment_mode": (
        r"(?:Mode\s*of\s*Payment|Payment\s*Mode)\s*[:\-]?\s*"
        r"(Card|Net\s*Banking|Netbanking|Cheque|Draft|Cash|NEFT|UPI|Debit\s*Card|"
        r"Credit\s*Card)", "text"),
    "premium_frequency": (
        r"(?:Premium\s*Frequency|Payment\s*Frequency|Mode)\s*[:\-]?\s*"
        r"(Annual|Monthly|Quarterly|Half[- ]?Yearly|Semi[- ]?Annual)", "text"),
    "nominee_name": (
        r"(?:Nominee\s*Name|Name\s*of\s*Nominee)\s*[:\-]?\s*([A-Z][A-Za-z\s]+?)(?:\s*\n|\s{2,})", "text"),
    "office_city": (
        r"(?:Branch\s*Office|Office\s*Address|Registered\s*Office)\s*[:\-]?\s*"
        r"(?:[^\n]+,\s*)([A-Z][A-Za-z\s]+?)(?:\s*\n|\s{2,}|,)", "text"),
    "gstin": (_GSTIN_RE.pattern, "text"),
}

_SALUTATION_RE = re.compile(
    r"\b(Mr\.?|Mrs\.?|Ms\.?|Miss\.?|Mast(?:er)?\.?|Dr\.?|Prof\.?)\s+([A-Z][A-Za-z\s]{1,50})",
    re.IGNORECASE,
)
_RELATION_GENDER_RE = re.compile(
    r"\b((?:Son|Daughter|Father|Mother|Husband|Wife|Spouse|Self|Brother|Sister))\b",
    re.IGNORECASE,
)
_STAMP_DUTY_RE = re.compile(
    r"(?:Stamp\s*Duty|eStamp|e-Stamp|Franking)", re.IGNORECASE
)
_AGENT_RE = re.compile(
    r"(?:Agent\s*(?:Code|Name|Contact|Mobile|Phone|No\.?))\s*[:\-]?\s*[^\n]+",
    re.IGNORECASE,
)
_INSTALMENT_RE = re.compile(r"\b(?:Instalment|Installment)\s*Option\b", re.IGNORECASE)
_AGENT_PHONE_RE = re.compile(r"(?:Agent|Advisor).*?(\+?\d[\d\s\-]{8,14})", re.IGNORECASE | re.DOTALL)


def _extract_salutation_persons(text: str) -> list[InsuredPerson]:
    persons: list[InsuredPerson] = []
    seen_names: set[str] = set()
    for m in _SALUTATION_RE.finditer(text):
        sal = m.group(1).rstrip(".")
        name = m.group(2).strip()
        if name in seen_names or len(name) < 2:
            continue
        seen_names.add(name)
        gender: str | None = None
        sal_lower = sal.lower()
        if sal_lower in ("mr", "master"):
            gender = "Male"
        elif sal_lower in ("mrs", "ms", "miss"):
            gender = "Female"
        persons.append(InsuredPerson(
            name=name, salutation=sal.title(), gender=gender
        ))
    return persons


def _extract_relations(text: str, persons: list[InsuredPerson]) -> None:
    """Try to attach relation labels to existing persons by proximity."""
    for m in _RELATION_GENDER_RE.finditer(text):
        rel = m.group(1).title()
        # Find the nearest name in a ±200-char window
        start = max(0, m.start() - 200)
        window = text[start: m.end() + 200]
        for p in persons:
            if p.name and p.name.split()[0] in window:
                if p.relation is None:
                    p.relation = rel
                break


def _deduce_gender_from_relation(persons: list[InsuredPerson]) -> None:
    male_relations = {"Husband", "Father", "Son", "Brother"}
    female_relations = {"Wife", "Mother", "Daughter", "Sister"}
    for p in persons:
        if p.gender is None and p.relation:
            if p.relation in male_relations:
                p.gender = "Male"
            elif p.relation in female_relations:
                p.gender = "Female"


# ── KIE Engine protocol + implementations ─────────────────────────────────────

@runtime_checkable
class KieEngine(Protocol):
    """Drop-in seam: swap RegexKieEngine for Docling or VLM without code changes."""
    name: str

    def extract(
        self,
        raw_text: str,
        pdf_docinfo: dict,
    ) -> InsuranceFields: ...


class RegexKieEngine:
    """Default deterministic KIE: label-anchored regex over raw OCR text."""
    name = "regex"

    def extract(self, raw_text: str, pdf_docinfo: dict) -> InsuranceFields:
        fields: dict = {"pdf_docinfo": pdf_docinfo}

        # Structured field extraction
        for field_name, (pattern, kind) in _PATTERNS.items():
            m = re.search(pattern, raw_text, re.IGNORECASE | re.MULTILINE)
            if not m:
                continue
            raw_val = m.group(1).strip()
            if kind == "date":
                fields[field_name] = _parse_date(raw_val)
            elif kind == "decimal":
                fields[field_name] = _parse_decimal(raw_val)
            elif kind == "text":
                fields[field_name] = raw_val if raw_val else None
            elif kind == "words":
                fields[field_name] = raw_val if raw_val else None

        # Words-as-number parsing
        if fields.get("premium_in_words"):
            fields["premium_words_as_number"] = words_to_number(
                fields["premium_in_words"]
            )
        if fields.get("sum_insured_in_words"):
            fields["sum_insured_words_as_number"] = words_to_number(
                fields["sum_insured_in_words"]
            )

        # Persons (salutation scan)
        persons = _extract_salutation_persons(raw_text)
        _extract_relations(raw_text, persons)
        _deduce_gender_from_relation(persons)
        if persons:
            fields["insured_persons"] = persons
            # First "Self" or first person = policyholder heuristic
            self_person = next((p for p in persons if p.relation == "Self"), None)
            ph = self_person or persons[0]
            fields.setdefault("policyholder_name", ph.name)
            fields.setdefault("policyholder_gender", ph.gender)
            fields.setdefault("policyholder_salutation", ph.salutation)

        # Presence checks
        fields["stamp_duty_present"] = bool(_STAMP_DUTY_RE.search(raw_text))
        fields["agent_contact_present"] = bool(
            _AGENT_RE.search(raw_text) and _AGENT_PHONE_RE.search(raw_text)
        )
        fields["instalment_option"] = bool(_INSTALMENT_RE.search(raw_text))

        # Payment mode normalisation
        if fields.get("payment_mode"):
            pm = fields["payment_mode"].strip().lower()
            pm = re.sub(r"\s+", "_", pm)
            fields["payment_mode"] = pm

        # PDF docinfo → dates
        creation_raw = pdf_docinfo.get("CreationDate")
        mod_raw = pdf_docinfo.get("ModDate")
        if creation_raw and "pdf_creation_date" not in fields:
            fields["pdf_creation_date"] = _parse_date(creation_raw[:10])
        if mod_raw and "pdf_modification_date" not in fields:
            fields["pdf_modification_date"] = _parse_date(mod_raw[:10])

        return InsuranceFields(**{k: v for k, v in fields.items()
                                  if k in InsuranceFields.model_fields})


class _DoclingKieEngineStub:
    """Stub for the Docling KIE adapter (requires `pip install fdp[kie]`).
    Logs an import warning and falls back to RegexKieEngine — real
    implementation is a drop-in once docling is installed."""
    name = "docling"

    def extract(self, raw_text: str, pdf_docinfo: dict) -> InsuranceFields:
        try:
            from fdp.pipelines.common._docling_kie import DoclingKieEngine  # type: ignore[import]
            return DoclingKieEngine().extract(raw_text, pdf_docinfo)
        except ImportError:
            return RegexKieEngine().extract(raw_text, pdf_docinfo)


class _VlmKieEngineStub:
    """Stub for the Qwen2.5-VL KIE adapter (Apache-2.0, heavy — GPU preferred).
    Falls back to regex until the real adapter is installed."""
    name = "vlm_stub"

    def extract(self, raw_text: str, pdf_docinfo: dict) -> InsuranceFields:
        return RegexKieEngine().extract(raw_text, pdf_docinfo)


def get_kie_engine(name: str | None = None) -> KieEngine:
    import os
    engine_name = (name or os.environ.get("FDP_KIE_ENGINE", "regex")).lower()
    if engine_name == "docling":
        return _DoclingKieEngineStub()
    if engine_name == "vlm":
        return _VlmKieEngineStub()
    return RegexKieEngine()


def extract_insurance_fields(
    raw_text: str,
    pdf_docinfo: dict | None = None,
    kie_engine: str | None = None,
) -> InsuranceFields:
    """Top-level entry point for the KIE layer.

    raw_text   — concatenated OCR / text-layer output for the document.
    pdf_docinfo — optional dict from PDF docinfo (CreationDate, ModDate,
                  Author, Title, Creator, Producer) already extracted by
                  the pipeline's content_extract step.
    kie_engine  — override FDP_KIE_ENGINE; None uses the env-var default.
    """
    engine = get_kie_engine(kie_engine)
    return engine.extract(raw_text, pdf_docinfo or {})


__all__ = [
    "InsuranceFields", "InsuredPerson", "extract_insurance_fields",
    "get_kie_engine", "KieEngine", "RegexKieEngine",
    "gstin_checksum_valid", "gstin_state_code", "words_to_number",
    "_GSTIN_STATE_CODES",
]
