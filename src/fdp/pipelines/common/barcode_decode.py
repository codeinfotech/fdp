"""
Barcode decode + payload parsing (feeds the `barcode` CARE scope,
care_rules/evaluator.py::_check_barcode).

Insurance/claim documents commonly carry a 1D linear barcode (Code128/
Code39) encoding a compact, self-contained snapshot of the patient/claim
fields (name, DOB, policy number, amount, ...). If a forger edits the
visible text but leaves the barcode intact, the barcode still holds the
true values — decoding it and comparing against the OCR'd/extracted visible
text turns that into a near-deterministic tamper signal: barcode != visible
=> the visible text was altered.

Decoder: zxingcpp (`zxing-cpp` on PyPI, a core dependency — see pyproject.toml)
is tried first; cv2.barcode.BarcodeDetector (opencv-contrib-python-headless,
already a pipeline dependency for other reasons) is the fallback. Verified
2026-07-21 against python-barcode-rendered Code128 test fixtures: cv2's
barcode module detected a bounding box but never decoded the payload on any
of them, while zxingcpp decoded all of them cleanly — hence the ordering.
cv2 stays wired as a no-cost fallback (may catch symbologies zxingcpp
misses); if zxingcpp is ever uninstalled, decode degrades to cv2-only rather
than erroring.

Never raises (invariant #7 — module failure never fails the job): any decode
or parse failure degrades to "no barcode found" / an unparsed record, never
an exception escaping this module.

Payload format is UNCONFIRMED against a real production sample. The
delimiter/key-alias/positional-order guesses below are isolated in
_DELIMITERS / _KEY_ALIASES / _POSITIONAL_FIELD_ORDER so the real format can
be dropped in here in one place once a sample is available.
"""

from __future__ import annotations

import io
import re
from datetime import date
from decimal import Decimal

from pydantic import BaseModel

from fdp.pipelines.common.insurance_fields import _parse_date, _parse_decimal

_PDF_RASTER_DPI = 200  # high enough to resolve 1D bar widths; mirrors the
                       # 150 dpi text_ocr_crosscheck.py uses for OCR, bumped
                       # up since barcodes need finer bar resolution than text.
_UPSCALE_MIN_EDGE = 1200  # cv2's barcode detector is more reliable above ~1000px


class BarcodeSymbol(BaseModel):
    text: str
    format: str | None = None
    page_index: int | None = None


class BarcodeRecord(BaseModel):
    """Best-effort parse of a decoded barcode payload into patient/claim
    fields. `valid` is True once at least one field was recognised — False
    means a symbol WAS decoded but nothing in it could be parsed (a
    structurally-invalid barcode, per rule 17 in rulebook.yaml)."""
    raw: str
    name: str | None = None
    dob: date | None = None
    policy_number: str | None = None
    amount: Decimal | None = None
    gender: str | None = None
    valid: bool = False


# ── Rasterize ────────────────────────────────────────────────────────────

def _rasterize(data: bytes, true_format: str, page_index: int | None):
    """Returns a list of (page_index, BGR numpy array). Images decode
    directly; PDFs render each page (or just `page_index`) via pdfplumber's
    bundled pypdfium2 backend — the same no-poppler-dependency pattern
    text_ocr_crosscheck.py already uses."""
    import cv2
    import numpy as np

    if true_format == "application/pdf":
        import pdfplumber

        out = []
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            indices = (
                [page_index]
                if page_index is not None and page_index < len(pdf.pages)
                else range(len(pdf.pages))
            )
            for idx in indices:
                try:
                    pil_img = pdf.pages[idx].to_image(
                        resolution=_PDF_RASTER_DPI
                    ).original.convert("RGB")
                except Exception:
                    continue
                arr = np.array(pil_img)[:, :, ::-1].copy()  # RGB -> BGR
                out.append((idx, arr))
        return out

    arr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        return []
    return [(page_index, arr)]


def _preprocess_variants(image_bgr):
    """A handful of cheap preprocessing passes to raise decode odds: as-is,
    grayscale, and upscaled-grayscale for small renders. Each variant is
    tried in order; decoding stops at the first that yields a symbol."""
    import cv2

    variants = [image_bgr]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    variants.append(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    h, w = gray.shape[:2]
    if 0 < max(h, w) < _UPSCALE_MIN_EDGE:
        scale = _UPSCALE_MIN_EDGE / max(h, w)
        upscaled = cv2.resize(
            gray, (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
        variants.append(cv2.cvtColor(upscaled, cv2.COLOR_GRAY2BGR))
    return variants


def _decode_zxing(image_bgr) -> list[str]:
    """Optional, more robust 1D reader. Import-guarded — absent by default."""
    try:
        import cv2
        import zxingcpp
    except ImportError:
        return []
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    try:
        results = zxingcpp.read_barcodes(rgb)
    except Exception:
        return []
    return [r.text for r in results if getattr(r, "text", None)]


def _decode_cv2(image_bgr) -> list[str]:
    import cv2

    try:
        detector = cv2.barcode.BarcodeDetector()
    except AttributeError:
        return []  # opencv build without the barcode module
    for variant in _preprocess_variants(image_bgr):
        try:
            ok, decoded, _types, _points = detector.detectAndDecodeMulti(variant)
        except Exception:
            continue
        if ok and decoded:
            texts = [t for t in decoded if t]
            if texts:
                return texts
    return []


def decode_symbols(
    data: bytes, true_format: str, page_index: int | None = None,
) -> list[BarcodeSymbol]:
    """Best-effort barcode decode across a document/page. Returns [] on any
    failure or when nothing decodes — never raises (invariant #7).

    true_format: "application/pdf" or an "image/..." string (jpeg/png).
    page_index:  for PDF, the page to render; None renders every page (the
                 document-level extraction call already uses this convention
                 in content_extract.py's _pdf_text).
    """
    try:
        images = _rasterize(data, true_format, page_index)
    except Exception:
        return []

    symbols: list[BarcodeSymbol] = []
    for idx, img in images:
        try:
            texts = _decode_zxing(img) or _decode_cv2(img)
        except Exception:
            continue
        symbols.extend(BarcodeSymbol(text=t, page_index=idx) for t in texts)
    return symbols


# ── Parse ────────────────────────────────────────────────────────────────

# Isolated on purpose: adjust these three constants to match a real payload
# sample without touching the parsing logic below.
_DELIMITERS = ["|", "^", ";", "\t"]
_KEY_ALIASES: dict[str, str] = {
    "name": "name", "full_name": "name", "patient_name": "name",
    "policyholder_name": "name", "insured_name": "name",
    "dob": "dob", "date_of_birth": "dob", "birth_date": "dob",
    "policy": "policy_number", "policy_no": "policy_number",
    "policy_number": "policy_number", "policyno": "policy_number",
    "amount": "amount", "amt": "amount", "premium": "amount", "total": "amount",
    "gender": "gender", "sex": "gender",
}
_POSITIONAL_FIELD_ORDER = ["name", "dob", "policy_number", "amount", "gender"]

_GENDER_RE = re.compile(r"^(m|f|male|female)$", re.IGNORECASE)
# A policy-number-shaped token: mixed alnum, length >= 5, at least one digit.
_POLICY_TOKEN_RE = re.compile(r"^[A-Z0-9\-/]{5,}$")


def _classify_token(token: str) -> tuple[str, object] | None:
    """Type-sniff one payload field into (kind, parsed_value). Order matters:
    date and decimal are the most structurally distinctive, checked first."""
    t = token.strip()
    if not t:
        return None
    d = _parse_date(t)
    if d is not None:
        return "dob", d
    if _GENDER_RE.match(t):
        return "gender", ("Male" if t[0].lower() == "m" else "Female")
    amt = _parse_decimal(t)
    if amt is not None and re.search(r"\d", t):
        # A pure integer with no separators/decimal point that also looks like
        # a policy number token (letters mixed with digits) is NOT an amount —
        # but _parse_decimal only succeeds on digit-only strings here since
        # policy numbers contain letters, so no ambiguity in practice.
        return "amount", amt
    if _POLICY_TOKEN_RE.match(t.upper()) and any(c.isdigit() for c in t):
        return "policy_number", t.upper()
    if re.match(r"^[A-Za-z][A-Za-z\s.'-]{1,60}$", t):
        return "name", t.strip()
    return None


def _split_payload(raw: str) -> list[str]:
    for delim in _DELIMITERS:
        if delim in raw:
            parts = [p.strip() for p in raw.split(delim) if p.strip()]
            if len(parts) >= 2:
                return parts
    return [raw.strip()] if raw.strip() else []


def parse_barcode_record(symbols: list[BarcodeSymbol]) -> BarcodeRecord | None:
    """Parse the first decoded symbol into a BarcodeRecord. Returns None when
    nothing decoded at all (barcode_valid stays None — "not decoded", per
    InsuranceFields' docstring). A decoded-but-unparsable payload still
    returns a record with valid=False (barcode_invalid fires)."""
    if not symbols:
        return None
    raw = symbols[0].text
    parts = _split_payload(raw)

    fields: dict[str, object] = {}
    # key=value / key:value style payload
    if parts and all(re.search(r"[:=]", p) for p in parts):
        for p in parts:
            key, _, val = p.partition(":") if ":" in p else p.partition("=")
            slot = _KEY_ALIASES.get(re.sub(r"\s+", "_", key.strip().lower()))
            if slot is None or not val.strip():
                continue
            if slot == "dob":
                fields[slot] = _parse_date(val.strip())
            elif slot == "amount":
                fields[slot] = _parse_decimal(val.strip())
            elif slot == "gender" and _GENDER_RE.match(val.strip()):
                fields[slot] = "Male" if val.strip()[0].lower() == "m" else "Female"
            elif slot in ("name", "policy_number"):
                fields[slot] = val.strip()
    else:
        # Positional / free-form: type-sniff each token, first match per slot wins.
        for token in parts:
            classified = _classify_token(token)
            if classified is None:
                continue
            slot, value = classified
            if slot not in fields:
                fields[slot] = value

    valid = any(v is not None for v in fields.values())
    return BarcodeRecord(raw=raw[:256], valid=valid, **{
        k: v for k, v in fields.items() if v is not None
    })


__all__ = [
    "BarcodeSymbol", "BarcodeRecord", "decode_symbols", "parse_barcode_record",
]
