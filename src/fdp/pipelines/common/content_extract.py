"""
Content extraction (§10.2) — text layer / OCR → structured fields.

Feeds the Synthesis Node's registry and arithmetic checks: amounts, dates,
and provider identifiers (NPI) parsed from the page text. Native PDFs give up
their text layer directly (pypdf); images and scanned pages are OCR'd —
PaddleOCR when importable (the spec's primary engine), Tesseract as the
fallback (pytesseract, binary widely available), engine="none" with empty
fields when neither exists (invariant #7: degrade, don't fail).

NPI validation: a real NPI is 10 digits and Luhn-valid with the CMS "80840"
prefix. Failing the checksum here doesn't reject the document — registry
*lookup* (does the provider exist?) is Synthesis work; this module only
extracts and checksum-screens candidates.
"""

from __future__ import annotations

import io
import re
import unicodedata
from decimal import Decimal, InvalidOperation

from pydantic import BaseModel, Field

# §11 multilingual row: flag the locale when the page text is substantially
# non-Latin (text-tamper detectors trained on Latin-script documents may
# underperform there). Thresholds: enough letters to be meaningful, and a
# non-Latin share well past incidental symbols.
_LOCALE_MIN_ALPHA_CHARS = 20
_LOCALE_NON_LATIN_THRESHOLD = 0.30

_AMOUNT_RE = re.compile(
    r"(?:[$€£₹]|Rs\.?|INR|USD|EUR)\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)"
    r"|(?<![\d.])([0-9][0-9,]*\.[0-9]{2})(?![\d])"
)
_DATE_RE = re.compile(
    r"\b(\d{4}-\d{2}-\d{2})\b"
    r"|\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b"
    r"|\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4})\b",
    re.IGNORECASE,
)
_NPI_RE = re.compile(r"\b(\d{10})\b")


class ExtractedContent(BaseModel):
    raw_text: str
    amounts: list[str] = Field(default_factory=list)   # Decimal-safe strings
    dates: list[str] = Field(default_factory=list)
    provider_ids: list[str] = Field(default_factory=list)
    engine: str = "none"  # pdf_text_layer | paddleocr | tesseract | none
    # §11 multilingual: share of letters outside Latin script, and the flag
    # the worker uses to downweight text-tamper models for this page.
    non_latin_ratio: float = 0.0
    locale_flagged: bool = False


def non_latin_ratio(text: str) -> float:
    """Fraction of alphabetic characters that are not Latin-script."""
    alpha = [c for c in text if c.isalpha()]
    if len(alpha) < _LOCALE_MIN_ALPHA_CHARS:
        return 0.0
    non_latin = sum(
        1 for c in alpha if not unicodedata.name(c, "").startswith("LATIN")
    )
    return non_latin / len(alpha)


def npi_checksum_valid(npi: str) -> bool:
    """Luhn over the CMS-prefixed number (80840 + 10-digit NPI)."""
    if len(npi) != 10 or not npi.isdigit():
        return False
    digits = [int(c) for c in "80840" + npi]
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _ocr_paddle(data: bytes) -> str | None:
    try:
        from paddleocr import PaddleOCR  # heavy import, guarded
    except ImportError:
        return None
    import numpy as np
    from PIL import Image

    arr = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    ocr = PaddleOCR(use_angle_cls=True, show_log=False)
    result = ocr.ocr(arr, cls=True)
    lines = []
    for page in result or []:
        for entry in page or []:
            lines.append(entry[1][0])
    return "\n".join(lines)


def _ocr_tesseract(data: bytes) -> str | None:
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return None
    try:
        return pytesseract.image_to_string(Image.open(io.BytesIO(data)))
    except Exception:
        return None


def _pdf_text(data: bytes, page_index: int | None) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = (
        [reader.pages[page_index]]
        if page_index is not None and page_index < len(reader.pages)
        else reader.pages
    )
    return "\n".join((page.extract_text() or "") for page in pages)


def parse_fields(text: str) -> tuple[list[str], list[str], list[str]]:
    amounts: list[str] = []
    for m in _AMOUNT_RE.finditer(text):
        raw = (m.group(1) or m.group(2) or "").replace(",", "")
        try:
            amounts.append(str(Decimal(raw)))
        except InvalidOperation:
            continue
    dates = [next(g for g in m.groups() if g) for m in _DATE_RE.finditer(text)]
    provider_ids = [
        candidate for candidate in _NPI_RE.findall(text) if npi_checksum_valid(candidate)
    ]
    return amounts, dates, list(dict.fromkeys(provider_ids))


def extract_content(
    data: bytes, true_format: str, page_index: int | None = None
) -> ExtractedContent:
    text, engine = "", "none"
    try:
        if true_format == "application/pdf":
            text, engine = _pdf_text(data, page_index), "pdf_text_layer"
        else:
            paddle_text = _ocr_paddle(data)
            if paddle_text is not None:
                text, engine = paddle_text, "paddleocr"
            else:
                tess_text = _ocr_tesseract(data)
                if tess_text is not None:
                    text, engine = tess_text, "tesseract"
    except Exception:
        # OCR/extraction failure degrades to empty fields — never a crash (§11).
        text, engine = "", "none"

    amounts, dates, provider_ids = parse_fields(text)
    ratio = non_latin_ratio(text)
    return ExtractedContent(
        raw_text=text, amounts=amounts, dates=dates,
        provider_ids=provider_ids, engine=engine,
        non_latin_ratio=ratio,
        locale_flagged=ratio >= _LOCALE_NON_LATIN_THRESHOLD,
    )
