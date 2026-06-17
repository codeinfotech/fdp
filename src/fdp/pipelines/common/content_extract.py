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


class LineItemRow(BaseModel):
    """One logical table row, columns aligned to the table header (§10.2.3 /
    PHASE7 §1). `cells` maps header column name → cell text; multi-line cells are
    joined and blank cells are "". NO coordinates — geometry is used only
    internally to bin words to columns; the row carries none (PHASE7 §0).

    `confidence` is the extraction reliability of this row: 1.0 for native PDF
    text, lower for OCR (PHASE7 7.3). The arithmetic checker downweights findings
    from low-confidence rows so a garbled scan routes to review, not a hard floor.
    """
    cells: dict[str, str] = Field(default_factory=dict)
    page: int
    confidence: float = 1.0


class ExtractedContent(BaseModel):
    raw_text: str
    amounts: list[str] = Field(default_factory=list)   # Decimal-safe strings
    dates: list[str] = Field(default_factory=list)
    provider_ids: list[str] = Field(default_factory=list)
    # Structured line-item rows aligned to the table header (PHASE7 7.0). Feeds
    # the §10.2.3 arithmetic checker (7.1); empty when there is no table or the
    # input is not native PDF text.
    rows: list[LineItemRow] = Field(default_factory=list)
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


# Table-row extraction tuning (PHASE7 7.0). Geometry-internal only.
_LINE_TOL = 3.0          # words within this vertical gap (pt) share a line
_MIN_HEADER_COLS = 4     # a header line must define at least this many columns
# A token that is wholly a number (currency/percent/parenthesised-negative ok).
# Used to tell a data line (starts a row) from a wrapped label line (continues
# one). NOTE: "6ffuy.00" is intentionally NOT numeric — letters in a number.
_NUMERIC_TOKEN_RE = re.compile(r"^-?\(?[$€£₹]?[\d,]+(?:\.\d+)?\)?%?$")


def _looks_numeric(token: str) -> bool:
    t = token.strip()
    return bool(t) and bool(_NUMERIC_TOKEN_RE.match(t)) and any(c.isdigit() for c in t)


def _cluster_lines(words: list[dict]) -> list[list[dict]]:
    """Group words into physical lines by their top coordinate, each line sorted
    left→right. pdfplumber gives a stable `top` per visual line."""
    lines: list[tuple[float, list[dict]]] = []
    for w in sorted(words, key=lambda w: (round(w["top"], 1), w["x0"])):
        if lines and abs(w["top"] - lines[-1][0]) <= _LINE_TOL:
            lines[-1][1].append(w)
        else:
            lines.append((w["top"], [w]))
    return [sorted(ws, key=lambda w: w["x0"]) for _, ws in lines]


def _find_header(lines: list[list[dict]]) -> list[dict] | None:
    """The table header = the widest line whose words are all non-numeric (a
    column-label row), with at least _MIN_HEADER_COLS columns. This skips the
    title and section banners (e.g. 'Usage Charges') and any data row."""
    best: list[dict] | None = None
    for ln in lines:
        if len(ln) < _MIN_HEADER_COLS:
            continue
        if any(any(ch.isdigit() for ch in w["text"]) for w in ln):
            continue
        if best is None or len(ln) > len(best):
            best = ln
    return best


def _columns(header: list[dict]) -> tuple[list[str], list[float]]:
    """(column names, column centers) left→right from the header words."""
    ordered = sorted(header, key=lambda w: w["x0"])
    names = [w["text"] for w in ordered]
    centers = [(w["x0"] + w["x1"]) / 2.0 for w in ordered]
    return names, centers


def _nearest_col(word: dict, centers: list[float]) -> int:
    """Index of the column whose center is nearest the word's center. Robust to
    right-aligned numeric columns (binning by left edge would misassign them)."""
    cx = (word["x0"] + word["x1"]) / 2.0
    return min(range(len(centers)), key=lambda i: abs(cx - centers[i]))


def _rows_from_page(
    words: list[dict], page_index: int, confidence: float = 1.0
) -> list[LineItemRow]:
    """Reconstruct logical line-item rows from one page's words (no coords out).

    A line-item row always carries numbers (Consumed/Rate/Total). A line with NO
    numeric cell is a wrapped label (e.g. a SKU name spilling onto the next
    line) and is MERGED column-by-column into the current row — that keeps
    multi-line cells whole and stops them surfacing as spurious blank-Term/Cycle
    rows. Blank cells stay "" because each word is placed by position, so a
    missing Term/Cycle never shifts the columns.
    """
    lines = _cluster_lines(words)
    header = _find_header(lines)
    if header is None:
        return []
    names, centers = _columns(header)
    header_top = header[0]["top"]

    rows: list[LineItemRow] = []
    current: LineItemRow | None = None
    for ln in lines:
        if ln[0]["top"] <= header_top:
            continue  # title / header / banners above the data
        bucket: dict[str, list[str]] = {n: [] for n in names}
        for w in ln:
            bucket[names[_nearest_col(w, centers)]].append(w["text"])
        if not any(bucket[n] for n in names):
            continue
        # A real line item carries a number in a VALUE column (not the label
        # column) — this rejects footer lines like "ABN: 59547297213" whose only
        # digits sit in the first column.
        is_data_row = any(_looks_numeric(t) for n in names[1:] for t in bucket[n])
        if not is_data_row and current is not None:
            # wrapped label line — append each column into the current row
            for n in names:
                if bucket[n]:
                    current.cells[n] = f"{current.cells[n]} {' '.join(bucket[n])}".strip()
            continue
        current = LineItemRow(
            cells={n: " ".join(bucket[n]) for n in names},
            page=page_index, confidence=confidence,
        )
        rows.append(current)
    return rows


def _pdf_line_item_rows(data: bytes, page_index: int | None) -> list[LineItemRow]:
    """Structured rows from native PDF text via pdfplumber (PHASE7 7.0).

    Best-effort: any failure (no pdfplumber, no table, malformed PDF) returns []
    rather than raising — extraction must never fail the job (invariant #7)."""
    try:
        import pdfplumber
    except Exception:
        return []
    rows: list[LineItemRow] = []
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            indices = (
                [page_index]
                if page_index is not None and page_index < len(pdf.pages)
                else range(len(pdf.pages))
            )
            for idx in indices:
                try:
                    words = pdf.pages[idx].extract_words(use_text_flow=False)
                    rows.extend(_rows_from_page(words, idx))
                except Exception:
                    continue
    except Exception:
        return []
    return rows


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
    rows: list[LineItemRow] = []
    try:
        if true_format == "application/pdf":
            text, engine = _pdf_text(data, page_index), "pdf_text_layer"
            # Structured line-item rows for the §10.2.3 arithmetic check (7.0).
            rows = _pdf_line_item_rows(data, page_index)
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
        provider_ids=provider_ids, rows=rows, engine=engine,
        non_latin_ratio=ratio,
        locale_flagged=ratio >= _LOCALE_NON_LATIN_THRESHOLD,
    )
