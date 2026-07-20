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
    joined and blank cells are "".

    `confidence` is the extraction reliability of this row: 1.0 for native PDF
    text, lower for OCR (PHASE7 7.3). The arithmetic checker downweights findings
    from low-confidence rows so a garbled scan routes to review, not a hard floor.

    `bbox_pdf` / `width_pt` / `height_pt`: PDF user-space row bounding box
    (origin bottom-left, in points), available on the native-PDF path. Feeds
    arithmetic-finding box overlays in the review UI. None on the OCR path.
    """
    cells: dict[str, str] = Field(default_factory=dict)
    page: int
    confidence: float = 1.0
    bbox_pdf: list[float] | None = None  # [x0, y0, x1, y1] PDF user-space pts
    width_pt: float | None = None
    height_pt: float | None = None
    # Pixel-space row bbox [x0, y0, x1, y1] (top-left origin) — OCR/image path
    # counterpart of bbox_pdf; mutually exclusive with it.
    bbox_img: list[int] | None = None
    img_width: int | None = None
    img_height: int | None = None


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
    # Raw PDF document info dict (Author, Title, Creator, Producer, CreationDate,
    # ModDate) — populated for PDF documents; empty for image inputs.  Feeds the
    # CARE metadata-analysis rules (rules 1–11) without requiring a re-parse.
    pdf_docinfo: dict = Field(default_factory=dict)
    # Word-level bounding boxes from OCR, restricted to numeric/amount tokens
    # (no raw prose — PII-safe).  Each entry: {text, x0, y0, x1, y1} in pixel
    # space (top-left origin).  Empty for PDF text layer and when OCR unavailable.
    # Feeds arithmetic-finding box overlays in the review UI for image documents.
    word_bboxes: list[dict] = Field(default_factory=list)
    img_width: int | None = None   # source image pixel width (OCR path only)
    img_height: int | None = None  # source image pixel height (OCR path only)
    # ROADMAP B8: min OCR confidence over numeric/amount tokens actually read,
    # for the flat-amounts arithmetic fallback (fully_synthetic.py) — that
    # fallback has no confidence awareness of its own, unlike check_rows
    # (PHASE7 7.3), and floors genuine low-confidence OCR reads at risk 0.6.
    # None on the PDF-text-layer path (no OCR, nothing to be unsure about) and
    # when OCR produced no numeric tokens at all (an absent signal, not a
    # confident one).
    amounts_confidence: float | None = None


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


_PADDLE_TIMEOUT_S = 60.0   # per-image hard ceiling; falls through to Tesseract on expire
_PADDLE_MAX_EDGE = 1280    # downsample large images to avoid extreme OCR latency


def _ocr_paddle(
    data: bytes,
) -> tuple[str, list[dict], int | None, int | None, list[dict]] | None:
    """Returns (text, word_bboxes, img_width, img_height, ocr_words) or None.
    ocr_words: same row-assembly form as `_ocr_tesseract` (paddle boxes are
    line/phrase segments — coarser than words, still column-bucketable)."""
    import concurrent.futures

    try:
        from paddleocr import PaddleOCR  # heavy import, guarded
    except ImportError:
        return None
    import numpy as np
    from PIL import Image

    img = Image.open(io.BytesIO(data)).convert("RGB")
    img_w, img_h = img.width, img.height
    # Cap large images — OCR on a 4K receipt can take minutes
    if max(img_w, img_h) > _PADDLE_MAX_EDGE:
        scale = _PADDLE_MAX_EDGE / max(img_w, img_h)
        img = img.resize((max(1, round(img_w * scale)), max(1, round(img_h * scale))),
                         Image.BILINEAR)
    arr = np.asarray(img)
    ocr = PaddleOCR(use_angle_cls=True, show_log=False)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(ocr.ocr, arr, True)  # cls=True
        try:
            result = future.result(timeout=_PADDLE_TIMEOUT_S)
        except concurrent.futures.TimeoutError:
            return None  # Tesseract fallback
    # Coordinates come back in the (possibly downscaled) `arr` pixel space,
    # but `img_w`/`img_h` above are the ORIGINAL dimensions — rescale every
    # coordinate back up so callers' `x0/img_width`-style normalization isn't
    # silently squeezed into a corner of the true image whenever a resize
    # happened (bug found + fixed 2026-07-17 while porting this cap/timeout
    # pattern to the Tesseract fallback).
    inv_scale = img_w / arr.shape[1] if arr.shape[1] else 1.0
    lines: list[str] = []
    bboxes: list[dict] = []
    ocr_words: list[dict] = []
    for page in result or []:
        for entry in page or []:
            text: str = entry[1][0]
            lines.append(text)
            # entry[0] is a clockwise quad: [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
            quad = entry[0]
            xs = [p[0] * inv_scale for p in quad]
            ys = [p[1] * inv_scale for p in quad]
            bboxes.append({"text": text, "x0": min(xs), "y0": min(ys),
                           "x1": max(xs), "y1": max(ys)})
            try:
                conf = float(entry[1][1])
            except (TypeError, ValueError, IndexError):
                conf = 1.0
            ocr_words.append({"text": text, "x0": float(min(xs)), "x1": float(max(xs)),
                              "top": float(min(ys)), "bottom": float(max(ys)),
                              "conf": conf})
    return "\n".join(lines), bboxes, img_w, img_h, ocr_words


_TESS_TIMEOUT_S = 60.0   # per-image hard ceiling, mirrors _PADDLE_TIMEOUT_S
_TESS_MAX_EDGE = 1280    # downsample large images, mirrors _PADDLE_MAX_EDGE


def _ocr_tesseract(
    data: bytes,
) -> tuple[str, list[dict], int | None, int | None, list[dict]] | None:
    """Returns (text, word_bboxes, img_width, img_height, ocr_words) or None.

    `ocr_words` is the full word stream in row-assembly form (pdfplumber-style
    keys + per-word `conf` 0..1 + tesseract's native `line_id`), consumed only
    in-process by `_image_line_item_rows` — it is never persisted (PII rule:
    only the assembled row cells and numeric bboxes leave this module).

    Capped + timed out the same way `_ocr_paddle` already is (2026-07-17):
    this is the fallback path (Paddle import failure, or Paddle's own 60s
    timeout), and previously ran at full resolution with no ceiling —
    `image_to_string`/`image_to_data` on an uncapped 300-dpi scan was one of
    the uninterruptible costs behind a real 18-hour hang. Downscale for OCR
    only; bboxes are rescaled back to the ORIGINAL image's pixel space before
    returning, matching `_ocr_paddle`'s corrected behavior."""
    import concurrent.futures

    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return None
    try:
        img = Image.open(io.BytesIO(data))
        img_w, img_h = img.width, img.height
        ocr_img = img
        if max(img_w, img_h) > _TESS_MAX_EDGE:
            scale = _TESS_MAX_EDGE / max(img_w, img_h)
            ocr_img = img.resize(
                (max(1, round(img_w * scale)), max(1, round(img_h * scale))),
                Image.BILINEAR,
            )
        inv_scale = img_w / ocr_img.width if ocr_img.width else 1.0

        def _run() -> tuple[str, dict]:
            text = pytesseract.image_to_string(ocr_img)
            data_dict = pytesseract.image_to_data(ocr_img, output_type=pytesseract.Output.DICT)
            return text, data_dict

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_run)
            try:
                text, data_dict = future.result(timeout=_TESS_TIMEOUT_S)
            except concurrent.futures.TimeoutError:
                return None  # engine="none" downstream — degrades, never crashes (§11)

        bboxes: list[dict] = []
        ocr_words: list[dict] = []
        try:
            for i, word in enumerate(data_dict["text"]):
                if not word.strip():
                    continue
                x = data_dict["left"][i] * inv_scale
                y = data_dict["top"][i] * inv_scale
                w = data_dict["width"][i] * inv_scale
                h = data_dict["height"][i] * inv_scale
                bboxes.append({"text": word, "x0": x, "y0": y,
                               "x1": x + w, "y1": y + h})
                conf = float(data_dict["conf"][i])
                ocr_words.append({
                    "text": word, "x0": float(x), "x1": float(x + w),
                    "top": float(y), "bottom": float(y + h),
                    # tesseract conf is 0-100 (−1 for non-word artifacts)
                    "conf": max(0.0, conf) / 100.0,
                    "line_id": (data_dict["block_num"][i], data_dict["par_num"][i],
                                data_dict["line_num"][i]),
                })
        except Exception:
            pass
        return text, bboxes, img_w, img_h, ocr_words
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
    """Group words into physical lines. Words carrying a `line_id` (native line
    structure from the OCR engine — tesseract's block/par/line numbering) are
    grouped exactly by it; otherwise fall back to top-coordinate clustering
    (pdfplumber gives a stable `top` per visual line)."""
    if words and all("line_id" in w for w in words):
        by_line: dict[object, list[dict]] = {}
        for w in words:
            by_line.setdefault(w["line_id"], []).append(w)
        ordered = sorted(by_line.values(), key=lambda ws: min(w["top"] for w in ws))
        return [sorted(ws, key=lambda w: w["x0"]) for ws in ordered]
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
    words: list[dict], page_index: int, confidence: float = 1.0,
    width_pt: float | None = None, height_pt: float | None = None,
    img_width: int | None = None, img_height: int | None = None,
) -> list[LineItemRow]:
    """Reconstruct logical line-item rows from one page's words.

    A line-item row always carries numbers (Consumed/Rate/Total). A line with NO
    numeric cell is a wrapped label (e.g. a SKU name spilling onto the next
    line) and is MERGED column-by-column into the current row — that keeps
    multi-line cells whole and stops them surfacing as spurious blank-Term/Cycle
    rows. Blank cells stay "" because each word is placed by position, so a
    missing Term/Cycle never shifts the columns.

    When width_pt/height_pt are supplied (native-PDF path), each row also
    carries a bbox_pdf — the union bounding box of its words in PDF user-space
    (origin bottom-left). These feed arithmetic-finding box overlays in the UI.
    """
    lines = _cluster_lines(words)
    header = _find_header(lines)
    if header is None:
        return []
    names, centers = _columns(header)
    header_top = header[0]["top"]

    rows: list[LineItemRow] = []
    row_words: list[list[dict]] = []  # parallel to rows — tracks words per row for bbox
    current: LineItemRow | None = None
    current_words: list[dict] = []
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
            current_words.extend(ln)
            continue
        current = LineItemRow(
            cells={n: " ".join(bucket[n]) for n in names},
            page=page_index, confidence=confidence,
        )
        current_words = list(ln)
        rows.append(current)
        row_words.append(current_words)

    # Stamp each row with its union bbox in PDF user-space when page dims are known.
    # pdfplumber `top`/`bottom` are distances from the page top; PDF user-space y
    # grows upward from the bottom, so: y0_pdf = height - bottom, y1_pdf = height - top.
    if width_pt and height_pt:
        for row, ws in zip(rows, row_words):
            if not ws:
                continue
            x0 = min(w["x0"] for w in ws)
            x1 = max(w["x1"] for w in ws)
            top = min(w["top"] for w in ws)
            bottom = max(w.get("bottom", w["top"]) for w in ws)
            row.bbox_pdf = [x0, height_pt - bottom, x1, height_pt - top]
            row.width_pt = width_pt
            row.height_pt = height_pt

    # OCR/image path: pixel-space bbox (top-left origin, no y-flip) + per-row
    # confidence from the LEAST confident word in the row. Minimum, not mean:
    # one misread digit is enough to fabricate an arithmetic violation, so the
    # row's asserted confidence must track its weakest read — the arithmetic
    # checker's min_confidence gate then routes doubtful rows to human review
    # instead of asserting a hard floor (§7.3 bias: a false "arithmetic
    # forgery" flag on a legit claim is the costliest error).
    if img_width and img_height:
        for row, ws in zip(rows, row_words):
            if not ws:
                continue
            row.bbox_img = [round(min(w["x0"] for w in ws)),
                            round(min(w["top"] for w in ws)),
                            round(max(w["x1"] for w in ws)),
                            round(max(w.get("bottom", w["top"]) for w in ws))]
            row.img_width = img_width
            row.img_height = img_height
            confs = [w["conf"] for w in ws if w.get("conf") is not None]
            if confs:
                row.confidence = round(row.confidence * min(confs), 4)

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
                    pg = pdf.pages[idx]
                    words = pg.extract_words(use_text_flow=False)
                    rows.extend(_rows_from_page(
                        words, idx,
                        width_pt=float(pg.width),
                        height_pt=float(pg.height),
                    ))
                except Exception:
                    continue
    except Exception:
        return []
    return rows


def _image_line_item_rows(
    ocr_words: list[dict], page_index: int,
    img_width: int | None, img_height: int | None,
) -> list[LineItemRow]:
    """Structured rows from OCR word boxes (ROADMAP A2 — the image counterpart
    of `_pdf_line_item_rows`). Reuses the exact same header/column/row assembly
    (`_rows_from_page`); only the word source differs. Best-effort: any failure
    returns [] (invariant #7)."""
    if not ocr_words or not img_width or not img_height:
        return []
    try:
        return _rows_from_page(
            ocr_words, page_index,
            img_width=img_width, img_height=img_height,
        )
    except Exception:
        return []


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


_NUMERIC_WORD_RE = re.compile(
    r"^\(?[$€£₹]?[\d,]+(?:\.\d+)?\)?%?$"
)


def _filter_numeric_bboxes(bboxes: list[dict]) -> list[dict]:
    """Keep only bboxes whose text looks like a numeric/amount token.
    Discards prose words — keeps only digits/currency so nothing PII-sensitive
    is stored in the extracted-content record."""
    out = []
    for b in bboxes:
        t = (b.get("text") or "").strip()
        if t and _NUMERIC_WORD_RE.match(t) and any(c.isdigit() for c in t):
            out.append(b)
    return out


def _numeric_token_confidence(ocr_words: list[dict]) -> float | None:
    """Min OCR confidence over numeric/amount-looking tokens (ROADMAP B8).

    Mirrors the row-level min in `arithmetic.py::check_rows` (PHASE7 7.3):
    one confidently-misread digit is enough to fabricate an arithmetic
    violation (e.g. Tesseract reading "19.00" twice), so the signal must
    track the weakest numeric read, not an average. Returns None when no
    numeric token was read at all — an absent signal, not a confident one;
    the flat-amounts fallback in `fully_synthetic.py` treats None as "no
    confidence gate available", never as low confidence.
    """
    confs: list[float] = []
    for w in ocr_words:
        t = (w.get("text") or "").strip()
        conf = w.get("conf")
        if conf is None or not t:
            continue
        if _NUMERIC_WORD_RE.match(t) and any(c.isdigit() for c in t):
            confs.append(conf)
    return min(confs) if confs else None


def extract_content(
    data: bytes, true_format: str, page_index: int | None = None
) -> ExtractedContent:
    text, engine = "", "none"
    rows: list[LineItemRow] = []
    pdf_docinfo: dict = {}
    word_bboxes: list[dict] = []
    img_width: int | None = None
    img_height: int | None = None
    amounts_confidence: float | None = None
    try:
        if true_format == "application/pdf":
            text, engine = _pdf_text(data, page_index), "pdf_text_layer"
            # Structured line-item rows for the §10.2.3 arithmetic check (7.0).
            rows = _pdf_line_item_rows(data, page_index)
            # PDF document metadata for CARE metadata-analysis rules (1–11).
            try:
                import pikepdf
                with pikepdf.open(io.BytesIO(data), suppress_warnings=True) as pdf:
                    docinfo = pdf.docinfo
                    for key in ("/Author", "/Title", "/Creator", "/Producer",
                                "/CreationDate", "/ModDate", "/Subject", "/Keywords"):
                        val = docinfo.get(key)
                        if val is not None:
                            pdf_docinfo[key.lstrip("/")] = str(val)
            except Exception:
                pass
        else:
            ocr_words: list[dict] = []
            paddle_result = _ocr_paddle(data)
            if paddle_result is not None:
                text, raw_bboxes, img_width, img_height, ocr_words = paddle_result
                word_bboxes = _filter_numeric_bboxes(raw_bboxes)
                engine = "paddleocr"
            else:
                tess_result = _ocr_tesseract(data)
                if tess_result is not None:
                    text, raw_bboxes, img_width, img_height, ocr_words = tess_result
                    word_bboxes = _filter_numeric_bboxes(raw_bboxes)
                    engine = "tesseract"
            # Structured line-item rows from OCR words (ROADMAP A2): feeds the
            # same §10.2.3 arithmetic row check as the native-PDF path.
            rows = _image_line_item_rows(
                ocr_words, page_index or 0, img_width, img_height)
            # ROADMAP B8: OCR-confidence signal for the flat-amounts fallback.
            amounts_confidence = _numeric_token_confidence(ocr_words)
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
        pdf_docinfo=pdf_docinfo,
        word_bboxes=word_bboxes,
        img_width=img_width,
        img_height=img_height,
        amounts_confidence=amounts_confidence,
    )
