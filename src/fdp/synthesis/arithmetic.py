"""
Arithmetic / internal-consistency checker (§10.2.3, PHASE7 7.1 — Change A).

Pure, deterministic, CPU; identical under `stub` and `forensichub`. Consumes the
structured line-item rows from `content_extract` (7.0) and decides whether the
document's own numbers are internally consistent. A definite inconsistency drives
the §10.4 hard rule "arithmetic inconsistent → risk floor 0.6"; an *indeterminate*
result (no checkable table) must NOT floor — that would punish clean scans.

Three checks (each finding carries its own human-readable argument — no
coordinates, PHASE7 §0):
  1. row_mismatch       — quantity × rate ≠ total
  2. nonnumeric_token   — letters in a numeric column (e.g. "6ffuy.00")
  3. column_incoherent  — negative value where a count/price/total can't be

PII rule (CLAUDE.md §8): a finding names only the disputed numbers and the row
label — never raw document prose.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import BaseModel, Field

from fdp.synthesis.weights import load_weights

# A cell that is wholly a number: currency, thousands separators, percent, and
# parenthesised negatives. Letters are NOT allowed (that is check #2).
_STRICT_NUMBER_RE = re.compile(r"^\(?[-+]?[$€£₹]?\d[\d,]*(?:\.\d+)?\)?%?$")
_ALPHA_RE = re.compile(r"[A-Za-z]")
# W2/1099-style form-box codes ("12a", "12b", "3c") are field identifiers, not
# numeric-column violations — skip them in the nonnumeric_token check.
_FORM_BOX_CODE_RE = re.compile(r"^\d{1,2}[a-dA-D]$")
# A real word (>=2 letters) — used to recognize row-clustering artifacts below.
_WORD_TOKEN_RE = re.compile(r"^[A-Za-z]{2,}$")
# The structural signature of an attempted amount, even corrupted: either a
# decimal-cents pattern (".00" — currency in this domain is always written to
# 2 decimal places, and corruption garbles digits, not punctuation: "6ffuy.00"
# keeps ".00") or a run of 3+ consecutive digits (a real amount's integer part
# in this domain; a 2-digit run alone is NOT enough — GST/tax rates in India
# top out at 28%, so "GST@12%:" would otherwise false-match on "12"). A cell
# matching neither has nothing to be an amount AT ALL — see
# _is_summary_row_label below.
_CENTS_RE = re.compile(r"\.\d{2}(?!\d)")
_DIGIT_RUN_RE = re.compile(r"\d{3,}")

# Column-role resolution by normalized header name. Quantity is priority-ordered
# (the column that multiplies rate to make the total). "billable" wins for the
# Azure usage invoice; "qty"/"quantity" for ordinary invoices.
_TOTAL_HINTS = ("total", "amount", "linetotal")
_RATE_HINTS = ("rate", "unitprice", "price")
_QTY_HINTS = ("billable", "quantity", "qty", "units", "consumed")


class ArithmeticFinding(BaseModel):
    kind: Literal["row_mismatch", "nonnumeric_token", "column_incoherent", "subtotal_mismatch"]
    page: int
    row_label: str | None = None
    claimed: str
    expected: str | None = None
    check: str  # the argument, e.g. "9.00 × 41.61"
    # PDF user-space row bbox [x0, y0, x1, y1] (bottom-left origin, points).
    # Populated on the native-PDF path; None on OCR. Feeds overlay box in the UI.
    bbox_pdf: list[float] | None = None
    width_pt: float | None = None
    height_pt: float | None = None
    # Pixel-space image bbox [x0, y0, x1, y1] (top-left origin, pixels).
    # Populated on the OCR path for image documents; mutually exclusive with bbox_pdf.
    bbox_img: list[int] | None = None
    img_width: int | None = None
    img_height: int | None = None


class ArithmeticResult(BaseModel):
    consistent: bool
    determinate: bool  # False → not enough table structure to judge → do NOT floor
    confidence: float = 1.0  # lowered for low-confidence extraction (7.3 / OCR)
    findings: list[ArithmeticFinding] = Field(default_factory=list)


def _norm(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower())


def _parse(cell: str) -> Decimal | None:
    """Strict: the WHOLE cell must be a number. 'a 6ffuy.00 1.00 2/13' → None."""
    s = (cell or "").strip()
    if not s or not _STRICT_NUMBER_RE.match(s):
        return None
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()").lstrip("+-$€£₹").rstrip("%").replace(",", "")
    sign = -1 if (neg or cell.strip().startswith("-")) else 1
    try:
        return Decimal(s) * sign
    except InvalidOperation:
        return None


def _is_row_merge_artifact(cell: str) -> bool:
    """A row-clustering artifact, not a forgery signal: an unrelated multi-word
    phrase glued onto an otherwise cleanly-read number because both sat on the
    same OCR line/column (e.g. "18644.00 Authorized Signatory" — a restated
    total merged with an adjacent signature-block label; PII rule note: this is
    a *shape* check, no document prose is retained). Distinct from genuine OCR
    digit corruption (e.g. "6ffuy.00"), where the letters sit INSIDE the numeric
    token itself, not as separate word(s) — that case has no whitespace split
    into "one number token" + "real word(s)" and still falls through to the
    nonnumeric_token finding below.

    Went undetected until PaddleOCR replaced Tesseract as the live engine
    (ROADMAP 2026-07-21): Tesseract read this text too poorly for the row
    clustering to assemble a coherent cell at all, so the artifact never
    surfaced; Paddle reads it correctly, which is exactly what exposes the
    clustering gap.
    """
    tokens = cell.strip().split()
    if len(tokens) < 2:
        return False
    numeric_positions = [i for i, t in enumerate(tokens) if _parse(t) is not None]
    if len(numeric_positions) != 1:
        return False
    idx = numeric_positions[0]
    if idx not in (0, len(tokens) - 1):
        return False  # number must anchor one end, not sit between words
    words = tokens[:idx] + tokens[idx + 1:]
    return all(_WORD_TOKEN_RE.match(w) for w in words)


def _is_summary_row_label(cell: str) -> bool:
    """A row-clustering artifact, not a forgery signal: a summary-row LABEL
    ("Subtotal:", "GST@5%:", "TOTAL:" — a receipt's tax/total breakdown
    section, laid out as its own small label:value block outside the main
    line-item table) landing in a numeric column because its x-position
    happened to fall nearest that column's center.

    Distinguished from genuine digit corruption by the amount-shape test
    (see _CENTS_RE / _DIGIT_RUN_RE): a real (even corrupted) amount always
    keeps a decimal-cents pattern or a 3+ digit run ("6ffuy.00" keeps ".00";
    "1O5.00" keeps ".00"). A pure label doesn't — a 2-digit tax rate like the
    "12" in "GST@12%:" is exactly why the digit-run threshold is 3+, not 2+:
    at 2+, India's double-digit GST slabs (12%, 18%, 28%) would false-match.
    """
    return not (_CENTS_RE.search(cell) or _DIGIT_RUN_RE.search(cell))


def _resolve_role(names: list[str], hints: tuple[str, ...]) -> str | None:
    norm = {n: _norm(n) for n in names}
    for hint in hints:  # priority order
        for n in names:
            if hint in norm[n]:
                return n
    return None


def _numeric_columns(names: list[str], rows: list[dict]) -> set[str]:
    """A column is numeric if the majority of its non-empty cells parse as a
    number — so 'Consumed' (one tampered '6ffuy.00' among numbers) still counts,
    and label columns never do."""
    numeric: set[str] = set()
    for n in names:
        vals = [r["cells"].get(n, "") for r in rows]
        nonempty = [v for v in vals if (v or "").strip()]
        if not nonempty:
            continue
        parsed = sum(1 for v in nonempty if _parse(v) is not None)
        if parsed / len(nonempty) >= 0.6:  # majority threshold
            numeric.add(n)
    return numeric


def _normalize_rows(rows: list[Any]) -> list[dict]:
    """Accept LineItemRow models or plain {cells, page, confidence} dicts."""
    out: list[dict] = []
    for r in rows:
        if hasattr(r, "cells"):
            out.append({"cells": dict(r.cells), "page": r.page,
                        "confidence": getattr(r, "confidence", 1.0),
                        "bbox_pdf": getattr(r, "bbox_pdf", None),
                        "width_pt": getattr(r, "width_pt", None),
                        "height_pt": getattr(r, "height_pt", None),
                        "bbox_img": getattr(r, "bbox_img", None),
                        "img_width": getattr(r, "img_width", None),
                        "img_height": getattr(r, "img_height", None)})
        elif isinstance(r, dict) and "cells" in r:
            out.append({"cells": dict(r["cells"]), "page": int(r.get("page", 0)),
                        "confidence": float(r.get("confidence", 1.0)),
                        "bbox_pdf": r.get("bbox_pdf"),
                        "width_pt": r.get("width_pt"),
                        "height_pt": r.get("height_pt"),
                        "bbox_img": r.get("bbox_img"),
                        "img_width": r.get("img_width"),
                        "img_height": r.get("img_height")})
    return out


def _fmt(d: Decimal) -> str:
    return f"{d:.2f}"


def check_rows(
    rows: list[Any], abs_tol: float | None = None, rel_tol: float | None = None
) -> ArithmeticResult:
    """Pure (rows) -> ArithmeticResult. Never raises. Tolerances default to
    config (synthesis/weights.yaml `arithmetic`)."""
    cfg = load_weights().arithmetic
    abs_t = Decimal(str(cfg.abs_tol if abs_tol is None else abs_tol))
    rel_t = Decimal(str(cfg.rel_tol if rel_tol is None else rel_tol))

    norm_rows = _normalize_rows(rows)
    if not norm_rows:
        return ArithmeticResult(consistent=True, determinate=False)

    names = list(norm_rows[0]["cells"].keys())
    numeric_cols = _numeric_columns(names, norm_rows)
    if not numeric_cols:
        return ArithmeticResult(consistent=True, determinate=False)

    qty_col = _resolve_role(names, _QTY_HINTS)
    rate_col = _resolve_role(names, _RATE_HINTS)
    total_col = _resolve_role(names, _TOTAL_HINTS)

    findings: list[ArithmeticFinding] = []
    flagged_conf: list[float] = []  # confidence of rows that produced a finding

    def _flag(f: ArithmeticFinding, row_conf: float) -> None:
        findings.append(f)
        flagged_conf.append(row_conf)

    for r in norm_rows:
        cells, page, conf = r["cells"], r["page"], r["confidence"]
        label = (cells.get(names[0]) or "").strip() or None
        loc = {"bbox_pdf": r.get("bbox_pdf"), "width_pt": r.get("width_pt"),
               "height_pt": r.get("height_pt"), "bbox_img": r.get("bbox_img"),
               "img_width": r.get("img_width"), "img_height": r.get("img_height")}

        # 2. non-numeric token in a numeric column (letters = unambiguous).
        for col in numeric_cols:
            val = (cells.get(col) or "").strip()
            if (val and _ALPHA_RE.search(val) and not _FORM_BOX_CODE_RE.match(val)
                    and not _is_row_merge_artifact(val)
                    and not _is_summary_row_label(val)):
                _flag(ArithmeticFinding(
                    kind="nonnumeric_token", page=page, row_label=label,
                    claimed=val, expected=None,
                    check=f"non-numeric token in {col} column",
                    **loc,
                ), conf)

        # 1. row mismatch: quantity × rate ≠ total.
        if qty_col and rate_col and total_col:
            q, ra, t = _parse(cells.get(qty_col, "")), _parse(cells.get(rate_col, "")), \
                _parse(cells.get(total_col, ""))
            if q is not None and ra is not None and t is not None:
                expected = q * ra
                if abs(expected - t) > max(abs_t, rel_t * abs(t)):
                    _flag(ArithmeticFinding(
                        kind="row_mismatch", page=page, row_label=label,
                        claimed=_fmt(t), expected=_fmt(expected),
                        check=f"{_fmt(q)} × {_fmt(ra)}",
                        **loc,
                    ), conf)

        # 3. column incoherence: a negative count/price/total is impossible.
        for col in (qty_col, rate_col, total_col):
            if not col:
                continue
            v = _parse(cells.get(col, ""))
            if v is not None and v < 0:
                _flag(ArithmeticFinding(
                    kind="column_incoherent", page=page, row_label=label,
                    claimed=cells.get(col, ""), expected=None,
                    check=f"negative value in {col} column",
                    **loc,
                ), conf)

    # Confidence of the verdict = the LEAST confident row that produced a finding
    # (7.3): a mismatch seen only on a garbled-OCR row should not hard-floor.
    confidence = min(flagged_conf) if flagged_conf else 1.0
    # determinate=True when we can make a judgment: either a total column was
    # resolved (clean tables are determinate-consistent too) OR findings are
    # structural (row mismatch / negative — both imply invoice structure).
    # A pure nonnumeric_token result on a form WITHOUT a total column is
    # indeterminate — do NOT apply the hard floor in fusion for that case.
    has_invoice_structure = total_col is not None or any(
        f.kind in ("row_mismatch", "column_incoherent") for f in findings
    )
    return ArithmeticResult(
        consistent=not findings,
        determinate=has_invoice_structure,
        confidence=confidence, findings=findings,
    )


__all__ = ["ArithmeticFinding", "ArithmeticResult", "check_rows"]
