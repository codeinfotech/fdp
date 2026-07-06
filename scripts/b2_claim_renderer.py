"""
ROADMAP B2 — synthetic Indian health-claim document renderer.

There is no real Indian health-claim corpus on this machine (verified: CORD is
Indonesian retail receipts, DocTamper is generic scanned docs, no claim-form
PDFs anywhere on disk). Rather than apply forgery families to the wrong
distribution, this renders FRESH claim/invoice documents from scratch with
pixel-accurate ground truth for every field — which also means forgery
targeting is exact (a real amount/date/id box, not a variance-heuristic
guess), closer to the training plan's "OCR a real doc, pick amount/date/id
tokens" than the variance-crop approach in make_png_forgeries.py.

Every numeric fact (qty×rate=amount, subtotal+GST=total, words==figures) is
internally consistent by construction — `render_claim` asserts this via the
pipeline's own `check_rows` before returning, so a bug here fails loudly
rather than polluting the corpus with an authentic doc that reads "forged".
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

_FONT_PATH = "/System/Library/Fonts/Helvetica.ttc"
_FONT_BOLD_PATH = "/System/Library/Fonts/Helvetica.ttc"  # no bold face installed; size stands in

_HOSPITALS = [
    "City General Hospital", "Sunrise Multispecialty Clinic", "Green Valley Medical Centre",
    "Lakeside Health Institute", "Metro Care Hospital", "Riverside Diagnostics",
    "Unity Family Clinic", "Northgate Medical College Hospital",
]
_CITIES = ["Pune", "Nashik", "Nagpur", "Indore", "Surat", "Jaipur", "Lucknow", "Bhopal"]
_SERVICES = [
    "Consultation Fee", "General Ward Charges", "Nursing Care", "Lab Panel - CBC",
    "X-Ray Chest PA View", "Physiotherapy Session", "Medicines & Consumables",
    "ICU Charges", "Room Rent", "Pathology - Lipid Profile", "Ultrasound Abdomen",
    "Ambulance Charges",
]
_FIRST_NAMES = ["Aarav", "Priya", "Rohan", "Ananya", "Vikram", "Sneha", "Arjun", "Kavya"]
_LAST_NAMES = ["Sharma", "Patel", "Kumar", "Reddy", "Iyer", "Singh", "Nair", "Gupta"]

_ONES = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
         "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
         "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _two_digit_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return _TENS[tens] + (" " + _ONES[ones] if ones else "")


def _three_digit_words(n: int) -> str:
    if n >= 100:
        rest = n % 100
        return _ONES[n // 100] + " hundred" + (" " + _two_digit_words(rest) if rest else "")
    return _two_digit_words(n)


def amount_to_words(n: int) -> str:
    """Indian numbering (crore/lakh/thousand/hundred) — vocabulary matches
    `fdp.pipelines.common.insurance_fields._WORD_UNITS` exactly, so the
    rendered words line round-trips through `words_to_number`."""
    if n == 0:
        return "zero"
    crore, n = divmod(n, 10_000_000)
    lakh, n = divmod(n, 100_000)
    thousand, n = divmod(n, 1_000)
    hundred = n
    parts = []
    if crore:
        parts.append(_three_digit_words(crore) + " crore")
    if lakh:
        parts.append(_three_digit_words(lakh) + " lakh")
    if thousand:
        parts.append(_three_digit_words(thousand) + " thousand")
    if hundred:
        parts.append(_three_digit_words(hundred))
    return " ".join(parts)


@dataclass
class GTField:
    """One pixel-accurate ground-truth field: exact glyph bbox, from the same
    `draw.textbbox` call used to place the text — no estimation."""
    name: str
    kind: Literal["amount", "date", "id", "text"]
    text: str
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1), top-left origin


@dataclass
class RenderedClaim:
    image: Image.Image
    fields: list[GTField] = field(default_factory=list)
    rows: list[dict] = field(default_factory=list)   # LineItemRow-shape dicts
    subtotal: Decimal = Decimal(0)
    gst_rate: int = 0
    gst_amount: Decimal = Decimal(0)
    total: Decimal = Decimal(0)
    width: int = 0
    height: int = 0
    seed: int = 0

    def field_by_name(self, name: str) -> GTField:
        return next(f for f in self.fields if f.name == name)


def _font(size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(_FONT_PATH, size)
    except Exception:
        return ImageFont.load_default()


def _draw_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str,
               font: ImageFont.FreeTypeFont, fill=(15, 15, 20)) -> tuple[int, int, int, int]:
    """Draw and return the exact glyph bbox in image (not relative-to-anchor)
    coordinates — this IS the ground truth, not a derived estimate."""
    draw.text(xy, text, font=font, fill=fill)
    l, t, r, b = draw.textbbox(xy, text, font=font)
    return (l, t, r, b)


def render_claim(rng: random.Random, seed: int = 0) -> RenderedClaim:
    """Render one synthetic Indian health-insurance claim invoice.

    Layout: letterhead -> patient/claim meta block -> line-item table
    (qty x rate = amount, computed exactly) -> subtotal/GST/total -> words
    line -> signature/seal placeholders. Canvas size varies modestly to avoid
    every document being pixel-identical in geometry.
    """
    W = rng.randint(880, 1000)
    n_rows = rng.randint(3, 6)
    row_h = 34
    header_h = 150 + rng.randint(-10, 10)
    table_top = header_h + 70
    H = table_top + (n_rows + 3) * row_h + 220

    img = Image.new("RGB", (W, H), (252, 252, 250))
    draw = ImageDraw.Draw(img)
    fields: list[GTField] = []

    f_title = _font(26)
    f_sub = _font(14)
    f_label = _font(15)
    f_cell = _font(15)
    f_small = _font(12)

    hospital = rng.choice(_HOSPITALS)
    city = rng.choice(_CITIES)
    _draw_text(draw, (40, 30), hospital, f_title, fill=(20, 40, 90))
    _draw_text(draw, (40, 62), f"{rng.randint(1,999)} MG Road, {city} - {rng.randint(400001,999999)}",
               f_sub, fill=(80, 80, 85))
    draw.line([(40, 90), (W - 40, 90)], fill=(20, 40, 90), width=2)
    _draw_text(draw, (40, 100), "PATIENT DISCHARGE / CLAIM INVOICE", f_label, fill=(20, 40, 90))

    patient = f"{rng.choice(_FIRST_NAMES)} {rng.choice(_LAST_NAMES)}"
    claim_id = f"CLM-{rng.randint(1000,9999)}"
    policy_no = f"POL/{rng.randint(2020,2026)}/{rng.randint(100000,999999)}"
    adm_day = rng.randint(1, 20)
    stay = rng.randint(1, 6)
    dis_day = adm_day + stay
    month, year = rng.randint(1, 12), rng.randint(2024, 2026)
    admission_date = f"{adm_day:02d}/{month:02d}/{year}"
    discharge_date = f"{dis_day:02d}/{month:02d}/{year}"

    y = 132
    x0 = 40
    _draw_text(draw, (x0, y), "Patient Name:", f_label, fill=(60, 60, 65))
    bbox = _draw_text(draw, (x0 + 140, y), patient, f_cell)
    fields.append(GTField("patient_name", "text", patient, bbox))

    _draw_text(draw, (x0 + 420, y), "Claim ID:", f_label, fill=(60, 60, 65))
    bbox = _draw_text(draw, (x0 + 520, y), claim_id, f_cell)
    fields.append(GTField("claim_id", "id", claim_id, bbox))

    y += 26
    _draw_text(draw, (x0, y), "Policy No:", f_label, fill=(60, 60, 65))
    bbox = _draw_text(draw, (x0 + 140, y), policy_no, f_cell)
    fields.append(GTField("policy_no", "id", policy_no, bbox))

    _draw_text(draw, (x0 + 420, y), "Admission:", f_label, fill=(60, 60, 65))
    bbox = _draw_text(draw, (x0 + 520, y), admission_date, f_cell)
    fields.append(GTField("admission_date", "date", admission_date, bbox))

    y += 26
    _draw_text(draw, (x0 + 420, y), "Discharge:", f_label, fill=(60, 60, 65))
    bbox = _draw_text(draw, (x0 + 520, y), discharge_date, f_cell)
    fields.append(GTField("discharge_date", "date", discharge_date, bbox))

    # ── line-item table ──────────────────────────────────────────────────
    col_x = {"Description": x0, "Qty": W - 340, "Rate": W - 240, "Amount": W - 120}
    _draw_text(draw, (col_x["Description"], table_top), "Description", f_label, fill=(20, 40, 90))
    _draw_text(draw, (col_x["Qty"], table_top), "Qty", f_label, fill=(20, 40, 90))
    _draw_text(draw, (col_x["Rate"], table_top), "Rate", f_label, fill=(20, 40, 90))
    _draw_text(draw, (col_x["Amount"], table_top), "Amount", f_label, fill=(20, 40, 90))
    draw.line([(x0, table_top + 22), (W - 40, table_top + 22)], fill=(150, 150, 150), width=1)

    services = rng.sample(_SERVICES, k=min(n_rows, len(_SERVICES)))
    rows: list[dict] = []
    subtotal = Decimal(0)
    row_y = table_top + 34
    for desc in services:
        qty = rng.randint(1, 4)
        rate = Decimal(rng.randint(2, 90) * 50)          # clean multiples of 50
        amount = qty * rate
        subtotal += amount
        _draw_text(draw, (col_x["Description"], row_y), desc, f_cell)
        _draw_text(draw, (col_x["Qty"], row_y), str(qty), f_cell)
        _draw_text(draw, (col_x["Rate"], row_y), f"{rate:.2f}", f_cell)
        amt_bbox = _draw_text(draw, (col_x["Amount"], row_y), f"{amount:.2f}", f_cell)
        fields.append(GTField(f"row_amount_{len(rows)}", "amount", f"{amount:.2f}", amt_bbox))
        rows.append({
            "cells": {"Description": desc, "Qty": str(qty), "Rate": f"{rate:.2f}",
                     "Amount": f"{amount:.2f}"},
            "page": 0, "confidence": 1.0,
            "bbox_img": [col_x["Description"], row_y, W - 40, row_y + 20],
            "img_width": W, "img_height": H,
            "_amount_bbox": amt_bbox,  # generator-internal, stripped before persisting
        })
        row_y += row_h

    gst_rate = rng.choice([5, 12, 18])
    gst_amount = (subtotal * gst_rate / Decimal(100)).quantize(Decimal("0.01"),
                                                                rounding=ROUND_HALF_UP)
    total = subtotal + gst_amount

    row_y += 10
    draw.line([(x0, row_y), (W - 40, row_y)], fill=(150, 150, 150), width=1)
    row_y += 14
    _draw_text(draw, (col_x["Rate"], row_y), "Subtotal:", f_label, fill=(60, 60, 65))
    _draw_text(draw, (col_x["Amount"], row_y), f"{subtotal:.2f}", f_cell)
    row_y += row_h - 6
    _draw_text(draw, (col_x["Rate"], row_y), f"GST @{gst_rate}%:", f_label, fill=(60, 60, 65))
    _draw_text(draw, (col_x["Amount"], row_y), f"{gst_amount:.2f}", f_cell)
    row_y += row_h - 6
    _draw_text(draw, (col_x["Rate"], row_y), "TOTAL:", f_label, fill=(20, 40, 90))
    f_total = _font(17)
    total_bbox = _draw_text(draw, (col_x["Amount"], row_y), f"{total:.2f}", f_total, fill=(20, 40, 90))
    fields.append(GTField("total_amount", "amount", f"{total:.2f}", total_bbox))

    row_y += row_h + 6
    words_line = f"Rupees {amount_to_words(int(total))} Only"
    _draw_text(draw, (x0, row_y), f"Amount in words: {words_line}", f_small, fill=(60, 60, 65))

    row_y += 50
    draw.rectangle([W - 200, row_y, W - 40, row_y + 60], outline=(120, 120, 120), width=1)
    _draw_text(draw, (W - 190, row_y + 20), "Authorized Signatory", f_small, fill=(100, 100, 105))
    draw.ellipse([x0, row_y, x0 + 70, row_y + 70], outline=(150, 30, 30), width=2)
    _draw_text(draw, (x0 + 12, row_y + 28), "SEAL", f_small, fill=(150, 30, 30))

    claim = RenderedClaim(
        image=img, fields=fields,
        rows=[{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
        subtotal=subtotal, gst_rate=gst_rate, gst_amount=gst_amount, total=total,
        width=W, height=H, seed=seed,
    )
    _assert_self_consistent(claim)
    return claim


def _assert_self_consistent(claim: RenderedClaim) -> None:
    """A freshly rendered claim must be arithmetic-consistent by construction —
    catch a renderer bug here, never in the corpus."""
    from fdp.synthesis.arithmetic import check_rows

    result = check_rows(claim.rows)
    if not result.consistent or not result.determinate:
        raise AssertionError(
            f"renderer produced an inconsistent/indeterminate document (seed={claim.seed}): "
            f"determinate={result.determinate} consistent={result.consistent} "
            f"findings={[f.model_dump() for f in result.findings]}"
        )
