"""
PHASE 7.0 — structured line-item row extraction (content_extract).

Two layers:
  1. Deterministic unit tests of the column-alignment / multi-line-merge /
     blank-cell logic on synthetic words (no PDF, no fixture).
  2. Integration tests against the real tampered Azure invoice
     (tests/fixtures/tampered43.pdf) — the borderless table whose multi-line
     SKU names and blank Term/Cycle cells break naive parsers.

Scope is 7.0 ONLY: rows {cells, page} aligned to the header, NO coordinates.
No arithmetic check, no fusion — those are 7.1.
"""
from __future__ import annotations

import pathlib

import pytest

from fdp.pipelines.common.content_extract import (
    LineItemRow,
    _looks_numeric,
    _rows_from_page,
    extract_content,
)

FIXTURES = pathlib.Path(__file__).parent / "fixtures"
TAMPERED = FIXTURES / "tampered43.pdf"


# --------------------------------------------------------------------------- #
# 1. numeric-token classifier (data row vs wrapped-label line)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("tok, expected", [
    ("9.00", True), ("37004.49", True), ("1,260.72", True),
    ("(5.00)", True), ("$12.32", True), ("0", True),
    ("6ffuy.00", False),                     # letters in a number column
    ("Standard_E2s_v3,AUEast,3", False),     # SKU label with digits
    ("Years", False), ("", False), ("OrderID", False),
])
def test_looks_numeric(tok, expected):
    assert _looks_numeric(tok) is expected


# --------------------------------------------------------------------------- #
# 2. row reconstruction on synthetic words — alignment, blank cell, multi-line
# --------------------------------------------------------------------------- #
def _w(text: str, x0: float, top: float) -> dict:
    # width/height are nominal; only x-center and top drive binning.
    return {"text": text, "x0": x0, "x1": x0 + 10 * len(text),
            "top": top, "bottom": top + 8}


def test_rows_align_columns_handle_blank_and_multiline():
    # header: Item | Qty | Rate | Total  (≥4 cols, matching the header heuristic)
    words = [
        _w("Item", 40, 0), _w("Qty", 150, 0), _w("Rate", 250, 0), _w("Total", 350, 0),
        # data row with every cell
        _w("Widget", 40, 10), _w("2", 152, 10), _w("10.00", 250, 10), _w("20.00", 350, 10),
        # data row with a BLANK middle (Qty) cell — must not shift Rate/Total
        _w("Gizmo", 40, 20), _w("5.00", 250, 20), _w("5.00", 350, 20),
        # wrapped label line (no number) — must MERGE into the Gizmo row
        _w("ProMax", 40, 30),
    ]
    rows = _rows_from_page(words, page_index=0)
    assert len(rows) == 2
    assert rows[0].cells == {"Item": "Widget", "Qty": "2", "Rate": "10.00", "Total": "20.00"}
    # blank Qty stays "", Rate/Total stay aligned, name merged across two lines
    assert rows[1].cells == {"Item": "Gizmo ProMax", "Qty": "", "Rate": "5.00", "Total": "5.00"}
    assert all(r.page == 0 for r in rows)


def test_no_header_returns_no_rows():
    # a single short numeric line, no all-text header → nothing to align to
    assert _rows_from_page([_w("1", 40, 0), _w("2", 150, 0)], 0) == []


# --------------------------------------------------------------------------- #
# 3. integration — the real tampered Azure invoice
# --------------------------------------------------------------------------- #
pytestmark_fixture = pytest.mark.skipif(
    not TAMPERED.exists(), reason="tampered43.pdf fixture not present"
)

_HEADER = {"Name", "ProductName", "Term/Cycle", "Region",
           "Consumed", "Included", "Billable", "Rate", "Total"}


@pytest.fixture(scope="module")
def rows() -> list[LineItemRow]:
    if not TAMPERED.exists():
        pytest.skip("tampered43.pdf fixture not present")
    return extract_content(TAMPERED.read_bytes(), "application/pdf").rows


def _by_sku(rows: list[LineItemRow], sku: str) -> list[LineItemRow]:
    return [r for r in rows if sku in r.cells.get("Name", "")]


def test_rows_extracted_with_full_header(rows):
    assert rows, "no rows extracted from the invoice"
    assert set(rows[0].cells) == _HEADER       # all 9 columns, aligned
    assert all(r.page == 0 for r in rows)


def test_first_row_columns_aligned(rows):
    (first,) = _by_sku(rows, "30Kemails-Bronze")
    assert first.cells["ProductName"] == "MailjetEmailService"
    assert first.cells["Term/Cycle"] == "1MonthSubscription"
    assert first.cells["Total"] == "12.32"


def test_multiline_name_merged_into_single_row(rows):
    # the SKU name wraps onto a second physical line ("...3 Years") — it must
    # collapse into ONE logical row carrying both the label and the numbers,
    # not split into a spurious blank-Term/Cycle row.
    hits = _by_sku(rows, "Standard_E2s_v3")
    assert len(hits) == 1
    row = hits[0]
    assert "ReservedVMInstance," in row.cells["Name"]   # first physical line
    assert "Standard_E2s_v3" in row.cells["Name"]        # wrapped second line
    assert row.cells["Total"]                             # numbers on same row


def test_tampered_rows_preserved_verbatim(rows):
    # row mismatch #1 — and the non-numeric token in a numeric column
    (e2s,) = _by_sku(rows, "Standard_E2s_v3")
    assert e2s.cells["Consumed"] == "6ffuy.00"           # token kept, not dropped
    assert e2s.cells["Billable"] == "9.00"
    assert e2s.cells["Rate"] == "41.61"
    assert e2s.cells["Total"] == "37004.49"              # 9×41.61=374.49 ≠ this

    # row mismatch #2
    (e4s,) = _by_sku(rows, "Standard_E4s_v3")
    assert e4s.cells["Billable"] == "3.00"
    assert e4s.cells["Rate"] == "83.23"
    assert e4s.cells["Total"] == "24019.69"              # 3×83.23=249.69 ≠ this


def test_clean_control_row_is_consistent(rows):
    # a genuinely consistent row must parse cleanly too (no false structure)
    (e32s,) = _by_sku(rows, "Standard_E32s_v3")
    assert e32s.cells["Billable"] == "2.00"
    assert e32s.cells["Rate"] == "665.87"
    assert e32s.cells["Total"] == "1331.74"              # 2×665.87 = 1331.74 ✓


def test_no_spurious_blank_rows(rows):
    # the multi-line/blank-Term/Cycle hazard manifests as rows with a label but
    # every data column empty. A correct parser emits none of these.
    blanks = [r for r in rows
              if not any(r.cells.get(c) for c in ("Consumed", "Billable", "Rate", "Total"))]
    assert blanks == [], f"spurious blank rows leaked: {[b.cells for b in blanks]}"
