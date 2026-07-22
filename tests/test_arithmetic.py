"""
PHASE 7.1 — arithmetic checker + fusion floor (Change A: flag it).

Covers:
  - check_rows on the real tampered Azure invoice → inconsistent + ≥3 findings
    (two row mismatches + the non-numeric "6ffuy.00" token), clean control row
    NOT flagged.
  - synthetic clean / non-numeric / negative cases (deterministic).
  - the §10.4 fusion floor fires on `False`, not on `None`/`True`.
  - fully_synthetic.evaluate populates arithmetic_consistent from the rows.

Scope 7.1 only: no ModuleResult/Evidence changes, no forgery-method literals,
no findings panel (7.2).
"""
from __future__ import annotations

import pathlib

import pytest

from fdp.pipelines.common.content_extract import extract_content
from fdp.synthesis.arithmetic import ArithmeticResult, check_rows
from fdp.synthesis.fully_synthetic import evaluate
from fdp.synthesis.fusion import fuse
from fdp.synthesis.weights import load_weights

FIXTURES = pathlib.Path(__file__).parent / "fixtures"
TAMPERED = FIXTURES / "tampered43.pdf"
CONFIG = load_weights()


def _row(**cells) -> dict:
    return {"cells": cells, "page": 0}


# --------------------------------------------------------------------------- #
# checker — synthetic (deterministic)
# --------------------------------------------------------------------------- #
def test_clean_table_is_consistent():
    rows = [
        _row(Item="Widget", Qty="2", Rate="10.00", Total="20.00"),
        _row(Item="Gadget", Qty="3", Rate="5.00", Total="15.00"),
    ]
    res = check_rows(rows)
    assert res.consistent is True
    assert res.determinate is True
    assert res.findings == []


def test_row_mismatch_detected_with_argument():
    rows = [_row(Item="X", Qty="9", Rate="41.61", Total="37004.49")]
    res = check_rows(rows)
    assert res.consistent is False
    (f,) = [x for x in res.findings if x.kind == "row_mismatch"]
    assert f.claimed == "37004.49"
    assert f.expected == "374.49"          # 9 × 41.61
    assert f.check == "9.00 × 41.61"
    assert f.row_label == "X"


def test_nonnumeric_token_detected():
    # a numeric column is established by the majority of its cells; one tampered
    # token among them ("6ffuy.00") is the unambiguous catch.
    rows = [
        _row(Item="A", Qty="1", Rate="5.00", Total="5.00"),
        _row(Item="B", Qty="6ffuy.00", Rate="5.00", Total="5.00"),
        _row(Item="C", Qty="2", Rate="5.00", Total="10.00"),
    ]
    res = check_rows(rows)
    bad = [f for f in res.findings if f.kind == "nonnumeric_token"]
    assert bad and bad[0].claimed == "6ffuy.00"
    assert res.consistent is False


def test_row_merge_artifact_not_flagged():
    """ROADMAP 2026-07-21: row-clustering can glue an unrelated trailing phrase
    onto an otherwise cleanly-read number (e.g. a "Total" column cell reading
    "18644.00 Authorized Signatory" because a signature-block label sat on the
    same OCR line). This is an extraction artifact, not a forgery signal —
    surfaced once PaddleOCR started reading such lines cleanly enough for the
    clustering heuristic to assemble a coherent (but wrong) cell; Tesseract's
    garbled reads on the same documents never triggered this at all."""
    rows = [
        _row(Item="A", Qty="1", Rate="5.00", Total="5.00"),
        _row(Item="B", Qty="1", Rate="5.00", Total="18644.00 Authorized Signatory"),
        _row(Item="C", Qty="2", Rate="5.00", Total="10.00"),
    ]
    res = check_rows(rows)
    assert res.consistent is True
    assert res.findings == []


def test_row_merge_artifact_reversed_order_not_flagged():
    rows = [
        _row(Item="A", Qty="1", Rate="5.00", Total="5.00"),
        _row(Item="B", Qty="1", Rate="5.00", Total="Authorized Signatory 18644.00"),
        _row(Item="C", Qty="2", Rate="5.00", Total="10.00"),
    ]
    res = check_rows(rows)
    assert res.consistent is True
    assert res.findings == []


def test_genuine_digit_corruption_still_flagged():
    """Regression guard: the row-merge-artifact exemption must not weaken
    detection of real OCR digit corruption, where letters sit INSIDE the
    numeric token (not as a separate trailing word) — this is exactly the
    existing test_nonnumeric_token_detected case, re-asserted here to pin
    that the new exemption doesn't touch it."""
    rows = [
        _row(Item="A", Qty="1", Rate="5.00", Total="5.00"),
        _row(Item="B", Qty="6ffuy.00", Rate="5.00", Total="5.00"),
        _row(Item="C", Qty="2", Rate="5.00", Total="10.00"),
    ]
    res = check_rows(rows)
    bad = [f for f in res.findings if f.kind == "nonnumeric_token"]
    assert bad and bad[0].claimed == "6ffuy.00"
    assert res.consistent is False


def test_two_numeric_tokens_in_one_cell_still_flagged():
    """Two glued numbers (no real word) is a different shape from the
    merge-artifact pattern and must still be caught: it doesn't match a
    single-number-plus-word-phrase exemption."""
    from fdp.synthesis.arithmetic import _is_row_merge_artifact
    assert _is_row_merge_artifact("19.00 25.00") is False


def test_summary_row_label_not_flagged():
    """ROADMAP 2026-07-21: a receipt's Subtotal/Tax/Total breakdown block sits
    outside the main line-item table with its own label:value layout; when a
    label like "Subtotal:" or "GST@5%:" lands in the main table's numeric
    column by x-position proximity, it must not read as digit corruption —
    it has no digit run at all, so it was never an attempted amount."""
    rows = [
        _row(Item="A", Qty="1", Rate="5.00", Total="5.00"),
        _row(Item="B", Qty="1", Rate="Subtotal:", Total="5.00"),
        _row(Item="C", Qty="1", Rate="GST@5%:", Total="5.00"),
        _row(Item="D", Qty="1", Rate="TOTAL:", Total="5.00"),
        _row(Item="E", Qty="2", Rate="5.00", Total="10.00"),
    ]
    res = check_rows(rows)
    assert res.consistent is True
    assert res.findings == []


def test_genuine_corruption_keeps_digit_run_still_flagged():
    """Regression guard: the amount-shape gate must not swallow real
    corruption — '6ffuy.00' and a letter-for-zero substitution ('1O5.00')
    both keep a decimal-cents pattern and must stay flagged."""
    from fdp.synthesis.arithmetic import _is_summary_row_label
    assert _is_summary_row_label("6ffuy.00") is False
    assert _is_summary_row_label("1O5.00") is False


def test_double_digit_gst_rate_not_flagged():
    """India's GST slabs go up to 28% — a naive 2+ digit-run threshold would
    false-match "12" in "GST@12%:" as amount-shaped. The threshold is 3+
    digits specifically so every real slab (5/12/18/28%) is exempted."""
    from fdp.synthesis.arithmetic import _is_summary_row_label
    for rate in ("GST@5%:", "GST@12%:", "GST@18%:", "GST@28%:"):
        assert _is_summary_row_label(rate) is True, rate


def test_negative_value_is_column_incoherent():
    rows = [_row(Item="X", Qty="-2", Rate="5.00", Total="-10.00")]  # -2×5 = -10
    res = check_rows(rows)
    kinds = [f.kind for f in res.findings]
    assert "column_incoherent" in kinds      # negatives, not a mismatch
    assert "row_mismatch" not in kinds


def test_empty_rows_are_indeterminate():
    res = check_rows([])
    assert res.determinate is False          # → must NOT floor
    assert isinstance(res, ArithmeticResult)


def test_no_numeric_columns_is_indeterminate():
    res = check_rows([_row(A="foo", B="bar")])
    assert res.determinate is False


# --------------------------------------------------------------------------- #
# checker — the real tampered invoice
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not TAMPERED.exists(), reason="tampered43.pdf not present")
def test_real_invoice_flagged_with_three_findings():
    rows = extract_content(TAMPERED.read_bytes(), "application/pdf").rows
    res = check_rows(rows)
    assert res.consistent is False
    assert res.determinate is True
    assert len(res.findings) >= 3            # 2 mismatches + ≥1 nonnumeric token

    mism = {f.row_label: f for f in res.findings if f.kind == "row_mismatch"}
    e2s = next(v for k, v in mism.items() if "Standard_E2s_v3" in (k or ""))
    assert (e2s.claimed, e2s.expected, e2s.check) == ("37004.49", "374.49", "9.00 × 41.61")
    e4s = next(v for k, v in mism.items() if "Standard_E4s_v3" in (k or ""))
    assert (e4s.claimed, e4s.expected, e4s.check) == ("24019.69", "249.69", "3.00 × 83.23")

    # the non-numeric token is caught
    assert any(f.kind == "nonnumeric_token" and "6ffuy.00" in f.claimed
               for f in res.findings)

    # the genuinely-consistent control row is NOT a mismatch
    assert not any("Standard_E32s_v3" in (f.row_label or "")
                   and f.kind == "row_mismatch" for f in res.findings)


@pytest.mark.skipif(not TAMPERED.exists(), reason="tampered43.pdf not present")
def test_pdf_text_path_has_no_amounts_confidence_signal():
    """ROADMAP B8: amounts_confidence is a None on the native-PDF-text path —
    there is no OCR uncertainty to report, and B8's gate must not fire
    without a real confidence signal (see
    test_flat_amounts_mismatch_without_confidence_signal_still_floors)."""
    content = extract_content(TAMPERED.read_bytes(), "application/pdf")
    assert content.amounts_confidence is None


# --------------------------------------------------------------------------- #
# fusion floor — fires on False, not on None/True
# --------------------------------------------------------------------------- #
def _fuse(arith):
    return fuse(
        raw_soft=0.0, aggregate_confidence=1.0,
        signature_authentic=False, npi_valid=None,
        arithmetic_consistent=arith, cross_doc_reuse=False, config=CONFIG,
    )


def test_floor_fires_only_on_false():
    floor = CONFIG.hard_rules.arithmetic_inconsistent_floor
    assert _fuse(False).risk_score >= floor          # inconsistent → floor
    assert _fuse(None).risk_score < floor            # indeterminate → no floor
    assert _fuse(True).risk_score < floor            # consistent → no floor
    assert _fuse(False).risk_band != "clear"         # band escalates


# --------------------------------------------------------------------------- #
# evaluate() populates arithmetic_consistent from rows (was always None before)
# --------------------------------------------------------------------------- #
def test_evaluate_populates_arithmetic_from_rows():
    tampered = [{"rows": [_row(Item="X", Qty="9", Rate="41.61", Total="37004.49")]}]
    assert evaluate(tampered, [])["arithmetic_consistent"] is False

    clean = [{"rows": [_row(Item="X", Qty="2", Rate="10.00", Total="20.00")]}]
    assert evaluate(clean, [])["arithmetic_consistent"] is True

    # no rows, no amounts → indeterminate (None), so the floor won't fire
    assert evaluate([{"amounts": []}], [])["arithmetic_consistent"] is None


# --------------------------------------------------------------------------- #
# 7.2 — findings surfaced in the fully_synthetic dict (the FindingsPanel data)
# --------------------------------------------------------------------------- #
def test_evaluate_carries_arithmetic_findings():
    tampered = [{"rows": [
        _row(Item="A", Qty="9", Rate="41.61", Total="37004.49"),
        _row(Item="B", Qty="3", Rate="83.23", Total="24019.69"),
    ]}]
    out = evaluate(tampered, [])
    findings = out["arithmetic_findings"]
    assert len(findings) >= 2
    f = findings[0]
    assert {"kind", "page", "row_label", "claimed", "expected", "check"} <= set(f)
    # clean doc → empty findings list (panel shows nothing)
    assert evaluate([{"rows": [_row(Item="X", Qty="2", Rate="10.00", Total="20.00")]}],
                    [])["arithmetic_findings"] == []


# --------------------------------------------------------------------------- #
# 7.3 — tolerance (rounding) + OCR-confidence routing
# --------------------------------------------------------------------------- #
def test_rounding_within_tolerance_is_consistent():
    # 3 × 33.33 = 99.99, claimed 100.00 — a 0.01 rounding gap, not tampering.
    res = check_rows([_row(Item="X", Qty="3", Rate="33.33", Total="100.00")])
    assert res.consistent is True
    assert res.findings == []


def test_low_confidence_mismatch_does_not_hard_floor():
    # same mismatch, but the row came from a garbled OCR scan (low confidence):
    # evaluate must NOT assert a hard False (which floors at 0.6) — it routes to
    # review instead (arithmetic_consistent=None, low_confidence flag set).
    low = [{"rows": [{"cells": {"Item": "X", "Qty": "9", "Rate": "41.61",
                                "Total": "37004.49"}, "page": 0, "confidence": 0.2}]}]
    out = evaluate(low, [])
    assert out["arithmetic_consistent"] is None        # not False → no hard floor
    assert out["arithmetic_low_confidence"] is True
    assert out["arithmetic_findings"]                  # still surfaced for the panel

    # the floor stays off for the indeterminate result
    assert _fuse(out["arithmetic_consistent"]).risk_score < \
        CONFIG.hard_rules.arithmetic_inconsistent_floor


def test_high_confidence_mismatch_still_hard_floors():
    high = [{"rows": [{"cells": {"Item": "X", "Qty": "9", "Rate": "41.61",
                                 "Total": "37004.49"}, "page": 0, "confidence": 1.0}]}]
    out = evaluate(high, [])
    assert out["arithmetic_consistent"] is False
    assert out["arithmetic_low_confidence"] is False


def test_forced_review_on_low_confidence_arithmetic():
    from fdp.synthesis import _forced_review
    forced, reason = _forced_review([], [], 1.0, arithmetic_low_confidence=True)
    assert forced is True
    assert "low-confidence extraction" in reason


# --------------------------------------------------------------------------- #
# ROADMAP B8 — OCR-confidence routing for the FLAT-AMOUNTS fallback
# (`_check_arithmetic_detail`, used when check_rows(rows) is NOT determinate —
# no table/rows). Same review-not-floor bias as 7.3 above, ported to the
# subset-sum path, which previously had no confidence awareness at all.
#
# The gate requires BOTH low confidence AND a corroborating duplicate-amounts
# ratio (weights.yaml's arithmetic.duplicate_ratio_threshold) — confidence
# alone is not source-selective (a fit-pool measurement found it suppresses
# 38/45 genuine forgeries on the forged|png|born_digital stratum; see the
# comment in weights.yaml and fully_synthetic.py for the full writeup).
# --------------------------------------------------------------------------- #

# The real X00016469620.png reads (docs/audit/PNG_BELOW_CHANCE_DIAGNOSIS.md
# §4) — max=$50.00 can't decompose from the noisy, duplicated rest.
# dup_ratio = 1 - 7/10 = 0.30 (>= the 0.30 threshold).
_DUPLICATE_BROKEN_AMOUNTS = ["19.00", "19.00", "8.02", "8.02", "3.02", "3.02",
                             "3.88", "0.02", "50.00", "16.10"]
# max=35.00, rest={10.00, 20.00} sums to 30.00 != 35.00 -> no valid decomposition.
# No duplicates (dup_ratio=0.00) — shaped like the forged-stratum false
# negatives the duplicate-ratio requirement exists to prevent.
_NO_DUPLICATE_BROKEN_AMOUNTS = ["10.00", "20.00", "35.00"]


def test_low_confidence_flat_amounts_mismatch_does_not_hard_floor():
    low = [{"page_index": 0, "amounts": _DUPLICATE_BROKEN_AMOUNTS,
            "amounts_confidence": 0.2}]  # below min_confidence (0.50)
    out = evaluate(low, [])
    assert out["arithmetic_consistent"] is None        # not False -> no hard floor
    assert out["arithmetic_low_confidence"] is True
    assert _fuse(out["arithmetic_consistent"]).risk_score < \
        CONFIG.hard_rules.arithmetic_inconsistent_floor


def test_high_confidence_flat_amounts_mismatch_still_hard_floors():
    high = [{"page_index": 0, "amounts": _DUPLICATE_BROKEN_AMOUNTS,
             "amounts_confidence": 0.95}]
    out = evaluate(high, [])
    assert out["arithmetic_consistent"] is False
    assert out["arithmetic_low_confidence"] is False
    assert _fuse(out["arithmetic_consistent"]).risk_score >= \
        CONFIG.hard_rules.arithmetic_inconsistent_floor


def test_low_confidence_but_no_duplication_still_hard_floors():
    """Regression guard for the forged|png|born_digital fit-pool finding:
    low OCR confidence alone must NOT downgrade the verdict — duplication is
    a required corroborating signal, not an optional one. Without it, a
    genuinely tampered document whose OCR just happens to read low-confidence
    (common on rendered claim images, unrelated to authenticity) would be
    incorrectly routed away from the hard floor."""
    low_no_dup = [{"page_index": 0, "amounts": _NO_DUPLICATE_BROKEN_AMOUNTS,
                   "amounts_confidence": 0.2}]
    out = evaluate(low_no_dup, [])
    assert out["arithmetic_consistent"] is False
    assert out["arithmetic_low_confidence"] is False


def test_flat_amounts_mismatch_without_confidence_signal_still_floors():
    """Regression guard: when no OCR-confidence signal is available at all
    (e.g. the native-PDF-text path, or a legacy extracted_content entry with
    no `amounts_confidence` key), the flat-amounts fallback must behave
    exactly as it did before B8 — the floor still fires. B8 only adds a gate
    when it HAS a confidence reading to distrust; it must never invent
    leniency where there is none."""
    no_signal = [{"page_index": 0, "amounts": _DUPLICATE_BROKEN_AMOUNTS}]
    out = evaluate(no_signal, [])
    assert out["arithmetic_consistent"] is False
    assert out["arithmetic_low_confidence"] is False
