"""
Fully-synthetic detection (§10.2) — and WHY it runs here, not at triage:

- Registry + arithmetic checks need the assembled, OCR'd content of the whole
  document, which only exists after the pipelines run.
- Cross-document reuse needs the corpus view, available only at aggregation.
- Running AIGC per-page at triage would duplicate GPU work before the
  document's structure (native/scanned/mixed) is known — and still miss the
  two strongest non-pixel signals above.

So SDiFL *region localization* runs inside the image pipelines (cheap to
attach to an image already being processed; the signal lands in
job.aigc_signals), while the *fully-synthetic decision* — fusing SDiFL +
registry + arithmetic — happens here (§13 discrepancy 3).
"""

from __future__ import annotations

from itertools import combinations

from fdp.synthesis.arithmetic import check_rows
from fdp.synthesis.registry_client import ProviderRegistry, get_registry
from fdp.synthesis.weights import load_weights

# Beyond this many extracted amounts the subset-sum check is skipped (the
# fixed-cap combinations scan below would explode) and arithmetic is "unknown".
_MAX_AMOUNTS = 12


def _check_arithmetic_detail(amounts: list[str]) -> tuple[bool | None, int | None]:
    """Two-pass receipt arithmetic check.

    Returns (consistent, suspicious_cents) where suspicious_cents is the
    integer-cent value of the amount that failed decomposition, or None.

    Pass 1 — the largest value (often Cash Tendered) must decompose from rest.
    Pass 2 — when pass 1 produces a clean 2-way split {A, B}, A is itself
    tested against amounts strictly below it (the "receipt total must equal the
    sum of its line items" check).  This catches the forgery where a forger
    inflates individual line items but forgets to update the stated total —
    the total then can't be explained by its surrounding amounts even though
    Cash Tendered = Total + Change still holds.
    """
    cents = []
    for a in amounts:
        try:
            cents.append(round(float(a) * 100))
        except (TypeError, ValueError):
            continue
    if len(cents) < 3 or len(cents) > _MAX_AMOUNTS:
        return None, None
    # Require the maximum extracted amount to be at least $5.00.  Very small
    # totals (< 500 cents) mean OCR only captured noise or minor fees — not
    # enough structure to make a reliable arithmetic judgement.
    if max(cents) < 500:
        return None, None

    def _first_subset(pool: list[int], target: int) -> tuple | None:
        for size in range(1, len(pool) + 1):
            for combo in combinations(pool, size):
                if sum(combo) == target:
                    return combo
        return None

    # Pass 1: the largest value must decompose from the remaining amounts.
    total = max(cents)
    rest = list(cents)
    rest.remove(total)
    primary = _first_subset(rest, total)
    if primary is None:
        return False, total

    # Pass 2: when the primary decomposition is exactly 2 elements the pattern
    # is Cash Tendered = Receipt Total + Change.  Verify that the larger element
    # (Receipt Total) can also be decomposed from amounts strictly below it.
    if len(primary) == 2:
        sub_total = max(primary)
        smaller = [c for c in cents if c < sub_total]
        if len(smaller) >= 2:
            max_possible = sum(smaller)
            if max_possible >= sub_total and _first_subset(smaller, sub_total) is None:
                return False, sub_total

    return True, None


def check_arithmetic(amounts: list[str]) -> bool | None:
    """Line items must sum to the total (§10.2.3).

    The extractor gives unlabeled amounts.  Two-pass check: (1) the largest
    value decomposes from the rest; (2) when that decomposes as exactly
    {Receipt Total, Change}, the Receipt Total must itself decompose from the
    amounts below it — catching forgeries where line items were inflated but
    the stated total was left unchanged.  Fewer than 3 amounts → None (not
    enough structure to judge — an unknown must NOT trigger the §10.4 floor).
    """
    consistent, _ = _check_arithmetic_detail(amounts)
    return consistent


def validate_providers(
    provider_ids: list[str], registry: ProviderRegistry | None = None
) -> bool | None:
    """All claimed provider IDs must exist in the registry.

    None when no provider id was extracted or every lookup was unavailable —
    absence of an NPI on a receipt is normal, not a forgery signal.
    """
    if not provider_ids:
        return None
    registry = registry or get_registry()
    lookups = [registry.provider_exists(pid) for pid in provider_ids]
    known = [r for r in lookups if r is not None]
    if not known:
        return None
    return all(known)


def evaluate(
    extracted_content: list[dict],
    aigc_signals: list[dict],
    registry: ProviderRegistry | None = None,
    *,
    born_digital_synthetic: bool = False,
) -> dict:
    """Combine the three §10.2 signals into the §5 `fully_synthetic` block."""
    config = load_weights()

    # Only pipelines in aigc_trusted_pipelines (ROADMAP C2) contribute to the
    # trust-weighted score — coverage tracking below (aigc_attempted /
    # aigc_unavailable) still looks at the FULL aigc_signals list, since
    # "did we attempt detection" is a different question from "do we trust
    # what came back".
    trusted_pipelines = set(config.forced_review.aigc_trusted_pipelines)
    signals = [
        float(s["signal"]) for s in aigc_signals
        if s.get("signal") is not None and s.get("pipeline") in trusted_pipelines
    ]
    aigc_score = max(signals) if signals else None

    # Honest AIGC reporting: SDiFL (the diffusion detector) is unavailable on
    # some backends (e.g. mps — it does not fit 16 GB) and runs as a stub there.
    # An entry with available=False means we never actually looked for AI
    # generation on that image. If EVERY collected signal was unavailable, the
    # fully-synthetic question could not be assessed — do not read it as clean.
    aigc_attempted = bool(aigc_signals)
    aigc_unavailable = aigc_attempted and not any(
        s.get("available", True) for s in aigc_signals
    )
    if not aigc_attempted:
        aigc_status = "no_image_pages"
    elif aigc_unavailable:
        aigc_status = "unavailable_on_backend"
    else:
        aigc_status = "ran"

    amounts: list[str] = []
    provider_ids: list[str] = []
    rows: list[dict] = []
    # word_bboxes collected per page for OCR-path arithmetic bbox findings.
    # Each entry: {page_index, word_bboxes: [{text, x0, y0, x1, y1}], img_width, img_height}
    word_bbox_pages: list[dict] = []
    # ROADMAP B8: per-page OCR-confidence signal for the flat-amounts fallback
    # below. Collected across pages and reduced to a min (one badly-read page
    # is enough to make the pooled amounts list untrustworthy — same "min, not
    # mean" reasoning as the row-level confidence in arithmetic.py::check_rows).
    amounts_confidence_values: list[float] = []
    for entry in extracted_content:
        amounts.extend(entry.get("amounts") or [])
        provider_ids.extend(entry.get("provider_ids") or [])
        rows.extend(entry.get("rows") or [])
        ac = entry.get("amounts_confidence")
        if ac is not None:
            amounts_confidence_values.append(ac)
        if entry.get("word_bboxes"):
            word_bbox_pages.append({
                "page_index": entry.get("page_index", 0),
                "word_bboxes": entry["word_bboxes"],
                "img_width": entry.get("img_width"),
                "img_height": entry.get("img_height"),
            })
    amounts_confidence = min(amounts_confidence_values) if amounts_confidence_values else None

    npi_valid = validate_providers(list(dict.fromkeys(provider_ids)), registry)

    # §10.2.3 — structured row-level check (PHASE7 7.1) is the real signal:
    # quantity × rate = total, non-numeric tokens, column incoherence. It only
    # speaks when there is a checkable table (`determinate`); otherwise fall back
    # to the two-pass subset-sum check on extracted amounts. An indeterminate
    # result stays None so the §10.4 floor does NOT fire on clean scans.
    arith = check_rows(rows)
    arithmetic_findings: list[dict] = []
    arithmetic_low_confidence = False
    if arith.determinate:
        arithmetic_findings = [f.model_dump() for f in arith.findings]
        # 7.3: an inconsistency seen only on low-confidence (e.g. garbled-OCR)
        # rows is NOT asserted as a hard False (which would floor at 0.6). It is
        # left indeterminate here and routed to human review by §10.5 instead, so
        # a bad scan never reads "likely_forged" on extraction noise alone.
        if not arith.consistent and arith.confidence < config.arithmetic.min_confidence:
            arithmetic_consistent = None
            arithmetic_low_confidence = True
        else:
            arithmetic_consistent = arith.consistent
    else:
        arithmetic_consistent, suspicious_cents = _check_arithmetic_detail(amounts)
        was_inconsistent = arithmetic_consistent is False
        # ROADMAP B8: this flat-amounts fallback had no OCR-confidence
        # awareness, unlike check_rows above (7.3) — on the locked PNG
        # benchmark it floored ~55 genuine SROIE receipt scans to risk 0.6
        # purely from duplicated/noisy Tesseract reads (e.g. "19.00" read
        # twice) that can't subset-sum against a real Cash-Tendered value.
        # Mirror the rows-path guard: an inconsistency built from
        # low-confidence OCR is not asserted as a hard False (which floors);
        # it is left indeterminate and routed to human review by §10.5
        # instead. Findings still emit below as evidence regardless — only
        # the boolean verdict downgrades.
        #
        # Confidence alone is NOT enough: a fit-pool measurement (159
        # forged|png|born_digital docs, never the locked benchmark) showed
        # confidence-only gating suppresses 38 of 45 genuine subset-sum-
        # detected forgeries on that stratum — OCR confidence in that
        # 0.3-0.5 range is not source-selective for authenticity. Duplicate
        # amounts (>=1 value appearing more than once) IS the diagnosed
        # mechanism for the false floor (PNG_BELOW_CHANCE_DIAGNOSIS.md §4)
        # and, empirically, the corroborating signal that recovers all 38 —
        # see weights.yaml's arithmetic.duplicate_ratio_threshold comment.
        n_amounts = len(amounts)
        duplicate_ratio = (
            1 - (len(set(amounts)) / n_amounts) if n_amounts else 0.0
        )
        if (was_inconsistent and amounts_confidence is not None
                and amounts_confidence < config.arithmetic.min_confidence
                and duplicate_ratio >= config.arithmetic.duplicate_ratio_threshold):
            arithmetic_consistent = None
            arithmetic_low_confidence = True
        # When the OCR-path check detects a mismatch and we have word-level
        # bounding boxes, emit findings that the overlay can render as boxes over
        # the specific amounts that can't be explained by their surrounding values.
        if was_inconsistent and suspicious_cents is not None:
            suspicious_str = f"{suspicious_cents / 100:.2f}"
            for page_info in word_bbox_pages:
                img_w = page_info.get("img_width")
                img_h = page_info.get("img_height")
                for wb in page_info.get("word_bboxes", []):
                    try:
                        wb_cents = round(float(
                            wb["text"].strip().lstrip("$€£₹").replace(",", "")
                        ) * 100)
                    except (ValueError, KeyError):
                        continue
                    if abs(wb_cents - suspicious_cents) < 1:
                        arithmetic_findings.append({
                            "kind": "subtotal_mismatch",
                            "page": page_info["page_index"],
                            "row_label": None,
                            "claimed": suspicious_str,
                            "expected": None,
                            "check": (
                                f"stated total {suspicious_str} cannot be decomposed "
                                "from the surrounding line-item amounts"
                            ),
                            "bbox_img": [
                                int(wb["x0"]), int(wb["y0"]),
                                int(wb["x1"]), int(wb["y1"]),
                            ],
                            "img_width": img_w,
                            "img_height": img_h,
                        })

    # Transparent decision rule (auditable, like fusion): registry failure is
    # the Reference's most reliable single signal; otherwise require diffusion
    # signature AND broken internals before calling a document born-synthetic.
    aigc_high = aigc_score is not None and aigc_score >= config.forced_review.aigc_trigger
    verdict_basis: str | None = None
    if npi_valid is False:
        verdict = "fully_synthetic_suspected"
        verdict_basis = "provider registry lookup failed (most reliable signal)"
    elif aigc_high and arithmetic_consistent is False:
        verdict = "fully_synthetic_suspected"
        verdict_basis = "diffusion-signature (SDiFL) AND arithmetic inconsistency"
    elif born_digital_synthetic:
        # Born-digital path: generation engine + synthetic fonts (no image AIGC
        # available; NPI absent; arithmetic consistent). The corroboration guard
        # (engine + font tell) is enforced in synthesis._born_digital_synthetic().
        verdict = "fully_synthetic_suspected"
        verdict_basis = (
            "born-digital generation engine + synthetic fonts "
            "(no brand/letterhead identity; renderer-default or unembedded Type0)"
        )
    elif aigc_score is None and npi_valid is None and arithmetic_consistent is None:
        verdict = "indeterminate"
        if aigc_unavailable:
            verdict_basis = (
                "AIGC/diffusion detector (SDiFL) unavailable on this backend — "
                "fully-synthetic origin could not be assessed"
            )
    else:
        verdict = "not_fully_synthetic"
        if aigc_unavailable:
            # Other signals exist (e.g. valid NPI, consistent arithmetic) but the
            # diffusion detector still did not run — say so, don't imply we cleared
            # the image of AI generation.
            verdict_basis = (
                "registry/arithmetic only — AIGC/diffusion detector (SDiFL) "
                "unavailable on this backend, AI generation not assessed"
            )

    return {
        "aigc_score": aigc_score,
        "aigc_status": aigc_status,
        "npi_valid": npi_valid,
        "arithmetic_consistent": arithmetic_consistent,
        # PHASE7 7.2 — the self-justifying findings carried in the unfrozen
        # fully_synthetic dict (row_label / claimed / expected / check / page),
        # no coordinates. The review UI renders these as the FindingsPanel.
        "arithmetic_findings": arithmetic_findings,
        # PHASE7 7.3 — set when an inconsistency was downweighted for low
        # extraction confidence; §10.5 turns this into a forced review.
        "arithmetic_low_confidence": arithmetic_low_confidence,
        "verdict": verdict,
        "verdict_basis": verdict_basis,
    }
