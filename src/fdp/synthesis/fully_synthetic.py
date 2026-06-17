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


def check_arithmetic(amounts: list[str]) -> bool | None:
    """Line items must sum to the total (§10.2.3).

    The extractor gives unlabeled amounts, so "the total" is taken to be the
    largest value and the document is internally consistent if ANY subset of
    the remaining amounts sums to it (covers items→subtotal, subtotal+tax→total,
    duplicated totals). Fewer than 3 amounts → None (not enough structure to
    judge — an unknown must NOT trigger the §10.4 inconsistency floor).
    """
    cents = []
    for a in amounts:
        try:
            cents.append(round(float(a) * 100))
        except (TypeError, ValueError):
            continue
    if len(cents) < 3 or len(cents) > _MAX_AMOUNTS:
        return None

    total = max(cents)
    rest = list(cents)
    rest.remove(total)
    for size in range(1, len(rest) + 1):
        for combo in combinations(rest, size):
            if sum(combo) == total:
                return True
    return False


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
) -> dict:
    """Combine the three §10.2 signals into the §5 `fully_synthetic` block."""
    config = load_weights()

    signals = [
        float(s["signal"]) for s in aigc_signals
        if s.get("signal") is not None
    ]
    aigc_score = max(signals) if signals else None

    amounts: list[str] = []
    provider_ids: list[str] = []
    rows: list[dict] = []
    for entry in extracted_content:
        amounts.extend(entry.get("amounts") or [])
        provider_ids.extend(entry.get("provider_ids") or [])
        rows.extend(entry.get("rows") or [])

    npi_valid = validate_providers(list(dict.fromkeys(provider_ids)), registry)

    # §10.2.3 — structured row-level check (PHASE7 7.1) is the real signal:
    # quantity × rate = total, non-numeric tokens, column incoherence. It only
    # speaks when there is a checkable table (`determinate`); otherwise fall back
    # to the flat subset-sum heuristic on extracted amounts. An indeterminate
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
        arithmetic_consistent = check_arithmetic(amounts)

    # Transparent decision rule (auditable, like fusion): registry failure is
    # the Reference's most reliable single signal; otherwise require diffusion
    # signature AND broken internals before calling a document born-synthetic.
    aigc_high = aigc_score is not None and aigc_score >= config.forced_review.aigc_trigger
    if npi_valid is False:
        verdict = "fully_synthetic_suspected"
    elif aigc_high and arithmetic_consistent is False:
        verdict = "fully_synthetic_suspected"
    elif aigc_score is None and npi_valid is None and arithmetic_consistent is None:
        verdict = "indeterminate"
    else:
        verdict = "not_fully_synthetic"

    return {
        "aigc_score": aigc_score,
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
    }
