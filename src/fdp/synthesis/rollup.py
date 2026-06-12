"""
Per-page → document rollup (§10.3) — worst-case escalation.

WHY WORST-CASE, NOT MEAN: in fraud, a single altered field on a single page
makes the whole document fraudulent. Averaging would let one forged page hide
behind many clean ones — a 50-page policy doc with one doctored invoice page
must NOT score as 49/50 clean. So the document risk is a monotone aggregate
DOMINATED BY THE MAX page risk: it equals the worst page, plus a small bonus
when other pages corroborate, and can never fall below the worst page. The
headline band is the most severe page band. The full per-page breakdown is
always retained in pages[] for the investigator.
"""

from __future__ import annotations

from fdp.schemas.results import ModuleResult, PageResult
from fdp.synthesis.calibration import band_for, calibrate
from fdp.synthesis.fusion import soft_aggregate
from fdp.synthesis.weights import FusionConfig, load_weights

# Severity order for "most severe page band wins".
_BAND_SEVERITY = {"clear": 0, "review": 1, "likely_forged": 2}

# How much corroboration from the other pages can add on top of the max
# (kept small so the max stays dominant).
_CORROBORATION_WEIGHT = 0.1


def build_pages(
    module_results: list[dict],
    routing_plan: dict | None,
    config: FusionConfig | None = None,
) -> list[PageResult]:
    """Group ModuleResults into PageResults with per-page risk and band.

    Document-level PDF modules persist with page_index=None; they attach to
    the lowest pdf-routed page (matching the §5 example, where xref/signature
    results appear on page 0).
    """
    config = config or load_weights()
    entries = (routing_plan or {}).get("entries", [])

    # page_index -> source_kind from the routing plan; embedded-image handoffs
    # from a native page keep that page's original source_kind.
    source_kinds: dict[int, str] = {}
    for e in entries:
        source_kinds.setdefault(e["page_index"], e["source_kind"])

    pdf_pages = [e["page_index"] for e in entries if e["target_pipeline"] == "pdf"]
    doc_level_home = min(pdf_pages) if pdf_pages else min(source_kinds, default=0)

    by_page: dict[int, list[dict]] = {}
    for m in module_results:
        page = m.get("page_index")
        if page is None:
            page = doc_level_home
            m = {**m, "page_index": page}
        by_page.setdefault(page, []).append(m)
    for page in source_kinds:  # pages routed but yielding no results still appear
        by_page.setdefault(page, [])

    pages: list[PageResult] = []
    for page_index in sorted(by_page):
        modules = by_page[page_index]
        raw, _confidence = soft_aggregate(modules, config)
        page_risk = calibrate(raw, config.calibration_curve)
        pages.append(PageResult(
            page_index=page_index,
            source_kind=source_kinds.get(page_index, "native_image"),  # type: ignore[arg-type]
            modules=[ModuleResult.model_validate(m) for m in modules],
            page_risk=page_risk,
            page_band=band_for(  # type: ignore[arg-type]
                page_risk, config.bands.tau_low, config.bands.tau_high
            ),
        ))
    return pages


def rollup_raw_risk(module_results_by_page: dict[int, list[dict]],
                    config: FusionConfig | None = None) -> float:
    """Document-level RAW soft score: worst-case escalation over per-page soft
    aggregates (pre-calibration — calibration and hard rules are applied once,
    at the document level, by fusion.fuse)."""
    config = config or load_weights()
    page_scores = [
        soft_aggregate(mods, config)[0]
        for mods in module_results_by_page.values()
        if mods
    ]
    if not page_scores:
        return 0.0
    worst_idx = max(range(len(page_scores)), key=page_scores.__getitem__)
    worst = page_scores[worst_idx]
    others = [s for i, s in enumerate(page_scores) if i != worst_idx]
    mean_others = sum(others) / len(others) if others else 0.0
    # Dominated by the max: corroboration from other pages adds at most a
    # small, bounded bonus; the result is monotone and never below the max.
    return min(1.0, worst + _CORROBORATION_WEIGHT * mean_others * worst)


def most_severe_band(pages: list[PageResult]) -> str:
    if not pages:
        return "clear"
    return max((p.page_band for p in pages), key=lambda b: _BAND_SEVERITY[b])
