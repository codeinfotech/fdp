"""
Spatial co-location & semantic gating (§10.4 add-on, deterministic).

The existing fusion (fusion.py) sums module sub_scores GLOBALLY — it has no
notion of WHERE on the page each detector fired. That lets scattered weak
signals add up, and weighs a hit on whitespace the same as one on a total. This
module adds the two dependability gates from the image-forensics design without
touching the calibrated rule core:

1. CO-LOCATION — cluster the localized regions (Evidence.regions) of the image
   detectors by spatial overlap. A cluster corroborated by ≥2 INDEPENDENT method
   families escalates; a lone method, or several correlated ones, does not.
   Independence is by family (a learned noise model and a classical noise map
   are the same family and must not double-count).

2. SEMANTIC GATING — a corroborated cluster that overlaps a high-value token
   (amount / total / date / id, recovered from OCR word boxes) is what actually
   matters in fraud; a corroborated cluster on a logo or whitespace is not.

Output feeds one new, auditable hard rule in fusion (co_located_high_value_floor)
— it never silently reweights anything. Pure functions; fully unit-testable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Which independent signal family each image module belongs to. Modules in the
# SAME family corroborate weakly (they may share failure modes); a cluster needs
# ≥2 DISTINCT families to count as independently corroborated.
_FAMILY = {
    # coefficient / blocking-grid (JPEG double-quant history)
    "jpeg.adq": "coefficient",
    "jpeg.nadq": "coefficient",
    "jpeg.bag": "coefficient",
    "jpeg.jpeg_ghost": "coefficient",
    "jpeg.catnet": "coefficient",
    # jpeg.doctamper EXCLUDED: trained on Chinese FCD documents; fires 0.80-0.90
    # on authentic JPEG receipts with dense JPEG block patterns (domain shift —
    # same failure mode as jpeg.mantranet). High sub_score + confidence on CORD
    # authentic images → false co-location when combined with jpeg.ela. Still
    # contributes to the soft aggregate (weights.yaml "Tampered text in document
    # JPEG": 0.4) and forces review when the text_tamper_trigger fires — so the
    # signal is preserved; only the hard co-location floor is gated off.
    # "jpeg.doctamper": "coefficient",
    # error-level (re-save) — its own family, weak/supporting
    "jpeg.ela": "ela",
    # sensor / noise residual (classical + learned share this family)
    "jpeg.trufor": "noise",
    "png.prnu_noiseprint": "noise",
    "png.cfa_trufor": "noise",
    # png.noise_residual EXCLUDED: hardcoded confidence=0.50 regardless of signal
    # quality; produces false clusters on authentic receipts (all text blocks have
    # slightly different noise from background). Use it for soft aggregation only.
    # contextual / duplication
    # jpeg.mantranet EXCLUDED: fires 0.97-0.99 (full-image mask) on authentic JPEG
    # receipts — inversely correlated with forgery in this domain (AUC 0.22).
    # png.mantranet retained: the JPEG anticorrelation was measured on JPEG receipts
    # (lossy, high-texture); PNG documents have different noise characteristics and
    # no DCT artifacts. No empirical evidence of the same mismatch on authentic PNGs.
    "png.mantranet": "copymove",
    "png.iml_vit": "copymove",
    "png.copy_move": "copymove",
    # png.inpainting EXCLUDED: fires on whitespace between text lines (interior
    # smooth regions) on authentic documents. Too noisy for co-location.
    # learned MLLM / diffusion rationale
    # jpeg.mllm_rationale EXCLUDED: on the mps backend this is the stub MLLM
    # (seeded by content hash, non-discriminating localization). Its mask lands
    # on the densest text region of any receipt — forged and authentic alike —
    # so it reliably clusters with DocTamper and triggers false co-location on
    # authentic docs. Same logic as the PNG exclusion below.
    # png.doctamper_textsleuth EXCLUDED: MLLM-based localization is approximate
    # (fires on all text regions of authentic receipts). Reliable at document
    # level for forcing review, but too imprecise for spatial co-location.
}

_MIN_FIRE = 0.30          # a module must actually fire to contribute a region
_MIN_CONFIDENCE = 0.50    # module confidence must meet this bar to drive co-location;
                          # low-confidence outputs (e.g. TruFor conf=0.36 on a small
                          # authentic receipt) can have inflated sub_scores and should
                          # not be allowed to trigger the co_located_high_value_floor.
_IOU_OVERLAP = 0.10       # regions overlapping at least this much cluster together
_TOKEN_OVERLAP = 0.10     # cluster↔token overlap that counts as semantic relevance

# High-value token patterns (matched against OCR word text). Kept deliberately
# narrow — these are the fields fraud actually targets.
_AMOUNT = re.compile(r"[$₹€£]|\d[\d,]*\.\d{2}\b|\b\d{1,3}(?:,\d{3})+\b")
_DATE = re.compile(r"\b\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b")
_ID = re.compile(r"\b\d{6,}\b")


@dataclass
class CoLocationResult:
    co_located_hit: bool = False          # ≥2 families on one region, any page
    high_value_hit: bool = False          # corroborated cluster on a high-value token
    clusters: list[dict] = field(default_factory=list)  # audit detail


def _iou(a: dict, b: dict) -> float:
    ix0, iy0 = max(a["x0"], b["x0"]), max(a["y0"], b["y0"])
    ix1, iy1 = min(a["x1"], b["x1"]), min(a["y1"], b["y1"])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a["x1"] - a["x0"]) * max(0.0, a["y1"] - a["y0"])
    area_b = max(0.0, b["x1"] - b["x0"]) * max(0.0, b["y1"] - b["y0"])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _overlap_frac(region: dict, token: dict) -> float:
    """Fraction of the token box covered by the region (token-relative)."""
    ix0, iy0 = max(region["x0"], token["x0"]), max(region["y0"], token["y0"])
    ix1, iy1 = min(region["x1"], token["x1"]), min(region["y1"], token["y1"])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    area_t = max(1e-9, (token["x1"] - token["x0"]) * (token["y1"] - token["y0"]))
    return inter / area_t


def _high_value_tokens(extracted: dict | None) -> list[dict]:
    """Normalized (0..1) boxes of amount/date/id tokens from OCR word boxes."""
    if not extracted:
        return []
    iw = extracted.get("img_width") or 0
    ih = extracted.get("img_height") or 0
    if not iw or not ih:
        return []
    out: list[dict] = []
    for wb in extracted.get("word_bboxes", []):
        text = str(wb.get("text", ""))
        if not (_AMOUNT.search(text) or _DATE.search(text) or _ID.search(text)):
            continue
        out.append({
            "x0": wb["x0"] / iw, "y0": wb["y0"] / ih,
            "x1": wb["x1"] / iw, "y1": wb["y1"] / ih,
        })
    return out


def _collect_regions(modules: list[dict]) -> list[dict]:
    """Regions of modules that actually fired, tagged with their family."""
    regions: list[dict] = []
    for m in modules:
        if (float(m.get("sub_score", 0.0)) < _MIN_FIRE
                or float(m.get("confidence", 0.0)) < _MIN_CONFIDENCE):
            continue
        family = _FAMILY.get(m.get("module", ""))
        if family is None:
            continue  # not a localized image detector
        ev = m.get("evidence") or {}
        for r in ev.get("regions") or []:
            regions.append({**r, "family": family, "module": m.get("module")})
    return regions


def _cluster(regions: list[dict]) -> list[list[dict]]:
    """Greedy spatial clustering by IoU overlap (union-find lite)."""
    parent = list(range(len(regions)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(regions)):
        for j in range(i + 1, len(regions)):
            if _iou(regions[i], regions[j]) >= _IOU_OVERLAP:
                parent[find(i)] = find(j)

    groups: dict[int, list[dict]] = {}
    for i, r in enumerate(regions):
        groups.setdefault(find(i), []).append(r)
    return list(groups.values())


def evaluate(
    modules_by_page: dict[int, list[dict]],
    extracted_by_page: dict[int, dict] | None = None,
) -> CoLocationResult:
    """Run co-location + semantic gating across all pages.

    modules_by_page : page_index -> list of ModuleResult dicts (model_dump).
    extracted_by_page: page_index -> ExtractedContent dict (for token boxes).
    """
    result = CoLocationResult()
    extracted_by_page = extracted_by_page or {}

    for page_idx, modules in modules_by_page.items():
        regions = _collect_regions(modules)
        if len(regions) < 2:
            continue
        tokens = _high_value_tokens(extracted_by_page.get(page_idx))
        for cluster in _cluster(regions):
            families = {r["family"] for r in cluster}
            if len(families) < 2:
                continue  # not independently corroborated → no escalation
            result.co_located_hit = True
            # Union bbox of the cluster for the semantic-overlap test + audit.
            bbox = {
                "x0": min(r["x0"] for r in cluster), "y0": min(r["y0"] for r in cluster),
                "x1": max(r["x1"] for r in cluster), "y1": max(r["y1"] for r in cluster),
            }
            on_high_value = any(_overlap_frac(bbox, t) >= _TOKEN_OVERLAP for t in tokens)
            if on_high_value:
                result.high_value_hit = True
            result.clusters.append({
                "page_index": page_idx,
                "families": sorted(families),
                "modules": sorted({r["module"] for r in cluster}),
                "bbox": {k: round(v, 4) for k, v in bbox.items()},
                "on_high_value_token": on_high_value,
            })
    return result
