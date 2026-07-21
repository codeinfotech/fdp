"""
Overlay read-model (PHASE6_VISUAL_REVIEW.md §0, §3, §4).

A DERIVED view over `DocumentResult` — NOT a schema change. The frozen §5 spine
(`ModuleResult` / `Evidence`) is untouched; this module resolves and normalizes
all geometry once, server-side, so the review frontend consumes a flat manifest
plus two byte streams (the source doc, the mask PNGs).

Invariants honored:
- **Frozen names (§5 / FORGERY_METHODS).** Tags come from `EvidenceTag`; forgery
  methods are passed through verbatim from `ModuleResult`. No method/tag literals
  are written here — `tests/test_overlay.py` guards the manifest against drift.
- **One place for coordinate math (§3).** PDF user space (origin BOTTOM-left,
  points) → 0..1 TOP-LEFT boxes, computed here and nowhere else. The frontend
  multiplies `bbox_norm` by the rendered page rect, so zoom/scale come free.
- **Pure function.** `build_overlay_manifest(DocumentResult) -> OverlayManifest`,
  no I/O — page dimensions ride on the `byte_object_range` entries (recorded by
  `pdf_structural/object_tree.py`).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from fdp.schemas.methods import EvidenceTag, ForgeryMethod
from fdp.schemas.results import DocumentResult
from fdp.synthesis.calibration import band_for
from fdp.synthesis.weights import load_weights

# §4 mapping — which §5 tags render which way.
_MASK_TAGS = frozenset({EvidenceTag.PIXEL_MASK, EvidenceTag.MASK_RATIONALE})
_BOX_TAGS = frozenset({EvidenceTag.BYTE_OBJECT_RANGE})
_FLAG_TAGS = frozenset({
    EvidenceTag.METADATA_FLAG,
    EvidenceTag.REVISION_CHAIN,
    EvidenceTag.SIGNATURE_FLAG,
})

# Only this source kind carries real text/object geometry, so only it yields
# boxes (§3). Image pages (scanned/embedded/native) render masks, never boxes.
_NATIVE_TEXT = "native_text"

# Box hygiene (why the review page saw "too many / stacked" boxes): several
# modules legitimately localize the SAME region — a single table row that trips
# two arithmetic checks yields two identical boxes; every changed object in a
# multi-object PDF edit resolves to the same guessed word box. Rendering them
# raw piles duplicate rectangles on one spot and, on a heavily-edited doc, a wall
# of them. We resolve this once, server-side, so every consumer (the shipped JS
# and any future client) sees one clean box per region:
#   - collapse boxes whose normalized coords round to the same 2-decimal key
#     (same granularity the viewer groups at) into their strongest member;
#   - keep at most _MAX_BOXES_PER_PAGE, strongest-first, so no page is a wall.
# Evidence (byte_object_range entries, arithmetic findings) is untouched in the
# DocumentResult — this trims only the DERIVED overlay view.
_BOX_ROUND = 2
_MAX_BOXES_PER_PAGE = 8
_SEV_RANK = {"likely_forged": 3, "review": 2, "clear": 1}


def _box_strength(o: "Overlay") -> tuple[int, float]:
    """Ranking key for boxes: most-severe first, then highest sub_score."""
    return (_SEV_RANK.get(o.severity, 0), o.sub_score)


def _dedupe_and_cap_boxes(overlays: list["Overlay"]) -> list["Overlay"]:
    """Collapse co-located boxes and cap per page; masks/flags pass through.

    Two box overlays are "co-located" when their `bbox_norm` rounds to the same
    2-decimal key. Each group keeps its strongest member (severity, then
    sub_score); the surviving boxes are then truncated to the strongest
    _MAX_BOXES_PER_PAGE. Non-box overlays and boxes without geometry are
    returned unchanged, preserving their original relative order.
    """
    passthrough = [o for o in overlays if not (o.kind == "box" and o.bbox_norm)]
    boxes = [o for o in overlays if o.kind == "box" and o.bbox_norm]

    groups: dict[tuple, "Overlay"] = {}
    for o in boxes:
        key = tuple(round(v, _BOX_ROUND) for v in o.bbox_norm)  # type: ignore[union-attr]
        current = groups.get(key)
        if current is None or _box_strength(o) > _box_strength(current):
            groups[key] = o

    kept = sorted(groups.values(), key=_box_strength, reverse=True)[:_MAX_BOXES_PER_PAGE]
    return passthrough + kept


class Overlay(BaseModel):
    id: str                      # stable; also the evidence-fetch key
    kind: Literal["mask", "box", "flag"]
    tag: str                     # a §5 frozen tag (EvidenceTag)
    forgery_method: str | None   # frozen verbatim string, or None for non-method signals
    module: str                  # e.g. "pdf.object_tree"
    sub_score: float
    confidence: float
    bbox_norm: list[float] | None = None  # [x0,y0,x1,y1] 0..1 TOP-LEFT; None = full-page/doc-level
    mask_url: str | None = None           # kind="mask"
    rationale: str | None = None          # MASK_RATIONALE text
    detail: dict | None = None            # metadata_flag / revision_chain / signature_flag payload
    severity: Literal["clear", "review", "likely_forged"]  # derived → overlay color


class PageOverlay(BaseModel):
    page_index: int
    source_kind: str
    width_pt: float | None = None
    height_pt: float | None = None
    raster_w: int | None = None
    raster_h: int | None = None
    page_risk: float
    page_band: str
    overlays: list[Overlay]      # masks + boxes anchored to THIS page


class OverlayManifest(BaseModel):
    job_id: str
    true_format: str | None = None
    risk_score: float | None = None
    risk_band: str | None = None
    forced_review: bool = False
    forced_review_reason: str | None = None
    pages: list[PageOverlay]
    doc_flags: list[Overlay]     # metadata/revision/signature/cross-doc/synthetic — NOT page-anchored


def _img_box_to_norm(
    coords: list | None, img_width: int | None, img_height: int | None
) -> list[float] | None:
    """Pixel-space image bbox → 0..1 TOP-LEFT (same convention as PDF boxes).

    `coords` = [x0, y0, x1, y1] in pixels, origin already top-left (no Y-flip).
    """
    if not coords or len(coords) < 4:
        return None
    if not img_width or not img_height:
        return None
    x0, y0, x1, y1 = (float(c) for c in coords[:4])
    lo_x, hi_x = sorted((x0, x1))
    lo_y, hi_y = sorted((y0, y1))
    return [lo_x / img_width, lo_y / img_height, hi_x / img_width, hi_y / img_height]


def _pdf_box_to_norm(
    coords: list | None, width_pt: float | None, height_pt: float | None
) -> list[float] | None:
    """§3 coordinate contract — PDF user space → 0..1 TOP-LEFT.

    `coords` = [x0, y0, x1, y1] in points, origin bottom-left (a PDF /Rect).
    Returns [x0n, y0n, x1n, y1n] top-left-origin, or None when geometry is
    missing/degenerate (no box can be placed). Per §3:

        x0n = x0 / W      x1n = x1 / W
        y0n = 1 - (y1 / H)   y1n = 1 - (y0 / H)   # flip Y
    """
    if not coords or len(coords) < 4:
        return None
    if not width_pt or not height_pt:
        return None
    x0, y0, x1, y1 = (float(c) for c in coords[:4])
    # A /Rect is not guaranteed lower-left→upper-right; normalize so the flip
    # below always yields top edge then bottom edge.
    lo_x, hi_x = sorted((x0, x1))
    lo_y, hi_y = sorted((y0, y1))
    w, h = float(width_pt), float(height_pt)
    return [lo_x / w, 1.0 - (hi_y / h), hi_x / w, 1.0 - (lo_y / h)]


def build_overlay_manifest(doc: DocumentResult) -> OverlayManifest:
    """Pure DocumentResult → OverlayManifest (§4). All geometry resolved here."""
    bands = load_weights().bands

    def severity(score: float | None) -> str:
        return band_for(float(score or 0.0), bands.tau_low, bands.tau_high)

    # page_index → PageOverlay scaffold. Built up-front so BYTE_OBJECT_RANGE
    # boxes can be routed by their OWN entry page (a doc-level object_tree result
    # homes on the lowest pdf page, but its entries reference their real pages).
    page_overlays: dict[int, PageOverlay] = {}
    is_native_text: dict[int, bool] = {}
    for page in doc.pages:
        page_overlays[page.page_index] = PageOverlay(
            page_index=page.page_index,
            source_kind=page.source_kind,
            page_risk=page.page_risk,
            page_band=page.page_band,
            overlays=[],
        )
        is_native_text[page.page_index] = page.source_kind == _NATIVE_TEXT

    doc_flags: list[Overlay] = []

    for page in doc.pages:
        po = page_overlays[page.page_index]
        for mi, module in enumerate(page.modules):
            ev = module.evidence
            tag = ev.tag
            sev = severity(module.sub_score)

            if tag in _MASK_TAGS:
                po.overlays.append(Overlay(
                    id=f"p{page.page_index}.{module.module}.{tag.lower()}.{mi}",
                    kind="mask", tag=tag,
                    forgery_method=module.forgery_method, module=module.module,
                    sub_score=module.sub_score, confidence=module.confidence,
                    bbox_norm=None, mask_url=ev.pixel_mask_uri,
                    rationale=ev.rationale, severity=sev,
                ))

            elif tag in _BOX_TAGS:
                for ei, entry in enumerate(ev.byte_object_range or []):
                    target = entry.get("page")
                    if target is None or target not in page_overlays:
                        continue
                    if not is_native_text.get(target):
                        continue  # boxes only meaningful on native_text (§3)
                    bbox = _pdf_box_to_norm(
                        entry.get("coords"),
                        entry.get("width_pt"),
                        entry.get("height_pt"),
                    )
                    if bbox is None:
                        continue
                    tgt = page_overlays[target]
                    if tgt.width_pt is None:  # record page rect once for the viewer
                        tgt.width_pt = float(entry["width_pt"])
                        tgt.height_pt = float(entry["height_pt"])
                    tgt.overlays.append(Overlay(
                        id=f"p{target}.{module.module}.box.{ei}",
                        kind="box", tag=tag,
                        forgery_method=module.forgery_method, module=module.module,
                        sub_score=module.sub_score, confidence=module.confidence,
                        bbox_norm=bbox, severity=sev,
                    ))

            elif tag in _FLAG_TAGS:
                detail = ev.metadata_flag or ev.revision_chain or ev.signature_flag
                doc_flags.append(Overlay(
                    id=f"doc.{module.module}.{tag.lower()}.{page.page_index}.{mi}",
                    kind="flag", tag=tag,
                    forgery_method=module.forgery_method, module=module.module,
                    sub_score=module.sub_score, confidence=module.confidence,
                    detail=detail, severity=sev,
                ))
            # RISK_SCORE-tagged per-module results (a fully-synthetic verdict)
            # are non-spatial; they surface via the synthesized doc-flag below.

    # §4: cross-document reuse → synthesized doc flag (a fraud signal in its own
    # right, not a Reference forgery method → forgery_method=None).
    cross = doc.cross_document or {}
    if (cross.get("reused_image_hits") or cross.get("duplicate_submission")):
        floor = load_weights().hard_rules.cross_doc_reuse_floor
        doc_flags.append(Overlay(
            id="doc.cross_document.reuse",
            kind="flag", tag=EvidenceTag.RISK_SCORE,
            forgery_method=None, module="synthesis.cross_document",
            sub_score=floor, confidence=1.0, detail=cross, severity=severity(floor),
        ))

    # §4: fully-synthetic verdict → synthesized doc flag. The frozen §10 method
    # name is attached only when the verdict actually suspects synthesis.
    fs = doc.fully_synthetic
    if fs:
        method = None
        if fs.get("verdict") == "fully_synthetic_suspected":
            method = (
                ForgeryMethod.FULLY_AI_GENERATED_PDF
                if doc.true_format == "application/pdf"
                else ForgeryMethod.FULLY_SYNTHETIC_DOCUMENT
            )
        aigc = float(fs.get("aigc_score") or 0.0)
        doc_flags.append(Overlay(
            id="doc.fully_synthetic.verdict",
            kind="flag", tag=EvidenceTag.RISK_SCORE,
            forgery_method=method, module="synthesis.fully_synthetic",
            sub_score=aigc, confidence=0.9, detail=fs, severity=severity(aigc),
        ))

        # Arithmetic findings with bbox → page-anchored box overlays so the
        # investigator sees exactly which value is the tampered/inconsistent one.
        # Two bbox modes: bbox_pdf (native PDF, user-space pts) and bbox_img
        # (OCR path for images, pixel space top-left) — handled uniformly here.
        arith_floor = load_weights().hard_rules.arithmetic_inconsistent_floor
        for fi, finding in enumerate(fs.get("arithmetic_findings", [])):
            pg_idx = finding.get("page", 0)
            if pg_idx not in page_overlays:
                continue

            bbox_norm: list[float] | None = None
            po = page_overlays[pg_idx]

            bbox_pdf = finding.get("bbox_pdf")
            width_pt = finding.get("width_pt")
            height_pt = finding.get("height_pt")
            if bbox_pdf and width_pt and height_pt:
                bbox_norm = _pdf_box_to_norm(bbox_pdf, width_pt, height_pt)
                if bbox_norm is not None and po.width_pt is None:
                    po.width_pt = float(width_pt)
                    po.height_pt = float(height_pt)
            else:
                bbox_img = finding.get("bbox_img")
                img_width = finding.get("img_width")
                img_height = finding.get("img_height")
                if bbox_img and img_width and img_height:
                    bbox_norm = _img_box_to_norm(bbox_img, img_width, img_height)
                    if bbox_norm is not None and po.raster_w is None:
                        po.raster_w = int(img_width)
                        po.raster_h = int(img_height)

            if bbox_norm is None:
                continue

            po.overlays.append(Overlay(
                id=f"p{pg_idx}.arithmetic.{finding['kind']}.{fi}",
                kind="box", tag=EvidenceTag.METADATA_FLAG,
                forgery_method=None, module="synthesis.arithmetic",
                sub_score=arith_floor, confidence=1.0,
                bbox_norm=bbox_norm,
                detail=finding,
                severity=severity(arith_floor),
            ))

    # Box hygiene, applied once at the funnel every box passes through: dedupe
    # co-located boxes and cap per page (see _dedupe_and_cap_boxes). Masks/flags
    # are untouched.
    for po in page_overlays.values():
        po.overlays = _dedupe_and_cap_boxes(po.overlays)

    return OverlayManifest(
        job_id=doc.job_id,
        true_format=doc.true_format,
        risk_score=doc.risk_score,
        risk_band=doc.risk_band,
        forced_review=doc.forced_review,
        forced_review_reason=doc.forced_review_reason,
        pages=[page_overlays[i] for i in sorted(page_overlays)],
        doc_flags=doc_flags,
    )


__all__ = ["Overlay", "PageOverlay", "OverlayManifest", "build_overlay_manifest"]
