"""
Box hygiene for the overlay read-model (synthesis/overlay.py).

The review page was showing "too many / stacked" boxes: several modules
legitimately localize the SAME region (a table row that trips two arithmetic
checks; every changed object in a multi-object PDF edit resolving to the same
guessed word), and nothing bounded the count. `build_overlay_manifest` now
collapses co-located boxes and caps per page. These tests pin that behavior.
"""

from __future__ import annotations

from datetime import datetime, timezone

from fdp.schemas.methods import EvidenceTag, ForgeryMethod
from fdp.schemas.results import DocumentResult
from fdp.synthesis.overlay import (
    _MAX_BOXES_PER_PAGE,
    Overlay,
    _dedupe_and_cap_boxes,
    build_overlay_manifest,
)

W_PT, H_PT = 612.0, 792.0


def _box_mod(entries: list[dict], *, sub_score: float = 0.7) -> dict:
    return {
        "module": "pdf.object_tree",
        "forgery_method": ForgeryMethod.DIRECT_OBJECT_EDITING,
        "pipeline": "pdf",
        "page_index": 0,
        "sub_score": sub_score,
        "confidence": 0.95,
        "deterministic": True,
        "error": None,
        "evidence": {"tag": EvidenceTag.BYTE_OBJECT_RANGE, "byte_object_range": entries},
    }


def _native_page(modules: list[dict], *, page_index: int = 0) -> dict:
    return {
        "page_index": page_index,
        "source_kind": "native_text",
        "page_risk": 0.7,
        "page_band": "review",
        "modules": modules,
    }


def _doc(pages: list[dict], **extra) -> DocumentResult:
    base = {
        "job_id": "doc_boxtest",
        "status": "needs_review",
        "true_format": "application/pdf",
        "pages": pages,
        "forced_review": False,
        "evidence_index": {},
        "audit_ref": "audit_doc_boxtest_root",
        "created_at": datetime.now(timezone.utc),
    }
    base.update(extra)
    return DocumentResult(**base)


def _entry(coords: list[float], obj_id: int) -> dict:
    return {
        "obj_id": obj_id, "page": 0, "byte_start": 0, "byte_end": 1,
        "coords": coords, "width_pt": W_PT, "height_pt": H_PT,
    }


def _page_boxes(doc: DocumentResult, page_index: int = 0):
    m = build_overlay_manifest(doc)
    page = next(p for p in m.pages if p.page_index == page_index)
    return [o for o in page.overlays if o.kind == "box"]


def test_colocated_boxes_collapse_to_one():
    """Two changed objects resolving to the same /Rect → a single rendered box."""
    same = [100.0, 700.0, 260.0, 720.0]
    doc = _doc([_native_page([_box_mod([_entry(same, 47), _entry(same, 48)])])])
    boxes = _page_boxes(doc)
    assert len(boxes) == 1, [b.bbox_norm for b in boxes]


def _box(bbox: list[float], *, severity: str = "review", sub_score: float = 0.6) -> Overlay:
    return Overlay(
        id=f"b{bbox}", kind="box", tag=EvidenceTag.BYTE_OBJECT_RANGE,
        forgery_method=ForgeryMethod.DIRECT_OBJECT_EDITING, module="pdf.object_tree",
        sub_score=sub_score, confidence=0.9, bbox_norm=bbox, severity=severity,
    )


def test_near_identical_boxes_collapse_at_two_decimals():
    """Boxes agreeing to 2 decimals are one region to the viewer (helper-level)."""
    a = _box([0.162, 0.093, 0.422, 0.113])
    b = _box([0.164, 0.091, 0.424, 0.112])  # same 2-decimal key as a (mid-cell)
    out = _dedupe_and_cap_boxes([a, b])
    assert len([o for o in out if o.kind == "box"]) == 1


def test_distinct_regions_are_kept_separate():
    """Genuinely different regions must NOT be merged."""
    top = [100.0, 740.0, 260.0, 760.0]
    bottom = [100.0, 60.0, 260.0, 80.0]
    doc = _doc([_native_page([_box_mod([_entry(top, 47), _entry(bottom, 48)])])])
    assert len(_page_boxes(doc)) == 2


def test_box_count_capped_per_page():
    """A heavily-edited page must never render a wall of boxes."""
    # 20 distinct regions marching down the page.
    entries = [
        _entry([100.0, float(40 + i * 30), 260.0, float(58 + i * 30)], 100 + i)
        for i in range(20)
    ]
    doc = _doc([_native_page([_box_mod(entries)])])
    boxes = _page_boxes(doc)
    assert len(boxes) == _MAX_BOXES_PER_PAGE


def test_cap_keeps_the_strongest_boxes():
    """When capping, the highest-severity/sub_score boxes survive."""
    weak = [
        _box_mod([_entry([100.0, float(40 + i * 30), 260.0, float(58 + i * 30)], 200 + i)],
                 sub_score=0.30)
        for i in range(_MAX_BOXES_PER_PAGE)
    ]
    strong_coords = [100.0, 700.0, 260.0, 720.0]
    strong = _box_mod([_entry(strong_coords, 999)], sub_score=0.95)
    doc = _doc([_native_page(weak + [strong])])
    boxes = _page_boxes(doc)
    assert len(boxes) == _MAX_BOXES_PER_PAGE
    # the strong region survived the cap
    keys = {tuple(round(v, 2) for v in b.bbox_norm) for b in boxes}
    strong_key = tuple(round(v, 2) for v in (
        strong_coords[0] / W_PT, 1 - strong_coords[3] / H_PT,
        strong_coords[2] / W_PT, 1 - strong_coords[1] / H_PT))
    assert strong_key in keys


def test_masks_and_flags_are_not_touched():
    """Dedup/cap is box-only; masks (image page) and flags pass through."""
    image_page = {
        "page_index": 1, "source_kind": "embedded_image",
        "page_risk": 0.8, "page_band": "likely_forged",
        "modules": [
            {
                "module": "jpeg.catnet",
                "forgery_method": ForgeryMethod.DIRECT_PIXEL_EDIT_RESAVE,
                "pipeline": "jpeg", "page_index": 1, "sub_score": 0.8,
                "confidence": 0.7, "deterministic": False, "error": None,
                "evidence": {"tag": EvidenceTag.PIXEL_MASK,
                             "pixel_mask_uri": "s3://m/p1_catnet.png"},
            },
            {
                "module": "jpeg.trufor",
                "forgery_method": ForgeryMethod.RECOMPRESSION_LAUNDERING,
                "pipeline": "jpeg", "page_index": 1, "sub_score": 0.7,
                "confidence": 0.6, "deterministic": False, "error": None,
                "evidence": {"tag": EvidenceTag.PIXEL_MASK,
                             "pixel_mask_uri": "s3://m/p1_trufor.png"},
            },
        ],
    }
    doc = _doc([image_page])
    m = build_overlay_manifest(doc)
    page = m.pages[0]
    masks = [o for o in page.overlays if o.kind == "mask"]
    assert len(masks) == 2  # both masks survive (full-page, bbox None)
