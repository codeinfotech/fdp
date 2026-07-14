"""
Phase 6.0 — overlay read-model (PHASE6_VISUAL_REVIEW.md §3, §4).

Covers the three things the step-6.0 kickoff names:
  1. manifest shape — masks/boxes/flags mapped per §4; flags are doc-level.
  2. verbatim-naming guard over the manifest — every tag ∈ frozen §5 set,
     every non-null forgery_method ∈ frozen Reference set (no drift).
  3. PDF-space → 0..1 top-left coordinate conversion — a known /Rect box
     normalizes to the exact expected bbox_norm (§3).
Plus a live route check (stub mode): POST a real PDF → poll → GET …/overlay.
"""

from __future__ import annotations

import pathlib
import time
from datetime import datetime, timezone

import pytest

from fdp.schemas.methods import (
    ALL_EVIDENCE_TAGS,
    ALL_FORGERY_METHODS,
    EvidenceTag,
    ForgeryMethod,
)
from fdp.schemas.results import DocumentResult
from fdp.synthesis.overlay import OverlayManifest, build_overlay_manifest

FIXTURES = pathlib.Path(__file__).parent / "fixtures"

# US-Letter MediaBox in points — used by the coordinate-conversion fixture.
W_PT, H_PT = 612.0, 792.0


def _mod(module: str, method: str, tag: str, *, page_index: int = 0,
         sub_score: float = 0.5, confidence: float = 0.9, **evidence) -> dict:
    return {
        "module": module,
        "forgery_method": method,
        "pipeline": "pdf",
        "page_index": page_index,
        "sub_score": sub_score,
        "confidence": confidence,
        "deterministic": True,
        "error": None,
        "evidence": {"tag": tag, **evidence},
    }


def _doc(pages: list[dict], **extra) -> DocumentResult:
    base = {
        "job_id": "doc_overlaytest",
        "status": "needs_review",
        "true_format": "application/pdf",
        "pages": pages,
        "forced_review": False,
        "evidence_index": {},
        "audit_ref": "audit_doc_overlaytest_root",
        "created_at": datetime.now(timezone.utc),
    }
    base.update(extra)
    return DocumentResult(**base)


# --------------------------------------------------------------------------- #
# 1. manifest shape (§4 mapping)
# --------------------------------------------------------------------------- #
def _mixed_doc() -> DocumentResult:
    """One native_text page (box + two flags) + one embedded_image page (masks),
    plus cross-doc reuse and a fully-synthetic verdict → doc flags."""
    native_page = {
        "page_index": 0,
        "source_kind": "native_text",
        "page_risk": 0.82,
        "page_band": "likely_forged",
        "modules": [
            _mod("pdf.object_tree", ForgeryMethod.DIRECT_OBJECT_EDITING,
                 EvidenceTag.BYTE_OBJECT_RANGE, sub_score=0.81,
                 byte_object_range=[{
                     "obj_id": 47, "page": 0, "byte_start": 18234, "byte_end": 18290,
                     "coords": [212, 540, 360, 560], "width_pt": W_PT, "height_pt": H_PT,
                 }]),
            _mod("pdf.signature", ForgeryMethod.DIGITAL_SIGNATURE_BYPASS,
                 EvidenceTag.SIGNATURE_FLAG, sub_score=0.0,
                 signature_flag={"signed": False, "valid": False,
                                 "changed_after_sign": False}),
            _mod("pdf.metadata_regex", ForgeryMethod.METADATA_MANIPULATION,
                 EvidenceTag.METADATA_FLAG, sub_score=0.66,
                 metadata_flag={"field": "Producer", "claimed": "Microsoft Word",
                                "observed": "script editor", "coherent": False}),
        ],
    }
    image_page = {
        "page_index": 1,
        "source_kind": "embedded_image",
        "page_risk": 0.86,
        "page_band": "likely_forged",
        "modules": [
            _mod("jpeg.catnet", ForgeryMethod.DIRECT_PIXEL_EDIT_RESAVE,
                 EvidenceTag.PIXEL_MASK, page_index=1, sub_score=0.88,
                 confidence=0.7, pixel_mask_uri="s3://fdp-masks/p1_catnet.png"),
            _mod("jpeg.mllm_rationale", ForgeryMethod.EXPLAINABLE_DETECTION,
                 EvidenceTag.MASK_RATIONALE, page_index=1, sub_score=0.85,
                 confidence=0.6, pixel_mask_uri="s3://fdp-masks/p1_mllm.png",
                 rationale="block-grid discontinuity around the amount field"),
        ],
    }
    return _doc(
        [native_page, image_page],
        risk_score=0.87, risk_band="likely_forged",
        cross_document={"reused_image_hits": [{"job_id": "doc_other"}],
                        "phash_checked": True},
        fully_synthetic={"aigc_score": 0.21, "npi_valid": True,
                         "arithmetic_consistent": False,
                         "verdict": "not_fully_synthetic"},
    )


def test_manifest_shape_maps_masks_boxes_and_flags():
    m = build_overlay_manifest(_mixed_doc())
    assert isinstance(m, OverlayManifest)
    assert m.job_id == "doc_overlaytest"
    assert [p.page_index for p in m.pages] == [0, 1]

    p0, p1 = m.pages
    # native_text page → exactly one box (the object_tree edit); flags are NOT
    # page-anchored, masks belong to the image page.
    kinds_p0 = [o.kind for o in p0.overlays]
    assert kinds_p0 == ["box"]
    box = p0.overlays[0]
    assert box.bbox_norm is not None and box.mask_url is None
    # the box page recorded its MediaBox for the viewer's page rect
    assert (p0.width_pt, p0.height_pt) == (W_PT, H_PT)

    # embedded_image page → two masks, no boxes; masks are full-page (bbox None)
    assert sorted(o.kind for o in p1.overlays) == ["mask", "mask"]
    assert all(o.bbox_norm is None and o.mask_url for o in p1.overlays)

    # doc_flags: signature + metadata (per-module) + cross-doc + fully-synthetic,
    # all kind="flag", none page-anchored.
    assert all(o.kind == "flag" for o in m.doc_flags)
    modules = {o.module for o in m.doc_flags}
    assert {"pdf.signature", "pdf.metadata_regex",
            "synthesis.cross_document", "synthesis.fully_synthetic"} <= modules


def test_boxes_only_on_native_text_pages():
    """A BYTE_OBJECT_RANGE entry whose page is an image page yields no box (§3)."""
    doc = _doc([{
        "page_index": 0,
        "source_kind": "scanned_image",        # not native_text
        "page_risk": 0.4, "page_band": "review",
        "modules": [
            _mod("pdf.object_tree", ForgeryMethod.DIRECT_OBJECT_EDITING,
                 EvidenceTag.BYTE_OBJECT_RANGE,
                 byte_object_range=[{
                     "obj_id": 9, "page": 0, "byte_start": 1, "byte_end": 2,
                     "coords": [10, 10, 20, 20], "width_pt": W_PT, "height_pt": H_PT,
                 }]),
        ],
    }])
    m = build_overlay_manifest(doc)
    assert m.pages[0].overlays == []  # geometry suppressed on a non-text page


def test_entry_without_coords_or_dims_produces_no_box():
    doc = _doc([{
        "page_index": 0, "source_kind": "native_text",
        "page_risk": 0.4, "page_band": "review",
        "modules": [
            _mod("pdf.object_tree", ForgeryMethod.DIRECT_OBJECT_EDITING,
                 EvidenceTag.BYTE_OBJECT_RANGE,
                 byte_object_range=[
                     {"obj_id": 1, "page": 0, "byte_start": 1, "byte_end": 2,
                      "coords": None, "width_pt": W_PT, "height_pt": H_PT},
                     {"obj_id": 2, "page": 0, "byte_start": 3, "byte_end": 4,
                      "coords": [1, 2, 3, 4], "width_pt": None, "height_pt": None},
                 ]),
        ],
    }])
    m = build_overlay_manifest(doc)
    assert m.pages[0].overlays == []  # no coords / no dims → nothing to draw


# --------------------------------------------------------------------------- #
# 2. verbatim-naming guard over the manifest (§5 / FORGERY_METHODS)
# --------------------------------------------------------------------------- #
def test_manifest_uses_only_frozen_tags_and_method_names():
    m = build_overlay_manifest(_mixed_doc())
    all_overlays = [o for p in m.pages for o in p.overlays] + m.doc_flags
    assert all_overlays  # guard isn't vacuous
    for o in all_overlays:
        assert o.tag in ALL_EVIDENCE_TAGS, f"tag drift: {o.tag!r}"
        if o.forgery_method is not None:
            assert o.forgery_method in ALL_FORGERY_METHODS, \
                f"method drift: {o.forgery_method!r}"


def test_fully_synthetic_suspected_attaches_frozen_method_name():
    doc = _doc(
        [{"page_index": 0, "source_kind": "native_text", "page_risk": 0.9,
          "page_band": "likely_forged", "modules": []}],
        true_format="application/pdf",
        fully_synthetic={"aigc_score": 0.83, "npi_valid": False,
                         "arithmetic_consistent": False,
                         "verdict": "fully_synthetic_suspected"},
    )
    m = build_overlay_manifest(doc)
    syn = [o for o in m.doc_flags if o.module == "synthesis.fully_synthetic"]
    assert len(syn) == 1
    assert syn[0].forgery_method == ForgeryMethod.FULLY_AI_GENERATED_PDF
    assert syn[0].tag == EvidenceTag.RISK_SCORE


# --------------------------------------------------------------------------- #
# 3. coordinate conversion — known PDF box → expected bbox_norm (§3)
# --------------------------------------------------------------------------- #
def test_pdf_space_to_normalized_top_left_box():
    doc = _doc([{
        "page_index": 0, "source_kind": "native_text",
        "page_risk": 0.8, "page_band": "likely_forged",
        "modules": [
            _mod("pdf.object_tree", ForgeryMethod.DIRECT_OBJECT_EDITING,
                 EvidenceTag.BYTE_OBJECT_RANGE,
                 byte_object_range=[{
                     "obj_id": 47, "page": 0, "byte_start": 1, "byte_end": 2,
                     "coords": [212, 540, 360, 560],
                     "width_pt": W_PT, "height_pt": H_PT,
                 }]),
        ],
    }])
    (box,) = build_overlay_manifest(doc).pages[0].overlays
    # §3: x/W for x; 1-(y/H) with the Y flip (top edge = upper PDF y).
    assert box.bbox_norm == pytest.approx([
        212 / W_PT,            # x0n
        1 - 560 / H_PT,        # y0n  (top edge ← upper PDF y=560)
        360 / W_PT,            # x1n
        1 - 540 / H_PT,        # y1n  (bottom edge ← lower PDF y=540)
    ])
    # top edge sits above bottom edge in top-left origin space
    assert box.bbox_norm[1] < box.bbox_norm[3]
    # everything stays inside the page
    assert all(0.0 <= v <= 1.0 for v in box.bbox_norm)


# --------------------------------------------------------------------------- #
# 4. live route (stub mode): POST a real PDF → poll → GET …/overlay
# --------------------------------------------------------------------------- #
def _poll(client, auth, job_id: str, tries: int = 40) -> dict:
    for _ in range(tries):
        body = client.get(f"/v1/documents/{job_id}", headers=auth).json()
        if body.get("status") in {"completed", "needs_review", "rejected", "error"}:
            return body
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} never reached a terminal state")


def test_overlay_route_returns_manifest_for_real_pdf(client, auth):
    data = (FIXTURES / "sample.pdf").read_bytes() + b"\n%overlay-route-test"
    resp = client.post("/v1/documents",
                       files={"file": ("claim.pdf", data, "application/pdf")},
                       headers=auth)
    job_id = resp.json()["job_id"]
    _poll(client, auth, job_id)

    r = client.get(f"/v1/documents/{job_id}/overlay", headers=auth)
    assert r.status_code == 200, r.text
    m = r.json()
    assert m["job_id"] == job_id
    assert isinstance(m["pages"], list) and m["pages"]

    overlays = [o for p in m["pages"] for o in p["overlays"]] + m["doc_flags"]
    for o in overlays:
        assert o["tag"] in ALL_EVIDENCE_TAGS
        if o["forgery_method"] is not None:
            assert o["forgery_method"] in ALL_FORGERY_METHODS
    # doc-level flags are never page-anchored
    assert all(o["bbox_norm"] is None for o in m["doc_flags"])


def test_overlay_route_requires_auth(client):
    r = client.get("/v1/documents/whatever/overlay")
    assert r.status_code in (401, 403)
