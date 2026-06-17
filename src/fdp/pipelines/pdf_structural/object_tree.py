"""
Direct text/object editing → BYTE_OBJECT_RANGE (§9.1).

A PDF edited in Acrobat (or any incremental editor) writes the forged value
as a NEW object appended in a later cross-reference revision — it never
rewrites the original in place. Parsing the object tree against the revision
boundaries flags the exact changed objects, their byte ranges, and (where the
object is page-linked) the page they sit on.
"""

from __future__ import annotations

import io

import pikepdf

from fdp.pipelines.pdf_structural.xref_revisions import (
    expected_revisions,
    objects_after,
    revision_boundaries,
)
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import Evidence, ModuleResult


def _page_object_map(data: bytes) -> dict[int, int]:
    """Map object id → page index for page-linked objects.

    Covers the page object itself, its /Contents stream(s), and /Annots —
    the objects an editing tool touches when it changes page content.
    """
    mapping: dict[int, int] = {}
    try:
        with pikepdf.open(io.BytesIO(data)) as pdf:
            for index, page in enumerate(pdf.pages):
                refs = [page.obj]
                contents = page.obj.get("/Contents")
                if isinstance(contents, pikepdf.Array):
                    refs.extend(contents)
                elif contents is not None:
                    refs.append(contents)
                annots = page.obj.get("/Annots")
                if isinstance(annots, pikepdf.Array):
                    refs.extend(annots)
                for ref in refs:
                    try:
                        mapping[ref.objgen[0]] = index
                    except Exception:
                        continue
    except Exception:
        pass
    return mapping


def _rect_coords(data: bytes, obj_id: int) -> list[float] | None:
    """Best-effort page coordinates: only annotation objects carry a /Rect."""
    try:
        with pikepdf.open(io.BytesIO(data)) as pdf:
            obj = pdf.get_object((obj_id, 0))
            rect = obj.get("/Rect")
            if rect is not None:
                return [float(v) for v in rect]
    except Exception:
        pass
    return None


def _plausible_text_boxes(data: bytes) -> dict[int, list[float]]:
    """Map page index → a real word's bbox in PDF user space (bottom-left).

    Stub coordinate provenance (PHASE6_VISUAL_REVIEW.md §3 / §6.6): a
    content-stream object edit carries no /Rect, so the overlay box has nothing
    real to sit on. We use pdfplumber to read the page's word boxes and pick the
    RIGHTMOST word (highest x1) — most likely a number/amount, the plausible
    tamper target — converting pdfplumber's top-left origin to PDF user space:

        y0_pdf = page.height - word["top"]
        y1_pdf = page.height - word["bottom"]

    This is best-effort: if pdfplumber is unavailable, the page has no words, or
    anything raises, the page is simply absent from the map and the caller keeps
    its existing (/Rect or None) coords. Never raises.
    """
    boxes: dict[int, list[float]] = {}
    try:
        import pdfplumber  # lazy: optional at import time, only needed here
    except Exception:
        return boxes
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for index, page in enumerate(pdf.pages):
                try:
                    words = page.extract_words()
                    if not words:
                        continue
                    rightmost = max(words, key=lambda w: w["x1"])
                    h = float(page.height)
                    boxes[index] = [
                        float(rightmost["x0"]),
                        h - float(rightmost["top"]),
                        float(rightmost["x1"]),
                        h - float(rightmost["bottom"]),
                    ]
                except Exception:
                    continue
    except Exception:
        pass
    return boxes


def _page_dims_map(data: bytes) -> dict[int, tuple[float, float]]:
    """Map page index → (width_pt, height_pt) from each page's MediaBox.

    Carried onto the byte_object_range entries so the overlay read-model
    (PHASE6_VISUAL_REVIEW.md §3) can convert PDF user-space /Rect coords to
    normalized 0..1 top-left boxes WITHOUT re-opening the blob — keeping
    synthesis/overlay.py a pure DocumentResult→manifest function. This adds a
    free key to the entry dict only; the Evidence model (§5) is unchanged.
    """
    dims: dict[int, tuple[float, float]] = {}
    try:
        with pikepdf.open(io.BytesIO(data)) as pdf:
            for index, page in enumerate(pdf.pages):
                try:
                    box = [float(v) for v in page.mediabox]
                    dims[index] = (box[2] - box[0], box[3] - box[1])
                except Exception:
                    continue
    except Exception:
        pass
    return dims


def run(data: bytes, page_index: int | None = None) -> ModuleResult:
    boundaries = revision_boundaries(data)
    expected = expected_revisions(data)

    entries: list[dict] = []
    if len(boundaries) > expected:
        first_boundary = boundaries[expected - 1]
        page_map = _page_object_map(data)
        page_dims = _page_dims_map(data)
        text_boxes = _plausible_text_boxes(data)
        for obj in objects_after(data, first_boundary):
            page = page_map.get(obj["obj_id"])
            dims = page_dims.get(page) if page is not None else None
            # Prefer a real /Rect (annotation edits carry one); otherwise sit the
            # box on a real word — the rightmost on the object's page (§3/§6.6).
            coords = _rect_coords(data, obj["obj_id"])
            if coords is None and page is not None:
                coords = text_boxes.get(page)
            entries.append({
                "obj_id": obj["obj_id"],
                "page": page,
                "byte_start": obj["byte_start"],
                "byte_end": obj["byte_end"],
                "coords": coords,
                # page MediaBox (points) — lets the overlay read-model normalize
                # coords to 0..1 top-left without re-opening the blob (§3).
                "width_pt": dims[0] if dims else None,
                "height_pt": dims[1] if dims else None,
            })

    # Post-export objects touching page content are the direct-edit signature;
    # bookkeeping-only updates (e.g. /Info rewrite) score lower.
    page_linked = [e for e in entries if e["page"] is not None]
    if not entries:
        sub_score = 0.0
    elif page_linked:
        sub_score = min(0.6 + 0.1 * len(page_linked), 0.85)
    else:
        sub_score = 0.35

    return ModuleResult(
        module="pdf.object_tree",
        forgery_method=ForgeryMethod.DIRECT_OBJECT_EDITING,
        pipeline="pdf",
        page_index=page_index,
        sub_score=sub_score,
        confidence=0.95,
        deterministic=True,
        evidence=Evidence(tag="BYTE_OBJECT_RANGE", byte_object_range=entries),
    )
