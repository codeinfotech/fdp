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


def run(data: bytes, page_index: int | None = None) -> ModuleResult:
    boundaries = revision_boundaries(data)
    expected = expected_revisions(data)

    entries: list[dict] = []
    if len(boundaries) > expected:
        first_boundary = boundaries[expected - 1]
        page_map = _page_object_map(data)
        for obj in objects_after(data, first_boundary):
            entries.append({
                "obj_id": obj["obj_id"],
                "page": page_map.get(obj["obj_id"]),
                "byte_start": obj["byte_start"],
                "byte_end": obj["byte_end"],
                "coords": _rect_coords(data, obj["obj_id"]),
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
