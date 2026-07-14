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

try:
    import pikepdf
except ImportError:  # optional native dep; PDF modules degrade per §11 if absent
    pikepdf = None  # type: ignore[assignment]

from fdp.pipelines.pdf_structural.font_analysis import (
    anomalous_fonts_for_localization,
)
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


def _anomalous_font_runs(data: bytes) -> list[dict]:
    """Prong 2: localize editor-inserted text runs to page coordinates.

    A flattened re-export leaves no revision to diff, but a LOCALIZED edit via an
    online editor re-renders the changed text in a distinct font — a
    placeholder-subset font or one left unembedded amid otherwise-embedded text
    (font_analysis.anomalous_fonts_for_localization, conservative by design). We
    find every character drawn in such a font via pdfplumber, cluster contiguous
    chars per line into runs, and emit one box per run in PDF user space — the
    same BYTE_OBJECT_RANGE shape the overlay read-model already renders.

    Best-effort: if pdfplumber is unavailable or anything raises, returns [] and
    the caller keeps the document-level signal only. Never raises.
    """
    anomalous = anomalous_fonts_for_localization(data)
    if not anomalous:
        return []
    try:
        import pdfplumber  # lazy: optional, only needed for coordinate localization
    except Exception:
        return []

    # pdfplumber resolves a font to its BaseFont, but an editor-inserted
    # placeholder/unembedded font is frequently UNRESOLVABLE — it surfaces as
    # fontname "unknown". So a char is attributed to the edit when its fontname
    # matches an anomalous BaseFont (exact or by cleaned name) OR is unresolved.
    def _attribute(fn: str) -> str | None:
        fnl = fn.lower().lstrip("/")
        if fnl in ("", "unknown"):
            return next(iter(anomalous.values()))  # unresolved → the known anomaly
        for raw, reason in anomalous.items():
            rawl = raw.lower()
            clean = rawl.split("+", 1)[1] if "+" in rawl else rawl
            if fnl == rawl or (clean and clean in fnl):
                return reason
        return None

    dims = _page_dims_map(data)
    entries: list[dict] = []
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for pidx, page in enumerate(pdf.pages):
                h = float(page.height)
                clusters: dict[tuple, list] = {}
                for ch in page.chars:
                    fn = str(ch.get("fontname", ""))
                    reason = _attribute(fn)
                    if reason is None:
                        continue
                    # bucket by font + approximate text line (top within ~3pt)
                    clusters.setdefault((fn, reason, round(float(ch["top"]) / 3.0)), []).append(ch)
                for (fn, reason, _bucket), chars in clusters.items():
                    x0 = min(float(c["x0"]) for c in chars)
                    x1 = max(float(c["x1"]) for c in chars)
                    top = min(float(c["top"]) for c in chars)
                    bottom = max(float(c["bottom"]) for c in chars)
                    dim = dims.get(pidx)
                    entries.append({
                        "obj_id": None,
                        "page": pidx,
                        "byte_start": None,
                        "byte_end": None,
                        # PDF user space, bottom-left origin (mirrors _plausible_text_boxes)
                        "coords": [x0, h - top, x1, h - bottom],
                        "width_pt": dim[0] if dim else None,
                        "height_pt": dim[1] if dim else None,
                        "kind": "content_font_anomaly",
                        "font": fn.lstrip("/"),
                        "anomaly": reason,
                        "text": "".join(c.get("text", "") for c in chars)[:120],
                    })
    except Exception:
        return []
    # Cap at 5 entries per page so a clean form export with many text runs in a
    # standard font never produces a wall of boxes, even if some slip through.
    from collections import defaultdict
    per_page: dict[int, list] = defaultdict(list)
    for e in entries:
        per_page[e["page"]].append(e)
    return [e for pg_entries in per_page.values() for e in pg_entries[:5]]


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

    # Prong 2: a flattened re-export (single revision) leaves nothing to diff —
    # fall back to localizing an editor-inserted text run by its font anomaly, so
    # an edit made in Sejda et al. still gets BYTE_OBJECT_RANGE coordinates.
    reexport_localized = False
    if not entries:
        anomaly_entries = _anomalous_font_runs(data)
        if anomaly_entries:
            entries = anomaly_entries
            reexport_localized = True

    # Post-export objects touching page content are the direct-edit signature;
    # bookkeeping-only updates (e.g. /Info rewrite) score lower.
    page_linked = [e for e in entries if e["page"] is not None]
    if not entries:
        sub_score = 0.0
    elif reexport_localized:
        # Editor-inserted runs localized by font anomaly. Coordinates are the
        # value here; document-level escalation comes from the hostile-editor
        # hard rule (metadata_regex Prong 1). This score corroborates.
        sub_score = min(0.45 + 0.1 * len(page_linked), 0.7)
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
