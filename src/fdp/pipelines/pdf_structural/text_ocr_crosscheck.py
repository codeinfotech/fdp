"""
Text-layer vs OCR-raster cross-check (ROADMAP B5, Gap #6 / E7).

A native PDF text layer and what's actually rendered on the page should say
the same thing. When they don't -- classically, an invisible (Tr 3) text
layer carrying different content than the visible page, the same trick a
"searchable scan" scanner uses legitimately but a forger can abuse to plant
a misleading hidden text layer over an unchanged raster -- that's a strong
native-PDF-text-over-scan tamper signal structural forensics alone can't
see. object_tree.py / xref_revisions.py only see the PDF's own edit
history; neither reads whether the declared text matches the page's own
rendered pixels.

Ships INERT (ROADMAP B5): forgery_method reuses DIRECT_OBJECT_EDITING (a
verbatim frozen string, FORGERY_METHODS.md -- text-layer manipulation is a
facet of the same attack object_tree.py catches via a different mechanism,
not a new method), but this module has no synthesis/weights.yaml entry, so
it never affects fusion yet. The finding is still recorded -- visible in
evidence_index -- pending a weight assignment once real-corpus
false-positive behavior is measured (see PR description).

Rendering uses pdfplumber's bundled pypdfium2 backend -- no poppler/pdftoppm
dependency (blocked on this machine, see ROADMAP B10 / ENVIRONMENT.md).

Mind OCR noise (the B8 lesson, synthesis/fully_synthetic.py): the mismatch
threshold sits well below the similarity a normal, untampered OCR pass
achieves (typically 0.85+ even with OCR noise), and there is an explicit
indeterminate path when OCR confidence itself is too low to trust -- a
garbled scan must never read as a confident tamper flag.
"""

from __future__ import annotations

import difflib
import io
import re

from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import Evidence, ModuleResult

_WS_RE = re.compile(r"\s+")
_MIN_TEXT_LEN = 8            # too little native text to meaningfully compare
_MIN_OCR_CONFIDENCE = 0.45   # below this, OCR itself is unreliable -> indeterminate
_MISMATCH_FLOOR = 0.45       # similarity below this = flag (well under normal OCR noise)

_MODULE = "pdf.text_ocr_crosscheck"


def _normalize(text: str) -> str:
    return _WS_RE.sub(" ", text or "").strip().lower()


def _result(page_index: int, sub_score: float, confidence: float,
            metadata: dict, error: str | None = None) -> ModuleResult:
    return ModuleResult(
        module=_MODULE,
        forgery_method=ForgeryMethod.DIRECT_OBJECT_EDITING,
        pipeline="pdf",
        page_index=page_index,
        sub_score=sub_score,
        confidence=confidence,
        deterministic=True,
        error=error,
        evidence=Evidence(tag="METADATA_FLAG", metadata_flag=metadata),
    )


def run(data: bytes, page_index: int = 0) -> ModuleResult | None:
    """Cross-check one page's native text layer against OCR of its own
    rendered raster. Returns None (no-op, not a ModuleResult) when there is
    nothing meaningful to compare -- a page with no native text layer at all
    (a genuinely clean scan) makes no text claim for the raster to
    contradict, so the check does not apply and must not manufacture a
    finding out of nothing."""
    import pdfplumber

    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            if page_index >= len(pdf.pages):
                return None
            page = pdf.pages[page_index]
            text_layer = _normalize(page.extract_text() or "")
            if len(text_layer) < _MIN_TEXT_LEN:
                return None  # no meaningful text layer -- e.g. a clean scan
            image = page.to_image(resolution=150).original
    except Exception as exc:
        return _result(page_index, 0.0, 0.0, {}, error=f"{type(exc).__name__}: {exc}")

    from fdp.pipelines.common.content_extract import _ocr_tesseract

    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    ocr_result = _ocr_tesseract(buf.getvalue())
    if ocr_result is None:
        return None  # no OCR engine available -- nothing to cross-check against

    ocr_text_raw, _bboxes, _w, _h, ocr_words = ocr_result
    ocr_text = _normalize(ocr_text_raw)

    confs = [w["conf"] for w in ocr_words if w.get("conf") is not None]
    ocr_confidence = (sum(confs) / len(confs)) if confs else 0.0

    similarity = difflib.SequenceMatcher(None, text_layer, ocr_text).ratio()

    if ocr_confidence < _MIN_OCR_CONFIDENCE:
        # B8 lesson: a garbled OCR read must not manufacture a confident
        # mismatch flag. The finding is still recorded; the verdict is
        # explicitly indeterminate (coherent=None), not a floor.
        return _result(page_index, 0.0, 0.15, {
            "field": "text_layer_vs_ocr_raster",
            "claimed": text_layer[:200],
            "observed": (f"indeterminate: OCR confidence {ocr_confidence:.2f} is "
                         f"below {_MIN_OCR_CONFIDENCE} -- too unreliable to cross-check"),
            "coherent": None,
            "similarity": round(similarity, 4),
        })

    mismatched = similarity < _MISMATCH_FLOOR
    sub_score = round(max(0.0, 1.0 - similarity), 4) if mismatched else 0.0
    observed = (
        f"OCR of the rendered page reads substantially different content "
        f"(similarity {similarity:.2f})" if mismatched else
        f"text layer matches the rendered page (similarity {similarity:.2f})"
    )
    return _result(page_index, sub_score, round(min(1.0, ocr_confidence), 4), {
        "field": "text_layer_vs_ocr_raster",
        "claimed": text_layer[:200],
        "observed": observed,
        "coherent": not mismatched,
        "similarity": round(similarity, 4),
    })
