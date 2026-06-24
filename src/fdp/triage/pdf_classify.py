"""
PDF structural classification (ARCHITECTURE.md §8.2) + PDF-side hard guards (§8.4).

Decides, per page, whether the PDF is:
  - native   — real object trees / text objects → PDF structural pipeline.
  - scanned  — a flat image wrapper (full-page image, no meaningful text layer).
               THE SCANNED-PDF LOOPHOLE: there is no structure to analyze, so
               the page deliberately BYPASSES structural analysis. The embedded
               image stream is extracted and routed by codec
               (DCTDecode → JPEG pipeline, FlateDecode/lossless → PNG pipeline).
  - mixed    — some pages native text, some full-page images → per-page split.

Active content (/JavaScript, /Launch, /EmbeddedFile) is detected and flagged.
It is NEVER executed (CLAUDE.md invariant #4): detection is a passive byte/name
scan; no PDF action is ever dereferenced or run.
"""

from __future__ import annotations

import io
from typing import Literal

try:
    import pikepdf
except ImportError:  # optional native dep; PDF classification degrades if absent
    pikepdf = None  # type: ignore[assignment]
from pydantic import BaseModel, Field

from fdp.config import settings
from fdp.schemas.results import RejectionReason

_TEXT_SHOWING_OPERATORS = {"Tj", "TJ", "'", '"'}

# Passive name scan only — never dereferenced, never executed (§8.4).
_ACTIVE_CONTENT_MARKERS = [b"/JavaScript", b"/JS", b"/Launch", b"/EmbeddedFile"]


class PageClass(BaseModel):
    page_index: int
    kind: Literal["native_text", "scanned_image"]
    # For scanned pages: which image pipeline the extracted stream routes to.
    codec: Literal["jpeg", "png"] | None = None
    # Extracted embedded image stream (original bytes for DCTDecode — never
    # re-encoded, invariant #2; lossless PNG repack for Flate/lossless codecs).
    payload: bytes | None = None


class PdfClassification(BaseModel):
    rejection: RejectionReason | None = None
    doc_kind: Literal["native", "scanned", "mixed"] | None = None
    pages: list[PageClass] = Field(default_factory=list)
    owner_locked: bool = False
    active_content: list[str] = Field(default_factory=list)

    model_config = {"arbitrary_types_allowed": True}


def _reject(reason: str, detail: str) -> PdfClassification:
    return PdfClassification(rejection=RejectionReason(reason=reason, detail=detail))


def _inherited(page: pikepdf.Object, key: str) -> pikepdf.Object | None:
    """Look up a page-tree-inheritable key (/Resources) up the /Parent chain."""
    node = page
    for _ in range(64):  # cycle guard
        if key in node:
            return node[key]
        if "/Parent" not in node:
            return None
        node = node["/Parent"]
    return None


def _page_has_text(page: pikepdf.Page) -> bool:
    try:
        instructions = pikepdf.parse_content_stream(page)
    except Exception:
        # Malformed content stream: parse defensively, treat as no text layer.
        return False
    return any(str(op.operator) in _TEXT_SHOWING_OPERATORS for op in instructions)


def _image_xobjects(page: pikepdf.Page) -> list[pikepdf.Object]:
    resources = _inherited(page.obj, "/Resources")
    if resources is None or "/XObject" not in resources:
        return []
    images = []
    for _, xobj in resources["/XObject"].items():
        try:
            if xobj.get("/Subtype") == pikepdf.Name.Image:
                images.append(xobj)
        except Exception:
            continue
    return images


def _filters(xobj: pikepdf.Object) -> list[str]:
    filt = xobj.get("/Filter")
    if filt is None:
        return []
    if isinstance(filt, pikepdf.Array):
        return [str(f) for f in filt]
    return [str(filt)]


def _extract_image(xobj: pikepdf.Object) -> tuple[Literal["jpeg", "png"], bytes]:
    """Extract an embedded image stream, routing by codec (§8.2).

    DCTDecode: pikepdf extracts the raw JPEG bitstream as-is — the ORIGINAL
    bytes, never re-encoded (invariant #2: re-saving would destroy the
    double-quantization signal CAT-Net/ELA/DocTamper rely on).

    FlateDecode/lossless: the stream is raw pixel data, not an image file;
    repack as PNG. PNG is lossless and flate data carries no compression
    history, so no forensic signal is destroyed.
    """
    buffer = io.BytesIO()
    extension = pikepdf.PdfImage(xobj).extract_to(stream=buffer)
    data = buffer.getvalue()
    if extension in (".jpg", ".jpeg"):
        return "jpeg", data
    if extension == ".png":
        return "png", data
    # Other lossless extractions (e.g. .tif from CCITT) → lossless PNG repack.

    pil = pikepdf.PdfImage(xobj).as_pil_image()
    out = io.BytesIO()
    pil.save(out, format="PNG")
    return "png", out.getvalue()


def classify_pdf(data: bytes) -> PdfClassification:
    if pikepdf is None:
        # PDF structural forensics needs pikepdf, an optional native dep that is
        # not installed in every environment (e.g. the Apple-Silicon image-model
        # env). Terminate cleanly with a clear reason instead of crashing on
        # `pikepdf.PasswordError` below (NoneType.PasswordError) and leaving the
        # job hung in a non-terminal state. Images are unaffected.
        return _reject(
            "pdf_analysis_unavailable",
            "PDF structural forensics requires pikepdf, which is not installed in "
            "this environment. Upload a JPEG/PNG, or run the API in an environment "
            "with pikepdf for PDF analysis.",
        )
    try:
        pdf = pikepdf.open(io.BytesIO(data))
    except pikepdf.PasswordError:
        return _reject("encrypted_pdf", "PDF requires a password to open")
    except Exception as exc:
        return _reject("corrupted_or_zero_byte", f"unparseable PDF: {exc}")

    with pdf:
        # Owner-locked but user-readable with the empty password (§8.4):
        # proceed, flag it.
        owner_locked = pdf.is_encrypted

        # Resource-limit guards (§8.4): object-count and pixel-count caps.
        object_count = len(list(pdf.objects))
        if object_count > settings.max_pdf_objects:
            return _reject(
                "resource_limit",
                f"PDF object count {object_count} exceeds cap {settings.max_pdf_objects}",
            )
        if len(pdf.pages) == 0:
            return _reject("no_extractable_content", "PDF has zero pages")
        if len(pdf.pages) > settings.max_pages:
            return _reject(
                "resource_limit",
                f"page count {len(pdf.pages)} exceeds cap {settings.max_pages}",
            )

        active_content = [
            marker.decode() for marker in _ACTIVE_CONTENT_MARKERS if marker in data
        ]

        pages: list[PageClass] = []
        total_pixels = 0
        for index, page in enumerate(pdf.pages):
            images = _image_xobjects(page)
            for xobj in images:
                try:
                    total_pixels += int(xobj.Width) * int(xobj.Height)
                except Exception:
                    continue
            if total_pixels > settings.max_pixels:
                return _reject(
                    "resource_limit",
                    f"decoded pixel count {total_pixels} exceeds cap {settings.max_pixels}",
                )

            # §8.2: a page is a flat image wrapper (scanned) when it carries
            # image XObject(s) and no meaningful text layer. A "native" PDF
            # that is really full-page images per page lands here too (§11).
            if images and not _page_has_text(page):
                # Largest image is the page scan; tiny extras (logos) ride along
                # until the Phase 3 embedded-image handoff.
                primary = max(images, key=lambda x: int(x.Width) * int(x.Height))
                try:
                    codec, payload = _extract_image(primary)
                except Exception:
                    # Unextractable image stream: fall back on DCT presence.
                    codec = "jpeg" if "/DCTDecode" in _filters(primary) else "png"
                    payload = None
                pages.append(PageClass(
                    page_index=index, kind="scanned_image", codec=codec, payload=payload,
                ))
            else:
                pages.append(PageClass(page_index=index, kind="native_text"))

        kinds = {p.kind for p in pages}
        if kinds == {"scanned_image"}:
            doc_kind: Literal["native", "scanned", "mixed"] = "scanned"
        elif kinds == {"native_text"}:
            doc_kind = "native"
        else:
            doc_kind = "mixed"

        return PdfClassification(
            doc_kind=doc_kind,
            pages=pages,
            owner_locked=owner_locked,
            active_content=active_content,
        )
