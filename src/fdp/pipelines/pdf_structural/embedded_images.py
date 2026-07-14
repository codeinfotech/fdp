"""
Embedded image extraction — the REQUIRED HANDOFF (§9.1.5).

PDF structural forensics is COMPLETELY BLIND to image forgery — and to
print-and-rescan laundering in particular. Once a forged document has been
printed and rescanned, every structural signal (xref revisions, object
appends, metadata incoherence) is gone: the file is born clean, and the
problem becomes identical to the image-forensics problem. A native-looking
PDF whose content is a rescanned forgery will pass all four structural
modules. Only the image pipelines (and cross-document hashing) can catch it.

So this module extracts EVERY embedded image object — even when the PDF is
otherwise native — and hands each to the image pipelines by codec:
DCTDecode → JPEG pipeline, FlateDecode/lossless → PNG pipeline. The Reference
methods covered by this handoff ("Embedded image tampering",
"Print-and-rescan laundering") are detected downstream by those pipelines.

Invariant #2: DCTDecode streams are handed off as the ORIGINAL JPEG
bitstream, never re-encoded — re-saving would destroy the double-quantization
signal CAT-Net/ELA/DocTamper rely on.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Literal

try:
    import pikepdf
except ImportError:  # optional native dep; PDF modules degrade per §11 if absent
    pikepdf = None  # type: ignore[assignment]

from fdp.triage.pdf_classify import _extract_image, _image_xobjects


@dataclass
class ImageHandoff:
    page_index: int
    obj_id: int
    codec: Literal["jpeg", "png"]
    payload: bytes


def extract_page_images(data: bytes, page_index: int) -> list[ImageHandoff]:
    """Extract every embedded image XObject on one page for pipeline handoff."""
    handoffs: list[ImageHandoff] = []
    with pikepdf.open(io.BytesIO(data)) as pdf:
        if page_index >= len(pdf.pages):
            return handoffs
        for xobj in _image_xobjects(pdf.pages[page_index]):
            try:
                codec, payload = _extract_image(xobj)
                obj_id = xobj.objgen[0]
            except Exception:
                # Unextractable stream: skip it — the page-level scanned route
                # (triage) or other modules still cover the page.
                continue
            handoffs.append(ImageHandoff(
                page_index=page_index, obj_id=obj_id, codec=codec, payload=payload,
            ))
    return handoffs
