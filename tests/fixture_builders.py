"""
Crafted forgery fixtures (§14 tests/fixtures) — built from the real base
files, not synthesized envelopes, so every detector reads genuine signal.

- build_edited_pdf: REAL incremental-update edit of sample.pdf via pypdf
  (annotation overlay changing an amount + forged metadata). Produces a
  second xref revision, post-save objects, ModDate < CreationDate with a
  timezone mismatch, and a Producer claim ("Microsoft Word") that contradicts
  the file's qpdf-style coding fingerprint.
- build_tampered_jpeg: localized pixel edit of sample.jpg + re-save — the
  exact double-compression situation ELA reads.
- build_suspicious_png: sample.png re-written with editor Software claim and
  a Creation Time text chunk later than the tIME last-modified chunk.
"""

from __future__ import annotations

import io
import struct
import zlib
from pathlib import Path

from PIL import Image
from pypdf import PdfWriter
from pypdf.annotations import FreeText

FIXTURES = Path(__file__).parent / "fixtures"


def build_edited_pdf() -> bytes:
    base = (FIXTURES / "sample.pdf").read_bytes()
    writer = PdfWriter(io.BytesIO(base), incremental=True)
    # The classic claims edit: a text box overlaying a new total on page 0.
    writer.add_annotation(page_number=0, annotation=FreeText(
        text="Total: $12,000.00",
        rect=(212, 540, 360, 560),
    ))
    # Forged metadata: ModDate before CreationDate, different timezone, and a
    # Producer claim the coding-style fingerprint contradicts.
    writer.add_metadata({
        "/Producer": "Microsoft\xae Word for Microsoft 365",
        "/CreationDate": "D:20260601120000+05'30'",
        "/ModDate": "D:20260520100000Z",
    })
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def _document_jpeg(quality: int = 75) -> bytes:
    """A document-shaped photo: text lines on paper, compressed ONCE.

    sample.jpg is 64x48 — too small for block-level ELA statistics — so the
    ELA fixtures synthesize a receipt-sized page instead.
    """
    from PIL import ImageDraw

    img = Image.new("RGB", (640, 480), (250, 248, 244))
    draw = ImageDraw.Draw(img)
    for i, line in enumerate([
        "CITY GENERAL HOSPITAL — STATEMENT",
        "Patient: A. Sharma        Claim: CLM-4471",
        "Consultation ............... $180.00",
        "Lab panel ................... $420.00",
        "Pharmacy .................... $600.00",
        "TOTAL DUE ................. $1,200.00",
        "Provider NPI: 1234567893",
    ]):
        draw.text((40, 40 + i * 48), line, fill=(20, 20, 30))
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=quality)
    return out.getvalue()


def build_clean_jpeg() -> bytes:
    """The untampered counterpart: one compression generation, no edits."""
    return _document_jpeg()


def build_tampered_jpeg() -> bytes:
    """Direct pixel edit + re-save: the exact case ELA reads.

    The base page was compressed once (q75); the edited region is FRESH
    pixels (never quantized); the whole image is then re-saved. On the ELA
    difference map the fresh region compresses very differently from its
    once-compressed surroundings.
    """
    from PIL import ImageDraw

    with Image.open(io.BytesIO(_document_jpeg())) as img:
        img = img.convert("RGB")
        patch = Image.new("RGB", (200, 40), (250, 248, 244))
        ImageDraw.Draw(patch).text((4, 12), "TOTAL DUE ................ $12,000.00",
                                   fill=(20, 20, 30))
        img.paste(patch, (40, 274))
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=95)
    return out.getvalue()


def _png_chunk(ctype: bytes, body: bytes) -> bytes:
    return (struct.pack(">I", len(body)) + ctype + body
            + struct.pack(">I", zlib.crc32(ctype + body) & 0xFFFFFFFF))


def build_suspicious_png() -> bytes:
    base = (FIXTURES / "sample.png").read_bytes()
    magic, rest = base[:8], base[8:]
    # Insert claims right after IHDR: editor Software, a tIME last-modified
    # chunk, and a Creation Time text claim AFTER that tIME (incoherent).
    ihdr_end = 4 + 4 + struct.unpack(">I", rest[:4])[0] + 4  # len+type+body+crc
    inserted = (
        _png_chunk(b"tEXt", b"Software\x00Adobe Photoshop 25.0")
        + _png_chunk(b"tIME", struct.pack(">H5B", 2026, 5, 1, 9, 0, 0))
        + _png_chunk(b"tEXt", b"Creation Time\x002026-06-01 12:00:00")
    )
    return magic + rest[:ihdr_end] + inserted + rest[ihdr_end:]


def main() -> None:
    (FIXTURES / "edited.pdf").write_bytes(build_edited_pdf())
    (FIXTURES / "clean.jpg").write_bytes(build_clean_jpeg())
    (FIXTURES / "tampered.jpg").write_bytes(build_tampered_jpeg())
    (FIXTURES / "suspicious.png").write_bytes(build_suspicious_png())
    print("wrote edited.pdf, clean.jpg, tampered.jpg, suspicious.png")


if __name__ == "__main__":
    main()
