"""
§11 edge-case fixtures (Phase 5) — one file per matrix row where a file is
meaningful. Generated into tests/fixtures/edge/ by `python -m tests.edge_fixture_builders`.

Rows with no sensible file fixture are exercised by monkeypatch in
tests/test_edge_cases.py and documented there:
  - file_too_large / resource_limit caps (env-dependent: tests shrink the cap
    and submit `oversize.bin` / `many_objects.pdf` / `pixel_bomb.png`)
  - one module OOMs/errors, model hang (fault injection on the model adapter)
  - duplicate submission (re-POST of an existing fixture)
  - mixed-media / scanned-PDF rows reuse the Phase 2 fixtures
    (tests/fixtures/mixed.pdf, scanned.pdf)
"""

from __future__ import annotations

import io
import struct
import zlib
from pathlib import Path

import pikepdf
from PIL import Image, ImageDraw

FIXTURES = Path(__file__).parent / "fixtures"
EDGE = FIXTURES / "edge"


def _png_chunk(ctype: bytes, body: bytes) -> bytes:
    return (struct.pack(">I", len(body)) + ctype + body
            + struct.pack(">I", zlib.crc32(ctype + body) & 0xFFFFFFFF))


# ── Terminal REJECT rows ────────────────────────────────────────────────────

def build_truncated_jpeg() -> bytes:
    """corrupted_or_zero_byte: a real JPEG cut off mid-stream."""
    buf = io.BytesIO()
    Image.new("RGB", (120, 120), (200, 60, 60)).save(buf, format="JPEG")
    data = buf.getvalue()
    return data[: len(data) // 2]


def build_encrypted_pdf() -> bytes:
    """encrypted_pdf: requires a user password to open."""
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(200, 200))
    out = io.BytesIO()
    pdf.save(out, encryption=pikepdf.Encryption(owner="owner-pw", user="user-pw", R=4))
    return out.getvalue()


def build_zero_pages_pdf() -> bytes:
    """no_extractable_content: structurally valid PDF with zero pages."""
    pdf = pikepdf.new()
    out = io.BytesIO()
    pdf.save(out)
    return out.getvalue()


def build_tiff() -> bytes:
    """unsupported_format:tiff — real little-endian TIFF written by PIL."""
    buf = io.BytesIO()
    Image.new("RGB", (40, 40), (0, 120, 200)).save(buf, format="TIFF")
    return buf.getvalue()


def build_webp() -> bytes:
    """unsupported_format:webp — RIFF....WEBP container."""
    buf = io.BytesIO()
    Image.new("RGB", (40, 40), (0, 200, 120)).save(buf, format="WEBP")
    return buf.getvalue()


def build_heic() -> bytes:
    """unsupported_format:heic — ftyp box header (rejected at magic bytes,
    so a full HEIF payload is unnecessary)."""
    return struct.pack(">I", 24) + b"ftypheic" + b"heicmif1hevc" + b"\x00" * 64


def build_pixel_bomb_png() -> bytes:
    """resource_limit: PNG header claiming 60000x60000 (3.6 Gpx) in a tiny
    file — the size check fires from the header before any pixel decode."""
    ihdr = struct.pack(">IIBBBBB", 60000, 60000, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00" * 16)
    return (b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr)
            + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b""))


def build_many_objects_pdf(objects: int = 150) -> bytes:
    """resource_limit (object-count cap): tests shrink FDP_MAX_PDF_OBJECTS
    below this fixture's count."""
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(200, 200))
    # Reference every filler object from the Root, or pikepdf's save-time
    # garbage collection drops them and the fixture loses its object count.
    fillers = pikepdf.Array()
    for index in range(objects):
        fillers.append(pdf.make_indirect(pikepdf.Dictionary(FDPFiller=index)))
    pdf.Root.FDPFillers = pdf.make_indirect(fillers)
    out = io.BytesIO()
    pdf.save(out)
    return out.getvalue()


# ── Non-terminal rows ───────────────────────────────────────────────────────

def build_polyglot_jpeg() -> bytes:
    """polyglot: valid JPEG whose first 1KB also carries a %PDF- header
    (inside a COM segment, so image decoders ignore it)."""
    buf = io.BytesIO()
    Image.new("RGB", (60, 60), (120, 120, 0)).save(buf, format="JPEG")
    data = buf.getvalue()
    payload = b"%PDF-1.4 polyglot body"
    com = b"\xff\xfe" + struct.pack(">H", len(payload) + 2) + payload
    return data[:2] + com + data[2:]  # right after SOI


def build_owner_locked_pdf() -> bytes:
    """owner-locked but readable with the empty user password."""
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(200, 200))
    out = io.BytesIO()
    pdf.save(out, encryption=pikepdf.Encryption(owner="owner-pw", user="", R=4))
    return out.getvalue()


def build_active_content_pdf() -> bytes:
    """PDF carrying a /JavaScript name — flagged, NEVER executed."""
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(200, 200))
    pdf.Root.Names = pikepdf.Dictionary(
        JavaScript=pikepdf.Dictionary(Names=pikepdf.Array())
    )
    out = io.BytesIO()
    pdf.save(out)
    return out.getvalue()


def build_cmyk_jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("CMYK", (200, 160), (20, 40, 60, 10)).save(buf, format="JPEG")
    return buf.getvalue()


def build_progressive_jpeg() -> bytes:
    img = Image.new("RGB", (200, 160), (240, 240, 230))
    ImageDraw.Draw(img).text((20, 60), "progressive scan", fill=(10, 10, 20))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", progressive=True, quality=85)
    return buf.getvalue()


def build_16bit_png() -> bytes:
    buf = io.BytesIO()
    Image.new("I;16", (160, 120), 30000).save(buf, format="PNG")
    return buf.getvalue()


def build_palette_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (160, 120), (90, 140, 60)).convert(
        "P", palette=Image.Palette.ADAPTIVE
    ).save(buf, format="PNG")
    return buf.getvalue()


def build_alpha_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (160, 120), (90, 140, 60, 128)).save(buf, format="PNG")
    return buf.getvalue()


def build_screenshot_png() -> bytes:
    """born-digital / screenshot: large perfectly-flat regions, no sensor
    noise — must trip the §9.3 no-sensor guard."""
    img = Image.new("RGB", (480, 320), (246, 246, 248))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 480, 36], fill=(56, 100, 180))
    draw.rectangle([24, 70, 456, 110], fill=(255, 255, 255))
    draw.text((32, 80), "Invoice total: $1,200.00", fill=(20, 20, 30))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_recompressed_jpeg(generations: int = 3) -> bytes:
    """WhatsApp-style 2–4x recompression laundering."""
    img = Image.new("RGB", (320, 240), (250, 248, 244))
    ImageDraw.Draw(img).text((30, 100), "TOTAL DUE $1,200.00", fill=(20, 20, 30))
    data = None
    for quality in (90, 70, 55)[:generations]:
        buf = io.BytesIO()
        (img if data is None else Image.open(io.BytesIO(data)).convert("RGB")).save(
            buf, format="JPEG", quality=quality
        )
        data = buf.getvalue()
    return data


def build_corrupt_exif_jpeg() -> bytes:
    """corrupt EXIF: APP1 Exif segment whose TIFF body is garbage — parsers
    must degrade to a soft flag, never crash."""
    buf = io.BytesIO()
    Image.new("RGB", (120, 120), (180, 180, 60)).save(buf, format="JPEG")
    data = buf.getvalue()
    payload = b"Exif\x00\x00" + b"\xde\xad\xbe\xef" * 8  # invalid TIFF header
    app1 = b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
    return data[:2] + app1 + data[2:]


def build_animated_png() -> bytes:
    """animated PNG (acTL chunk): first frame processed, rest noted."""
    buf = io.BytesIO()
    Image.new("RGB", (80, 80), (10, 60, 110)).save(buf, format="PNG")
    data = buf.getvalue()
    magic, rest = data[:8], data[8:]
    ihdr_end = 4 + 4 + struct.unpack(">I", rest[:4])[0] + 4
    actl = _png_chunk(b"acTL", struct.pack(">II", 2, 0))  # 2 frames, loop
    return magic + rest[:ihdr_end] + actl + rest[ihdr_end:]


def build_tiny_jpeg() -> bytes:
    """tiny image: below every model's minimum input size."""
    buf = io.BytesIO()
    Image.new("RGB", (10, 10), (128, 128, 128)).save(buf, format="JPEG")
    return buf.getvalue()


def build_extreme_aspect_png() -> bytes:
    """extreme aspect ratio (30:1) at a width above the min-dim guard, so the
    aspect rule specifically is what fires."""
    buf = io.BytesIO()
    Image.new("RGB", (1200, 40), (200, 200, 200)).save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    EDGE.mkdir(parents=True, exist_ok=True)
    outputs = {
        # terminal rows
        "zero_byte.bin": b"",
        "garbage.bin": b"\x00\x01no-magic-here\x02\x03" * 8,
        "truncated.jpg": build_truncated_jpeg(),
        "encrypted.pdf": build_encrypted_pdf(),
        "zero_pages.pdf": build_zero_pages_pdf(),
        "sample.tiff": build_tiff(),
        "sample.webp": build_webp(),
        "sample.heic": build_heic(),
        "oversize.bin": b"\xa5" * 262_144,  # caps shrunk by the test
        "pixel_bomb.png": build_pixel_bomb_png(),
        "many_objects.pdf": build_many_objects_pdf(),
        # non-terminal rows
        "mismatch.pdf": (FIXTURES / "sample.png").read_bytes(),  # PNG named .pdf
        "polyglot.jpg": build_polyglot_jpeg(),
        "owner_locked.pdf": build_owner_locked_pdf(),
        "active_content.pdf": build_active_content_pdf(),
        "cmyk.jpg": build_cmyk_jpeg(),
        "progressive.jpg": build_progressive_jpeg(),
        "png_16bit.png": build_16bit_png(),
        "png_palette.png": build_palette_png(),
        "png_alpha.png": build_alpha_png(),
        "screenshot.png": build_screenshot_png(),
        "recompressed.jpg": build_recompressed_jpeg(),
        "corrupt_exif.jpg": build_corrupt_exif_jpeg(),
        "animated.png": build_animated_png(),
        "tiny.jpg": build_tiny_jpeg(),
        "extreme_aspect.png": build_extreme_aspect_png(),
    }
    for name, data in outputs.items():
        (EDGE / name).write_bytes(data)
    print(f"wrote {len(outputs)} edge fixtures to {EDGE}")


if __name__ == "__main__":
    main()
