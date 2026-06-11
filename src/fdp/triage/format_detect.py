"""
True-format detection (ARCHITECTURE.md §8.1) — NEVER trust the extension.

The decision table from the spec, implemented directly on magic bytes:
  %PDF-                       → application/pdf
  FF D8 FF                    → image/jpeg
  89 50 4E 47 0D 0A 1A 0A     → image/png
  49 49 2A 00 / 4D 4D 00 2A   → TIFF   (unsupported → terminal REJECT)
  RIFF....WEBP                → WEBP   (unsupported → terminal REJECT)
  ....ftypheic/heix/hevc/mif1 → HEIC   (unsupported → terminal REJECT)

Unsupported-but-plausible formats are REJECTed, never converted: re-encoding
destroys forensic signal and a silently-converted file breaks chain of custody.

extension≠true-format is itself a weak forgery signal (CLAUDE.md invariant #3):
the caller turns `extension_mismatch`/`polyglot` into METADATA_FLAG
ModuleResults.
"""

from __future__ import annotations

from pathlib import PurePosixPath

from pydantic import BaseModel

# The PDF spec permits the %PDF- header anywhere in the first 1024 bytes.
_PDF_HEADER_WINDOW = 1024

_EXTENSION_FORMATS = {
    ".pdf": "application/pdf",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
}

_UNSUPPORTED_LABELS = {"tiff": "tiff", "webp": "webp", "heic": "heic"}


class FormatDetection(BaseModel):
    # MIME for supported formats; None when magic bytes match nothing we know.
    true_format: str | None = None
    # Set for plausible-but-unsupported formats → REJECT unsupported_format:<fmt>.
    unsupported: str | None = None
    extension_mismatch: bool = False
    claimed_extension: str | None = None
    polyglot: bool = False
    polyglot_detail: str | None = None


def _magic_at_offset_zero(data: bytes) -> str | None:
    """Identify a format purely from the bytes at offset 0."""
    if data.startswith(b"%PDF-"):
        return "application/pdf"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"II*\x00") or data.startswith(b"MM\x00*"):
        return "tiff"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data[4:12] in (b"ftypheic", b"ftypheix", b"ftyphevc", b"ftypmif1"):
        return "heic"
    return None


def detect_format(data: bytes, filename: str | None = None) -> FormatDetection:
    primary = _magic_at_offset_zero(data)

    # PDF header is valid anywhere in the first 1KB. If offset 0 matched another
    # format AND a PDF header lurks in that window, the file is valid as two
    # formats — a polyglot (§8.1.4): route by the primary header, flag it.
    pdf_in_window = b"%PDF-" in data[:_PDF_HEADER_WINDOW]
    polyglot = False
    polyglot_detail = None
    if primary is None and pdf_in_window:
        primary = "application/pdf"
    elif primary not in (None, "application/pdf") and pdf_in_window:
        polyglot = True
        polyglot_detail = f"valid as {primary} (primary header) and as PDF (header in first 1KB)"

    detection = FormatDetection(polyglot=polyglot, polyglot_detail=polyglot_detail)

    if primary in _UNSUPPORTED_LABELS:
        detection.unsupported = _UNSUPPORTED_LABELS[primary]
        return detection
    detection.true_format = primary

    if filename and primary is not None:
        ext = PurePosixPath(filename).suffix.lower()
        claimed = _EXTENSION_FORMATS.get(ext)
        if claimed is not None and claimed != primary:
            detection.extension_mismatch = True
            detection.claimed_extension = ext
    return detection
