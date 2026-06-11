"""
PDF coding-style fingerprint rules — DATA, not logic (§9.1).

Each PDF generator has a distinct code "fingerprint" — second-line binary
comment, object ordering, xref formatting, structural dictionaries it always
(or never) writes — independent of what the /Producer field claims. Seeded
from "Robust PDF Files Forensics Using Coding Style" (arXiv:2103.02702),
which reaches 100% on LibreOffice/LaTeX and 90%+ on Word with 192 rules.

TODO: expand this starter subset to the full 192-rule set from the paper.
The count is a target; the mechanism (weighted regex votes per generator,
compared against the claimed Producer/Creator) is the point.

Patterns are bytes regexes run against the RAW file — never against parsed
metadata, which is exactly what a forger rewrites.
"""

from __future__ import annotations

# {pattern: bytes regex, generator: canonical name, weight: vote strength}
RULES: list[dict] = [
    # ── pdfTeX / LaTeX ──
    {"pattern": rb"%PDF-1\.\d\s*\n%\xd0\xd4\xc5\xd8", "generator": "latex", "weight": 3.0},
    {"pattern": rb"/PTEX\.Fullbanner", "generator": "latex", "weight": 3.0},
    {"pattern": rb"/PTEX\.FileName", "generator": "latex", "weight": 2.0},
    {"pattern": rb"This is pdfTeX", "generator": "latex", "weight": 2.5},

    # ── LibreOffice / OpenOffice ──
    # LibreOffice writes the binary comment %äüöß (latin-1) on line 2.
    {"pattern": rb"%PDF-1\.\d\s*\n%\xe4\xfc\xf6\xdf", "generator": "libreoffice", "weight": 3.0},
    {"pattern": rb"/F\d+ \d+ 0 R\s*>>\s*/XObject", "generator": "libreoffice", "weight": 0.5},
    {"pattern": rb"ReferenceXObject", "generator": "libreoffice", "weight": 1.0},

    # ── Microsoft Word ──
    # Structural habits only — never the Producer/Creator echo itself, which
    # is exactly the field a forger rewrites. Word always emits tagged PDF.
    {"pattern": rb"/MarkInfo\s*<<\s*/Marked true", "generator": "word", "weight": 1.5},
    {"pattern": rb"/StructTreeRoot", "generator": "word", "weight": 1.0},
    {"pattern": rb"<xmp:CreatorTool>Microsoft", "generator": "word", "weight": 2.0},

    # ── Adobe Acrobat / Distiller ──
    {"pattern": rb"/Linearized 1", "generator": "acrobat", "weight": 1.0},
    {"pattern": rb"Adobe PDF Library", "generator": "acrobat", "weight": 2.0},
    {"pattern": rb"Acrobat Distiller", "generator": "acrobat", "weight": 2.0},
    {"pattern": rb"/PieceInfo", "generator": "acrobat", "weight": 1.0},

    # ── Ghostscript ──
    {"pattern": rb"%%Invocation:", "generator": "ghostscript", "weight": 3.0},
    {"pattern": rb"GPL Ghostscript", "generator": "ghostscript", "weight": 2.0},

    # ── qpdf / pikepdf (programmatic rewrite — itself a laundering tell) ──
    # qpdf writes the binary comment %¿÷¢þ on line 2.
    {"pattern": rb"%PDF-1\.\d\s*\n%\xbf\xf7\xa2\xfe", "generator": "qpdf", "weight": 3.0},

    # ── ReportLab (script-generated) ──
    {"pattern": rb"ReportLab Generated PDF", "generator": "reportlab", "weight": 3.0},
    {"pattern": rb"/Trans\s*<<\s*>>", "generator": "reportlab", "weight": 0.5},

    # ── Skia (Chrome print-to-PDF, many online editors) ──
    {"pattern": rb"Skia/PDF", "generator": "skia", "weight": 3.0},

    # ── Manual / script editors (no recognizable toolchain habits) ──
    # Hand-edited PDFs commonly break generator whitespace conventions:
    # an `obj` keyword without the generator's canonical spacing.
    {"pattern": rb"\d+ \d+ obj<<", "generator": "manual/script editor", "weight": 1.5},
]

# Which coding-style generator a claimed /Producer or /Creator string implies.
# Used to decide whether the claim and the observed fingerprint cohere.
CLAIMED_GENERATOR_KEYWORDS: dict[str, str] = {
    "microsoft": "word",
    "word": "word",
    "libreoffice": "libreoffice",
    "openoffice": "libreoffice",
    "pdftex": "latex",
    "latex": "latex",
    "xetex": "latex",
    "luatex": "latex",
    "acrobat": "acrobat",
    "adobe": "acrobat",
    "ghostscript": "ghostscript",
    "qpdf": "qpdf",
    "pikepdf": "qpdf",
    "reportlab": "reportlab",
    "skia": "skia",
    "chrome": "skia",
    "chromium": "skia",
}
