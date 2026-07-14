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

import re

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

# ── Consumer / online PDF editors — the "Sejda flattening" class (§9.1) ──
# These re-export ("flatten") a PDF into a single clean revision, ERASING the
# structural edit trace (extra xref revisions, appended objects, signed-range
# mismatch) that the deterministic modules depend on. A legitimate authoritative
# document (invoice, bill, discharge summary) is virtually never produced by a
# consumer/online editor, so the producer string itself is a high-precision
# tamper signal — it drives the hostile-editor hard floor in fusion.py.
#
# Covers BOTH editor-forgery scenarios:
#   - rebuilt-from-scratch (content pasted into an editor and re-exported), and
#   - a localized edit of a genuine original via such an editor.
# In both the file is re-emitted by the editor, so its producer fingerprint
# survives even when no per-edit diff is recoverable.
#
# Matched case-insensitively as a substring of /Producer or /Creator.
#
# SCOPE: interactive consumer/online PDF *editors* only — tools a person uses to
# open and modify an existing PDF. We deliberately EXCLUDE server-side
# generation libraries (FPDF/PyFPDF, iText, Apache PDFBox, TCPDF, ReportLab,
# cairo, wkhtmltopdf): those are the legitimate generators of real
# system-produced invoices, bills, and EHR documents, so floor-ing them would
# false-positive on authentic paperwork (e.g. a real PyFPDF-generated discharge
# summary). Programmatic generators are still covered as a weaker signal by the
# coding-style fingerprint RULES above when a claim contradicts them.
HOSTILE_EDITOR_PRODUCERS: dict[str, str] = {
    "sejda": "Sejda",
    "ilovepdf": "iLovePDF",
    "smallpdf": "Smallpdf",
    "pdf24": "PDF24",
    "pdfescape": "PDFescape",
    "pdffiller": "pdfFiller",
    "soda pdf": "Soda PDF",
    "sodapdf": "Soda PDF",
    "lightpdf": "LightPDF",
    "dochub": "DocHub",
    "foxit": "Foxit PDF Editor",
    "nitro": "Nitro Pro",
    "pdf-xchange": "PDF-XChange Editor",
    "pdfxchange": "PDF-XChange Editor",
    "pdfelement": "Wondershare PDFelement",
    "wondershare": "Wondershare PDFelement",
}

# A /Producer that is ONLY version numbers with no application name — e.g.
# Sejda's "3.0.35 (5.1.21)". Real authoritative tools name themselves in the
# Producer; a bare version string is characteristic of a library-backed
# re-export engine (the Sejda fingerprint observed on tampered43.pdf and the
# user's reproduction).
_BARE_VERSION_PRODUCER_RE = re.compile(
    r"^\s*v?\d+(?:\.\d+)+\s*(?:\(\s*v?\d+(?:\.\d+)+\s*\)\s*)?$"
)


# ── Programmatic generation engines (HTML→PDF, script→PDF renderers) ──────────
# These GENERATE documents from scratch (templates, code), unlike HOSTILE_EDITOR_PRODUCERS
# which EDIT existing documents. An engine producer alone is NOT a forgery signal —
# legitimate invoices, bills, and EHR docs are generated by these tools.
# They become a forgery signal ONLY when corroborated by a synthetic font tell
# (unembedded Type0/CID or renderer-default substitutes like Nimbus/URW) in
# synthesis/__init__.py._born_digital_synthetic().
#
# SCOPE RATIONALE: The false-positive guard is critical. discharge_13pg.pdf is
# generated by PyFPDF (a genuine EHR document); it must NOT be flagged. The
# corroboration check ensures engine alone → no floor.
GENERATION_ENGINE_PRODUCERS: dict[str, str] = {
    "weasyprint":       "WeasyPrint",
    "wkhtmltopdf":      "wkhtmltopdf",
    "skia/pdf":         "Skia (headless Chrome)",
    "headlesschrome":   "Headless Chrome",
    "chromium":         "Chromium",
    "puppeteer":        "Puppeteer",
    "playwright":       "Playwright",
    "prince":           "Prince",
    "princexml":        "Prince",
    "reportlab":        "ReportLab",
    "fpdf":             "FPDF/PyFPDF",
    "pyfpdf":           "FPDF/PyFPDF",
    "tcpdf":            "TCPDF",
    "dompdf":           "dompdf",
    "jspdf":            "jsPDF",
    "pdfkit":           "pdfkit",
    "pdfmake":          "pdfmake",
    "itext":            "iText",
    "cairo":            "cairo",
    "pango":            "Pango/cairo",
}


def classify_generation_engine(
    producer: str | None, creator: str | None
) -> str | None:
    """Human-readable label if the producer/creator marks a programmatic PDF
    generation engine, else None.

    This is NOT a forgery signal by itself — see GENERATION_ENGINE_PRODUCERS
    comment. Used by synthesis._born_digital_synthetic() which requires
    corroboration with a synthetic font tell.
    """
    for value in (producer, creator):
        if not value:
            continue
        lowered = value.lower()
        for marker, label in GENERATION_ENGINE_PRODUCERS.items():
            if marker in lowered:
                return label
    return None


def classify_hostile_editor(
    producer: str | None, creator: str | None
) -> str | None:
    """Human-readable label if the producer/creator marks a consumer/online PDF
    editor or a bare-version re-export engine, else None.

    Known editors first (most specific); then the bare-version heuristic on the
    /Producer (Creator may legitimately hold a document title, so the
    nameless-tool signal is read from Producer only).
    """
    for value in (producer, creator):
        if not value:
            continue
        lowered = value.lower()
        for marker, label in HOSTILE_EDITOR_PRODUCERS.items():
            if marker in lowered:
                return label
    if producer and _BARE_VERSION_PRODUCER_RE.match(producer):
        return f"unnamed re-export engine (Producer={producer.strip()!r})"
    return None
