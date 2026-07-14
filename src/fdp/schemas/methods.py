"""
Frozen forgery-method string constants.

Rules (from CLAUDE.md hard invariants + FORGERY_METHODS.md):
- ModuleResult.forgery_method MUST equal one of these strings exactly.
- Modules import from here; never write a method string as a literal.
- tests/test_contract.py asserts every emitted name is in ALL_FORGERY_METHODS.
"""

from __future__ import annotations


class ForgeryMethod:
    # PDF Pipeline (§9.1)
    DIRECT_OBJECT_EDITING = "Direct text/object editing"
    INCREMENTAL_UPDATE_ATTACKS = "Incremental update attacks"
    METADATA_MANIPULATION = "Metadata manipulation"
    PRODUCER_TOOL_IDENTITY_FORGERY = "Producer-tool identity forgery"
    DIGITAL_SIGNATURE_BYPASS = "Digital signature bypass"
    EMBEDDED_IMAGE_TAMPERING = "Embedded image tampering"
    PRINT_AND_RESCAN_LAUNDERING = "Print-and-rescan laundering"

    # JPEG Pipeline (§9.2)
    DIRECT_PIXEL_EDIT_RESAVE = "Direct pixel edit + re-save"
    SPLICING = "Splicing"
    COPY_MOVE = "Copy-move"
    TAMPERED_TEXT_JPEG = "Tampered text in document JPEG"
    RECOMPRESSION_LAUNDERING = "Recompression laundering"
    EXIF_METADATA_FORGERY = "EXIF metadata forgery"
    AI_INPAINTING = "AI inpainting / generative fill"
    EXPLAINABLE_DETECTION = "Explainable / investigator-ready detection"

    # PNG Pipeline (§9.3) — SPLICING and COPY_MOVE reuse the same verbatim strings
    OBJECT_REMOVAL_BG_CLONING = "Object removal + background cloning"
    CFA_BAYER_DISRUPTION = "CFA / Bayer pattern disruption"
    PNG_CHUNK_TAMPERING = "PNG metadata / chunk tampering"
    TAMPERED_TEXT_PNG = "Tampered text in document PNG"

    # PDF Pipeline extension — font forensics
    FONT_RESOURCE_TAMPERING = "Font resource tampering"

    # Synthesis (§10)
    FULLY_AI_GENERATED_PDF = "Fully AI-generated PDF"
    FULLY_SYNTHETIC_DOCUMENT = "Fully synthetic document image"


ALL_FORGERY_METHODS: frozenset[str] = frozenset(
    v
    for k, v in vars(ForgeryMethod).items()
    if not k.startswith("_") and isinstance(v, str)
)


class EvidenceTag:
    """Frozen §5 output-tag strings — the verbatim `Evidence.tag` values.

    Like ForgeryMethod, these are defined ONCE here so derived views
    (e.g. synthesis/overlay.py) import them instead of writing tag literals.
    Values mirror the `Evidence.tag` Literal in schemas/results.py exactly;
    tests/test_overlay.py guards that the overlay manifest only emits members
    of ALL_EVIDENCE_TAGS.
    """
    PIXEL_MASK = "PIXEL_MASK"
    BYTE_OBJECT_RANGE = "BYTE_OBJECT_RANGE"
    METADATA_FLAG = "METADATA_FLAG"
    MASK_RATIONALE = "MASK_RATIONALE"
    REVISION_CHAIN = "REVISION_CHAIN"
    SIGNATURE_FLAG = "SIGNATURE_FLAG"
    RISK_SCORE = "RISK_SCORE"


ALL_EVIDENCE_TAGS: frozenset[str] = frozenset(
    v
    for k, v in vars(EvidenceTag).items()
    if not k.startswith("_") and isinstance(v, str)
)

# Non-method operational flags (internal; lowercase to distinguish from verbatim set).
# These appear in ModuleResult.forgery_method only for routing/flag events, NOT
# Reference-named forgery types, so they are intentionally excluded from ALL_FORGERY_METHODS.
FLAG_EXTENSION_MISMATCH = "extension/format mismatch"
FLAG_POLYGLOT = "polyglot file"
FLAG_ACTIVE_CONTENT = "active-content present"
FLAG_OWNER_LOCKED_PDF = "owner-locked pdf"
# Provenance: the JPEG carries a non-standard (image-editor class) quantization
# table — a weak signal that a doc claiming to be a scan/photo was saved by an
# editor (Photoshop/GIMP). From compression-context triage (compression_context.py).
FLAG_NONSTANDARD_QTABLE = "non-standard quantization table"
# ROADMAP A3: a page was routed via the scanned-PDF loophole (§8.2) — a flat
# image wrapper with no object tree, so PDF structural forensics was never run
# on it (there was no structure to analyze). Fusion must see "structure was
# bypassed" explicitly rather than infer it from the absence of PDF modules.
FLAG_SCANNED_STRUCTURAL_BYPASS = "scanned_structural_bypass"

ALL_OPERATIONAL_FLAGS: frozenset[str] = frozenset({
    FLAG_EXTENSION_MISMATCH,
    FLAG_POLYGLOT,
    FLAG_ACTIVE_CONTENT,
    FLAG_OWNER_LOCKED_PDF,
    FLAG_NONSTANDARD_QTABLE,
    FLAG_SCANNED_STRUCTURAL_BYPASS,
})

# Plain-text UI explanations for every frozen forgery method.
# Keyed by the verbatim ForgeryMethod string; consumed by ModuleResult's
# model_validator to auto-populate the `explanation` field.
METHOD_EXPLANATIONS: dict[str, str] = {
    # PDF structural
    ForgeryMethod.DIRECT_OBJECT_EDITING: (
        "Checks the PDF's internal code for newly inserted or altered text blocks."
    ),
    ForgeryMethod.INCREMENTAL_UPDATE_ATTACKS: (
        "Scans the document's hidden 'Save' history to reveal earlier, unaltered"
        " versions of the file."
    ),
    ForgeryMethod.METADATA_MANIPULATION: (
        "Verifies if the file's creation dates and history match its internal timestamps."
    ),
    ForgeryMethod.PRODUCER_TOOL_IDENTITY_FORGERY: (
        "Checks if the software claimed to have created the PDF matches its actual"
        " underlying coding footprint."
    ),
    ForgeryMethod.DIGITAL_SIGNATURE_BYPASS: (
        "Validates cryptographic signatures to ensure the document wasn't changed"
        " after it was signed."
    ),
    ForgeryMethod.FONT_RESOURCE_TAMPERING: (
        "Checks if the document's fonts are consistent with a single creator — "
        "fonts from multiple tools (e.g. Word + LibreOffice + Acrobat) on the same "
        "page indicate content was merged from different sources."
    ),
    # Image / pixel methods (shared across JPEG and PNG where noted)
    ForgeryMethod.DIRECT_PIXEL_EDIT_RESAVE: (
        "Detects areas where an image was edited and re-saved, leaving unequal"
        " compression traces."
    ),
    ForgeryMethod.EXIF_METADATA_FORGERY: (
        "Compares the image's claimed camera data (like GPS or model) against the"
        " actual sensor noise to catch swapped metadata."
    ),
    ForgeryMethod.TAMPERED_TEXT_JPEG: (
        "Analyzes the sharp visual edges around letters and numbers to spot localized"
        " text replacements."
    ),
    ForgeryMethod.TAMPERED_TEXT_PNG: (
        "Analyzes the sharp visual edges around letters and numbers to spot localized"
        " text replacements."
    ),
    ForgeryMethod.COPY_MOVE: (
        "Detects if a section of the document (like a signature or stamp) was copied"
        " and pasted somewhere else within the same image."
    ),
    ForgeryMethod.OBJECT_REMOVAL_BG_CLONING: (
        "Detects if a section of the document was copied and pasted somewhere else"
        " within the same image."
    ),
    ForgeryMethod.RECOMPRESSION_LAUNDERING: (
        "Identifies if an image was repeatedly compressed (e.g., sent via WhatsApp)"
        " in an attempt to hide underlying digital forgeries."
    ),
    ForgeryMethod.EXPLAINABLE_DETECTION: (
        "Uses an AI vision model to provide a plain-text rationale explaining exactly"
        " why a region looks tampered with."
    ),
    ForgeryMethod.SPLICING: (
        "Analyzes microscopic sensor noise or compression traces to identify if foreign"
        " image elements were pasted in."
    ),
    ForgeryMethod.CFA_BAYER_DISRUPTION: (
        "Checks the microscopic color-filter grid for disruptions caused by pixel manipulation."
    ),
    ForgeryMethod.PNG_CHUNK_TAMPERING: (
        "Checks hidden data chunks to ensure the file's history hasn't been spoofed."
    ),
    ForgeryMethod.AI_INPAINTING: (
        "Uses an AI vision model to provide a plain-text rationale explaining exactly"
        " why a region looks tampered with."
    ),
}
