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

    # Synthesis (§10)
    FULLY_AI_GENERATED_PDF = "Fully AI-generated PDF"
    FULLY_SYNTHETIC_DOCUMENT = "Fully synthetic document image"


ALL_FORGERY_METHODS: frozenset[str] = frozenset(
    v
    for k, v in vars(ForgeryMethod).items()
    if not k.startswith("_") and isinstance(v, str)
)

# Non-method operational flags (internal; lowercase to distinguish from verbatim set).
# These appear in ModuleResult.forgery_method only for routing/flag events, NOT
# Reference-named forgery types, so they are intentionally excluded from ALL_FORGERY_METHODS.
FLAG_EXTENSION_MISMATCH = "extension/format mismatch"
FLAG_POLYGLOT = "polyglot file"
FLAG_ACTIVE_CONTENT = "active-content present"
FLAG_OWNER_LOCKED_PDF = "owner-locked pdf"

ALL_OPERATIONAL_FLAGS: frozenset[str] = frozenset({
    FLAG_EXTENSION_MISMATCH,
    FLAG_POLYGLOT,
    FLAG_ACTIVE_CONTENT,
    FLAG_OWNER_LOCKED_PDF,
})
