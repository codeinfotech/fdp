# Frozen Forgery-Method Strings (verbatim contract)

> **Why this file exists.** `ModuleResult.forgery_method` (ARCHITECTURE.md §5)
> must match `document_forgery_reference.html` **exactly as written there**.
> §13 makes the Reference the tiebreaker. The single most likely way the
> contract breaks is *name drift* — a module emitting "Direct text editing"
> when the Reference says "Direct text/object editing". Freeze the strings here,
> define them **once** as constants in `src/fdp/schemas/methods.py`, and add a
> test that every emitted `forgery_method` is a member of this frozen set.

## How to use
1. Transcribe each string below into `schemas/methods.py` as an enum/constants.
2. Every module imports its method name from there — never a string literal.
3. `tests/test_contract.py` asserts the set of emitted names ⊆ this frozen set.

## PDF Pipeline (§9.1)

| Module file | `forgery_method` (verbatim) | Output tag |
|---|---|---|
| `object_tree.py` | `Direct text/object editing` | `BYTE_OBJECT_RANGE` |
| `xref_revisions.py` | `Incremental update attacks` | `REVISION_CHAIN` |
| `metadata_regex.py` | `Metadata manipulation` | `METADATA_FLAG` |
| `metadata_regex.py` | `Producer-tool identity forgery` | `METADATA_FLAG` |
| `signature.py` | `Digital signature bypass` | `SIGNATURE_FLAG` |
| `embedded_images.py` | `Embedded image tampering` | (handoff → PIXEL_MASK) |
| `embedded_images.py` | `Print-and-rescan laundering` | (handoff → PIXEL_MASK) |
| `font_analysis.py` | `Font resource tampering` | `METADATA_FLAG` |

## JPEG Pipeline (§9.2)

| Module file | `forgery_method` (verbatim) | Output tag |
|---|---|---|
| `catnet.py` | `Direct pixel edit + re-save` | `PIXEL_MASK` |
| `catnet.py` | `Splicing` | `PIXEL_MASK` |
| `mantranet.py` | `Copy-move` | `PIXEL_MASK` |
| `doctamper.py` | `Tampered text in document JPEG` | `PIXEL_MASK` |
| `trufor.py` | `Recompression laundering` | `PIXEL_MASK` |
| `exif_metadata.py` | `EXIF metadata forgery` | `METADATA_FLAG` |
| `mllm_rationale.py` | `AI inpainting / generative fill` | `MASK_RATIONALE` |
| `mllm_rationale.py` | `Explainable / investigator-ready detection` | `MASK_RATIONALE` |

## PNG Pipeline (§9.3)

| Module file | `forgery_method` (verbatim) | Output tag |
|---|---|---|
| `prnu_noiseprint.py` | `Splicing` | `PIXEL_MASK` |
| `iml_vit.py` | `Copy-move` | `PIXEL_MASK` |
| `iml_vit.py` | `Object removal + background cloning` | `PIXEL_MASK` |
| `mantranet.py` | `Copy-move` | `PIXEL_MASK` |
| `mantranet.py` | `Object removal + background cloning` | `PIXEL_MASK` |
| `cfa_trufor.py` | `CFA / Bayer pattern disruption` | `PIXEL_MASK` |
| `chunk_metadata.py` | `PNG metadata / chunk tampering` | `METADATA_FLAG` |
| `doctamper_textsleuth.py` | `Tampered text in document PNG` | `MASK_RATIONALE` |

## Synthesis (§10)

| Source | `forgery_method` (verbatim) | Output tag |
|---|---|---|
| fully-synthetic decision | `Fully AI-generated PDF` | `RISK_SCORE` |
| fully-synthetic decision | `Fully synthetic document image` | `RISK_SCORE` |

## Output tags (§5 — also frozen)
`PIXEL_MASK` · `BYTE_OBJECT_RANGE` · `METADATA_FLAG` · `MASK_RATIONALE` ·
`REVISION_CHAIN` · `SIGNATURE_FLAG` · `RISK_SCORE`

## Settled ambiguity (§13)
`mllm_rationale.py` fires for two methods. It emits **`AI inpainting /
generative fill`** when a diffusion/inpainting signal is the driver, and
**`Explainable / investigator-ready detection`** when invoked only to add a
rationale to another module's hit. Both strings are frozen above.

## Non-method flags (not in the Reference table — internal, lowercased to distinguish)
These are operational flags, NOT Reference forgery methods. Keep them lowercase
so a test can tell them apart from the frozen verbatim set:
`extension/format mismatch`, `polyglot file`, `active-content present`,
`owner-locked pdf`, `non-standard quantization table`.
