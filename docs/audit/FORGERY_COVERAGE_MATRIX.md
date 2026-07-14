# FDP Forgery-Coverage Matrix

**Audit date:** 2026-07-02 · **Branch:** `phase6-7-completion` · **Method:** read-only, code-first (code wins over docs; disagreements flagged).

## How to read this

Each cell is **Strong / Partial / Weak / None**, judged on the *whole chain*, not just whether a detector file exists:
triage routes it → a detector fires → fusion/calibration does not zero it out → it survives the worst-case rollup → it produces evidence.

**A detector that is calibrated or weighted to base rate is scored as OFF here**, because it cannot change a verdict. That reclassifies several nominally-present detectors (ManTraNet, CAT-Net-as-corroborator, all seven PNG neural modules, DocTamper-PNG) as non-contributing on the current distribution.

**Backend reality on this machine:** default `FDP_MODEL_BACKEND=stub` (`src/fdp/config.py:29`). Under `mps`, five light detectors get real adapters (CAT-Net, ManTraNet, TruFor, IML-ViT, DocTamper); **SDiFL, ForgerySleuth, FakeShield, TextSleuth always fall back to the stub** (`registry.py` `mps_capable=False`, L120/141). Everything that depends on those four is **not actually covered on any local backend** — matrix scores that as None with a "(stub-only)" note.

Legend for the "who owns it" columns: **PDF** = `pipelines/pdf_structural` + triage; **JPEG** = `pipelines/jpeg`; **PNG** = `pipelines/png`; **X-cut** = synthesis (arithmetic, CARE, registry, cross-doc reuse, co-location, fully-synthetic, fusion).

---

## Matrix

### A. Content edits on images

| Forgery type | PDF | JPEG | PNG | X-cut | Justification (file:line) |
|---|---|---|---|---|---|
| A1 Splicing (paste from another doc) | n/a | **Partial** | **Weak** | Weak | JPEG: ADQ/NADQ/BAG all target splice grid breaks (`jpeg/adq.py`, `nadq.py`, `bag.py`) and are live in the learned head (`fusion_head.yaml`: nadq 0.72, bag 0.48). PNG: only `png.noise_residual` is live (`weights.yaml:102` w=6.0); PRNU/TruFor that should own splicing are **zeroed** (`weights.yaml:85-86`). Co-location can escalate two families on one region (`co_location.py`). |
| A2 Copy-move within image | n/a | **None** | **Weak** | Weak | JPEG ManTraNet weight **0.0** (`weights.yaml:41`, AUC 0.22, inverted). PNG `png.copy_move` (ORB keypoint offset cluster, `_classical.py:92`) exists but weight **0.0** (`weights.yaml:89`, "silent on all docs"). Only co-location's `png.iml_vit`/`png.mantranet` family membership survives — but those modules are themselves zeroed, so co-location gets no copy-move region. Effectively uncovered. |
| A3 Erase-and-retype text (classical editor) | Partial | **Weak** | **Weak** | Partial | The modal claims-fraud case. JPEG DocTamper is the domain specialist but calibrated to base rate 0.5 (`module_calibration.yaml:43-46`) + weight 0.4 + learned-head coeff −0.04 → cannot move a verdict; it survives *only* via the forced-review text-tamper trigger (`synthesis/__init__.py:200-216`). PNG DocTamper weight 0.0 **and** its forced-review path is dead because the trigger requires `weight_for>0` (`__init__.py:207`). X-cut arithmetic/CARE catch it *only if the retype breaks a number* (see B). PDF: font-anomaly localization if the retype uses a new font subset (`object_tree.py:140`, `font_analysis.py`). |
| A4 AI inpainting / generative fill | None(stub) | **None(stub)** | **None(stub)** | None(stub) | SDiFL + ForgerySleuth/FakeShield are the only detectors and are **stub on every local backend**. Forced-review does fire "AIGC unavailable → route to human" when band≠clear (`__init__.py:245-253`), which is the honest mitigation, but there is **no actual detection**. This is the single biggest capability gap. |
| A5 Object/field removal + bg cloning | n/a | None | **Weak** | Weak | PNG `png.inpainting` (interior-smooth-region, `_classical.py:159`) targets it but weight **0.0** (`weights.yaml:90`). IML-ViT/ManTraNet zeroed. `png.noise_residual` may catch the fill's noise discontinuity incidentally. |
| A6 Resolution-mismatched patch | n/a | **Weak** | **Weak** | — | No dedicated resolution/edge-consistency detector. NADQ (grid phase) and noise_residual catch it only incidentally. |
| A7 Flat overlay text (opaque box, flattened) | Partial | Weak | Weak | Partial | On PDF this is the hostile-editor/flatten class — caught structurally via producer fingerprint hard floor (`fusion.py:151`). On images only ELA/noise_residual incidentally. |

### B. Text/number-specific

| Forgery type | PDF | JPEG | PNG | X-cut | Justification |
|---|---|---|---|---|---|
| B1 Single-digit / amount edit | Partial | Weak | Weak | **Strong (if arithmetic breaks)** | If the edit breaks qty×rate or a subtotal, arithmetic floors at 0.6 (`weights.yaml:109`, `arithmetic.py`, `fully_synthetic.py:176`). If the number is internally consistent, falls back to the weak text-tamper detectors in B/A3. |
| B2 Date edits | Partial | None | None | **Partial** | CARE entity rules check date ordering / age-DOB coherence (rulebook rules 19-63, `care_rules/`). PDF metadata date coherence (`metadata_regex.py:76`). No pixel-level date-tamper unless it also trips text-tamper. |
| B3 Name / ID edits | Weak | None | None | **Partial** | CARE GSTIN checksum+state, gender↔salutation↔relation coherence (rules 38-46). Registry NPI check (`registry_client.py`). No pixel detection. |
| B4 Words-vs-figures mismatch | n/a | n/a | n/a | **Strong** | CARE critical rule (premium words≠figures), critical floor 0.65 (`weights.yaml:128`). Runs on OCR'd images too (`tasks.py:159`). |
| B5 Line-item arithmetic (qty×rate≠total) | **Strong** | **Partial** | **Partial** | **Strong (PDF) / Partial (image)** | PDF: real row-level `check_rows` via pdfplumber (`content_extract.py:415`, `arithmetic.py:138`). **Images: rows never populated — only the amounts subset-sum fallback runs** (`fully_synthetic.py:176-191`), and only if OCR is installed (PaddleOCR/Tesseract). See GAP #6. |
| B6 GST / tax math | n/a | via OCR | via OCR | **Strong** | CARE GST-arithmetic critical rule (rules 38-40), critical floor. |
| B7 Added/deleted line items | Weak | None | None | **Partial** | Only caught if the subtotal stops reconciling (arithmetic). No layout/renumbering consistency detector. |
| B8 Consistent inflation (math still sums) | None | None | None | **Weak** | Pure semantic. Only CARE outlier rules / human review. Out of reach of forensics by construction. |

### C. Full synthesis

| Forgery type | PDF | JPEG | PNG | X-cut | Justification |
|---|---|---|---|---|---|
| C1 Fully AI-generated image | n/a | None(stub) | None(stub) | **Weak** | AIGC/SDiFL signal is stub/unavailable (`fully_synthetic.py:129`). Verdict leans on NPI + arithmetic + reuse; `born_digital_synthetic` is a PDF-font path only. Forced-review-on-unavailable is the safety net, not detection. |
| C2 Template / program-generated fake | **Partial** | n/a | n/a | **Partial** | PDF: born-digital engine + synthetic-font floor 0.85 (`fusion.py:157`, `_born_digital_synthetic` `__init__.py:127`). Registry + arithmetic + cross-doc reuse at X-cut. Requires the corroboration guard (engine alone won't fire). |
| C3 LLM-authored native PDF (clean structure) | **Weak** | n/a | n/a | **Partial** | By construction structure is clean; only registry + arithmetic + CARE semantic rules + font tell can catch it. No structural signal exists to find. |
| C4 Cross-claim reuse | n/a | n/a | n/a | **Strong** | pHash+dHash both-must-agree, Hamming≤8, corpus query, floor 0.7 that overrides even a valid signature (`perceptual_hash.py`, `cross_doc.py`, `fusion.py:144`). Only weakness: tight threshold vs heavy crop (GAP). |

### D. Recompression & laundering

| Forgery type | PDF | JPEG | PNG | X-cut | Justification |
|---|---|---|---|---|---|
| D1 Double/multiple JPEG | n/a | **Strong** | n/a | — | ADQ comb (`adq.py`), global double-JPEG strength (`compression_context.py:51`), benign-double gating downweights ghost/BAG ×0.7 (`jpeg/__init__.py:120`). |
| D2 Editor re-save quant-table provenance | n/a | **Strong**† | n/a | — | `qtable_fingerprints.classify_source` computes standard IJG tables and flags `non_standard` = editor class (`qtable_fingerprints.py:61`). †**Currently failing in `.venv`** (jpegio missing) — see WIP note; works under Anaconda. |
| D3 Screenshot laundering | n/a | Partial | **Partial** | Partial | `recapture.py` FFT moiré detector + `sensor_guard` neutralizes PRNU/CFA on no-sensor inputs without killing text-tamper (`sensor_guard.py`, good design). But the actual re-typed content still needs A3/B, which are weak. |
| D4 Print-then-rescan | n/a | Weak | Weak | **Weak** | By design only image text-tamper (weak) + cross-doc reuse can catch it (matches Reference). Recapture detects the *rescan* act, not the forgery. |
| D5 Format-shift laundering (JPEG↔PNG) | n/a | n/a | **None** | **None** | Confirmed gap: PNG pipeline never looks for DCT/double-quant history (`png/__init__.py:5-7`); triage routes purely by current magic bytes and carries **no cross-format provenance suspicion**. See GAP #1. |
| D6 Resize/crop to break grid | n/a | **Partial** | n/a | — | NADQ handles phase-shifted grids; BAG/ADQ abstain when the grid is destroyed (correct, but then no signal). |
| D7 Benign recompression (FP control) | n/a | **Strong** | Strong | — | Laundering confidence downscale (`jpeg/__init__.py:139`), recapture scale, quality-aware confidence (`_quality_confidence`). This is the false-positive side and it is well handled. |

### E. PDF structural

| Forgery type | PDF | Justification |
|---|---|---|
| E1 Incremental-update overlay | **Strong** | `xref_revisions.py` %%EOF count + object diff; `object_tree.py` prong-1. Weights 3.0/2.5 dominate the aggregate (`weights.yaml:21-22`). |
| E2 Xref squash / linearized re-save | **Weak** | A full rewrite collapses to 1 revision → xref scores 0. Backstopped by producer/hostile-editor floor (`metadata_regex.py:184`, `fusion.py:151`) and font anomaly, not by revision counting. |
| E3 Shadow attack vs signature | **Partial** | Byte-range geometry (bytes after signed span) always checked (`signature.py:105`); **cryptographic digest only when poppler `pdfsig` is installed — it is NOT on this machine**. Length-consistent wrapping attacks pass in structural-only mode. |
| E4 Object-stream (`/ObjStm`) injection | **Weak** | Raw `N G obj` byte scan can't see objects packed inside compressed object streams (`xref_revisions.py`/`object_tree.py`). Flagged inference. |
| E5 Font substitution / subset tamper | **Strong** | `font_analysis.py` 7 sub-signals (mixed origin, placeholder subset, unembedded Type0/CID, renderer defaults). Blind only when the retype reuses the *same* embedded subset. |
| E6 Producer/metadata spoof | **Strong** | 21-regex coding-style fingerprint vs claimed Producer (`coding_style_rules.py`, `metadata_regex.py:165`). See brittleness note below. |
| E7 Text-layer-edited-over-scan | **None** | Confirmed: no cross-check of PDF text layer against OCR of the rendered raster (`content_extract.py:411` PDF path and image path are mutually exclusive). See GAP. |
| E8 Encrypted / active-content evasion | **Strong** | Terminal reject `encrypted_pdf`; passive byte-scan for `/JS /Launch /EmbeddedFile`, never dereferenced (`pdf_classify.py:35,172`). |
| E9 Scanned-PDF loophole abuse | **Partial** | Image is extracted and routed (`router.py:252`), `source_kind="scanned_image"` travels — **but no "structural analysis was bypassed" suspicion flag reaches fusion**, and a zero-native-page PDF runs **no** structural module at all. See GAP #9. |
| E10 Mixed-media page attack | **Strong** | Per-page split + worst-case rollup (`rollup.py`, `router.py`). |
| E11 Polyglot / extension mismatch | **Strong** | Magic-byte triage, routed by true format + weak flag (`format_detect.py`, `router.py:120`). Minor blind spot: PDF-primary-with-hidden-second-format not flagged. |

### F. Metadata & provenance

| Forgery type | PDF | JPEG | PNG | Justification |
|---|---|---|---|---|
| F1 EXIF strip vs spoof | n/a | **Partial** | n/a | `exif_metadata.py` checks editor Software, capture-vs-modify order, partial strip. **Noiseprint device cross-check is a stub** (`exif_metadata.py:120`). |
| F2 Timestamp manipulation | **Strong** | Partial | Partial | PDF ModDate/CreationDate/TZ coherence (`metadata_regex.py:76`); PNG tIME vs Creation-Time (`chunk_metadata.py:157`); CARE date rules. |
| F3 C2PA provenance | None | None | None | Not implemented anywhere (expected — not in Reference). |
| F4 Scanner-fingerprint spoof | n/a | Weak | Weak | Only via editor-software list; no positive scanner-model signal validation (device cross-check stubbed). |

### G. Domain / semantic

| Forgery type | Owner | Score | Justification |
|---|---|---|---|
| G1 Forged seal/stamp/signature/logo | — | **None** | No stamp/seal/signature verifier anywhere in the codebase (grep-confirmed absence). Entirely on the human reviewer. |
| G2 Hospital letterhead reuse | X-cut | **Partial** | Cross-doc reuse (if the *image* repeats) + registry. Not if letterhead is re-typed. |
| G3 Pixel-clean fabricated content | X-cut | **Weak** | Registry + arithmetic + CARE only. If the provider is real and the math is consistent, nothing catches it. |
| G4 CARE-rule evasion (math passes, still fraud) | X-cut | **Weak** | Only non-critical CARE outlier rules / human review. |
| G5 Phantom billing / upcoding | — | **None** | Systemic-fraud boundary; out of scope for document forensics. Flag as a known boundary, not a defect. |

---

## Top-10 end-to-end traces (triage → detect → fuse → rollup → evidence)

1. **Native-PDF amount edit (E1/B1):** triage→native PDF→`object_tree`+`xref_revisions` fire high (w 3.0/2.5)→soft aggregate dominated→calibrated→rollup worst-page→BYTE_OBJECT_RANGE + REVISION_CHAIN evidence. **Covered end-to-end.**
2. **Hostile-editor flatten (E2/A7):** producer fingerprint→`metadata_flag.hostile_editor`→`_hostile_editor_detected`→hard floor 0.85→likely_forged. **Covered** (the dilution trap is explicitly defeated by the hard rule).
3. **Cross-claim reuse (C4):** page hash stored→`cross_doc.find_reuse_hits`→`real_reuse`→floor 0.7 overrides signature ceiling. **Covered.**
4. **GST words≠figures (B4/B6):** OCR→InsuranceFields→CARE critical→floor 0.65. **Covered on images too.**
5. **Native-PDF line-item math (B5):** pdfplumber rows→`check_rows` False→floor 0.6. **Covered.**
6. **Image line-item math (B5, image):** OCR amounts→subset-sum fallback only→floor 0.6 **iff OCR installed**; row-level qty×rate never runs. **Partial — degrades silently with no OCR.**
7. **JPEG splice (A1/D1):** ADQ/NADQ/BAG→learned head→co-location if 2 families agree on an amount token→floor 0.7. **Covered when the grid signal survives.**
8. **JPEG erase-retype (A3):** DocTamper calibrated to 0.5, weight 0.4, head −0.04 → does **not** raise risk; survives only as forced-review text-tamper trigger (needs conf≥0.85 + mask). **Partial — routes to human, never auto-convicts.**
9. **AI inpainting on any image (A4):** SDiFL stub→`aigc_unavailable`→forced review if band≠clear. **Not detected; routed to human only if something else already lifted it off "clear."** If the doc is otherwise clean, it passes as clear. **Effectively uncovered.**
10. **Scanned-PDF-wrapped forged image (E9):** routed to image pipeline with `source_kind=scanned_image`; if the forgery is an erase-retype (A3) the weak image text-tamper stack applies and no bypass-suspicion is added. **Partial/Weak.**

---

## Summary of what is genuinely load-bearing today

- **PDF structural (deterministic): the strongest half of the system.** Object-tree, xref, metadata/producer, font analysis, hard-rule floors are real, weighted to dominate, and well-tested.
- **JPEG discrimination rests on ELA + NADQ + BAG + arithmetic** (learned-head coefficients and calibration curves), **not** on the neural models. CAT-Net, ManTraNet, DocTamper are down/zero/anti-weighted on this domain.
- **PNG rests almost entirely on `png.noise_residual` + synthesis floors.** All seven PNG neural modules are weight 0.
- **X-cut (arithmetic + CARE + registry + reuse + co-location) is doing much of the real fraud-catching**, especially for the semantic/number cases the pixel models miss.
- **The three biggest holes:** AI inpainting (stub-only everywhere), image-only arithmetic (OCR-dependent, row check absent), and format-shift/scanned-loophole provenance carry-through.
