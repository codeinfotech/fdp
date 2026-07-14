# FDP Gap Analysis

**Audit date:** 2026-07-02 · **Branch:** `phase6-7-completion` · Read-only, code-first.

Part 1 is the independent threat taxonomy (written before any detector code was opened). Part 2 confirms/refutes the eight suspected soft spots from code. Part 3 ranks the exploitable gaps.

---

## Part 1 — Threat taxonomy (attacker skill · prevalence · pipeline that should own it)

Written adversarially and from scratch, then mapped against the code in `FORGERY_COVERAGE_MATRIX.md`. Families: A content-edits, B text/number, C full-synthesis, D laundering, E PDF-structural, F metadata, G semantic. Full per-item table is in the matrix; the notable entries an attacker would actually reach for in an insurance context:

- **A3 erase-and-retype text edit** — low skill, *highest prevalence*, should be owned by the JPEG/PNG text-tamper specialists. Currently weak.
- **A4 AI inpainting** — low skill (phone app), rising fast, should be owned by SDiFL + MLLM. Currently stub-only.
- **B1/B5/B6 number & arithmetic edits** — low skill, high prevalence, owned by arithmetic + CARE. Strong on PDF, partial on images.
- **C2/C3 template & LLM-generated docs** — low skill, high prevalence, owned by registry + arithmetic + producer/font. Partial.
- **C4 cross-claim reuse** — low skill, high prevalence, owned by perceptual hashing. Strong.
- **D3/D4/D5 screenshot / print-rescan / format-shift laundering** — low-medium skill, high prevalence, the anti-forensic layer over everything above. Weak-to-none.
- **E1/E2/E5/E6 PDF structural edits** — low-medium skill, high for native-PDF fraud, owned by the deterministic pipeline. Strong.
- **G1 forged seals/stamps/signatures** — medium skill, high prevalence, owned by… nobody. No detector.
- **G3 pixel-clean fabricated content** — the pure-semantic case; owned by registry + arithmetic + CARE + human.

Additions beyond the prompt's list: A7 flat-overlay text, B8 consistent inflation, C3 LLM-native-PDF, D7 benign-recompression false-positive side, E2 revision squashing, E4 object-stream injection, E7 text-layer/raster mismatch, F3 C2PA, G5 phantom-billing boundary.

---

## Part 2 — The eight suspected soft spots, confirmed or refuted

### 1. Format-shift laundering (forge in JPEG → export PNG, or vice-versa) — **CONFIRMED (real gap)**
Triage routes purely by current magic bytes (`format_detect.py:50-64`) and carries **no cross-format provenance suspicion**. The PNG pipeline deliberately never instantiates any DCT/double-quant/ELA detector (`png/__init__.py:5-7`, `_classical.py:4-5`) — correct for *born-digital* PNG, but it means a JPEG-edited-then-saved-as-PNG image has its entire compression-history evidence trail discarded and nothing looks for the residual double-quant ghost that survives the transcode. Reverse direction (PNG→JPEG q95) lands in the JPEG pipeline but a single clean re-encode leaves ADQ/BAG with no comb to find. **Nothing anywhere flags "this PNG contains 8×8 DCT periodicity it shouldn't."** Exploitability: high, trivial (one "Save As").

### 2. AI inpainting on PNG screenshots (no sensor, no DCT) — **CONFIRMED (worst gap)**
On a screenshot: `sensor_guard` zeroes PRNU/CFA confidence (correct, `sensor_guard.py`), there's no DCT history, and the only diffusion detector (SDiFL) plus the MLLM localizers are **stub on every local backend** (`registry.py` mps_capable=False). `png.noise_residual` is the one live module and inpainting disturbs global noise least (exactly what the WIP recalibration comment documents: mixed-forgery sep dropped to +0.084). So the realistic answer to "what actually fires?" is: **nothing with discriminative power.** The system's honest fallback is forced-review-on-AIGC-unavailable — but only when the band is already ≠clear (`__init__.py:248`). A clean-looking inpainted screenshot reads `clear`.

### 3. Print-scan laundering — **CONFIRMED (by-design weak, matches Reference)**
Kills DCT history, original PRNU, and metadata simultaneously. `recapture.py` detects the *recapture act* (moiré) but not the underlying forgery. Only image text-tamper (weak) and cross-doc reuse remain — which is exactly what ARCHITECTURE §9.1 and the Reference say. So this is an *accepted* limitation, not a bug, but the residual coverage (weak text-tamper) is weaker than the design assumes because DocTamper is calibrated off.

### 4. Pixel-clean semantic fraud — **CONFIRMED (inherent, partially mitigated)**
A fabricated-but-never-edited document. Confirmed that beyond CARE rules + arithmetic + AIGC there is nothing — and AIGC is stub. Registry NPI validation (`registry_client.py`) is the strongest real signal here and it works (stub treats `999…` NPIs as invalid; HTTP backend hits live NPPES). So the mitigation is registry + arithmetic + CARE semantic rules; the residual gap is a real provider + consistent math + plausible content, which is genuinely out of forensic reach (→ human).

### 5. Seal/stamp/signature forgery — **CONFIRMED (no detector at all)**
Grep-confirmed: there is no stamp, seal, signature, or logo verifier in any pipeline. This is entirely on the human reviewer. Given how central forged hospital seals and doctor signatures are to health-claim fraud, this is a high-value missing capability, not just a weak one.

### 6. Arithmetic for image-only documents (OCR path) — **CONFIRMED (partial + fragile)**
Traced the full chain (`content_extract.py:402`, `fully_synthetic.py:176`):
- Native **PDF**: real row-level `check_rows` (qty×rate=total) via pdfplumber words. Strong.
- **Image (JPEG/PNG) and scanned-PDF handoff**: `rows` are **never populated** — only the amounts subset-sum fallback runs, and only if PaddleOCR or Tesseract is installed. **On the project `.venv` neither is installed** (verified: no `paddleocr`, no `pytesseract`); the Anaconda env has `pytesseract` + the `tesseract` binary. So on the torch/inference environment, image arithmetic silently produces zero amounts → indeterminate → no floor. This is both a *capability* gap (no qty×rate on images) and an *environment* gap (OCR absent where inference lives).

### 7. Adversarial evasion of neural detectors — **CONFIRMED (untested, likely fragile)**
No adversarial/robustness eval exists (only the recapture/quality confidence downscales). The classical JPEG detectors degrade gracefully by design (abstain when the grid is gone), and the confidence machinery downweights laundered inputs — that is genuine robustness on the *false-positive* side. But quality-90 recompress-after-edit, mild Gaussian noise, or slight resize will erase ADQ/BAG combs and there is no test asserting what survives. The real neural models (mps) were trained on natural-image datasets (CASIA/IMD2020) and are already anti-discriminative on documents *before* any adversarial pressure — so "adversarial robustness" is moot until domain fit is fixed (see training plan).

### 8. Correlated-signal double-counting (FP side co-location misses) — **PARTIALLY REFUTED (mostly handled, one real hole)**
Co-location's family map (`co_location.py:32-76`) is explicitly designed to prevent this: all JPEG DCT-family detectors (adq/nadq/bag/ghost/catnet) share the `"coefficient"` family, so several of them firing on the same benign recompression artifact counts as **one** family and cannot alone trip the co-located floor (needs ≥2 *distinct* families). That defeats the specific scenario named. **However** the *soft aggregate* has no such de-correlation: ADQ + NADQ + BAG all firing on a benign double-compressed JPEG each contribute independently to `soft_aggregate` (`fusion.py:96`), and the learned head weights them additively (nadq 0.72 + bag 0.48). The benign-double gating only downweights ghost/BAG ×0.7 (`jpeg/__init__.py:120`), not ADQ/NADQ. So correlated inflation is prevented in the *hard-rule/co-location* path but only partially in the *soft* path — a benign re-saved JPEG can still accumulate soft score from three coefficient-family detectors.

---

## Part 3 — Ranked exploitable gaps (realistic fraudster: Photoshop or a phone + a diffusion app)

**GAP #1 — AI inpainting is undetectable on every local backend.** (Threat A4, soft-spot #2.) A phone diffusion app edits an amount; on a clean-otherwise doc it reads `clear`. Fix requires a real diffusion-inpainting detector (see training plan). *Highest fraud-risk × rising prevalence.*

**GAP #2 — Image-only arithmetic is OCR-dependent and missing the row check.** (Threat B5, soft-spot #6.) The most mechanical, highest-prevalence fraud (edit a number) has no qty×rate check on images and no OCR at all in the inference environment. *High risk, low effort to fix.*

**GAP #3 — No seal/stamp/signature verifier.** (Threat G1, soft-spot #5.) Central to health-claim fraud, zero coverage.

**GAP #4 — Format-shift laundering discards compression evidence.** (Threat D5, soft-spot #1.) One "Save As PNG" defeats the entire JPEG coefficient stack with no provenance flag.

**GAP #5 — PNG neural stack is entirely dead weight.** All seven PNG neural modules are weight 0; PNG risk rests on one classical module + synthesis floors. Even under `mps` the real adapters exist but are calibrated/weighted off. *Not exploitable per se, but it means PNG splice/copy-move/removal are effectively uncovered.*

**GAP #6 — Text-layer-vs-raster mismatch (E7) has no detector.** A forger edits the invisible PDF text layer over an untouched scan (or vice versa); nothing compares the two. Medium prevalence, zero coverage.

**GAP #7 — Cryptographic signature validation depends on `pdfsig`, absent here.** (Threat E3.) Length-consistent signature-wrapping attacks pass in structural-only mode. Low prevalence but high severity when it occurs.

**GAP #8 — Scanned-PDF loophole carries no bypass-suspicion to fusion, and zero-native-page PDFs run no structural module.** (Threat E9.) `source_kind=scanned_image` travels but nothing escalates on it. Also JBIG2/JPEG2000-coded embedded images are silently dropped from the handoff (`embedded_images.py:53`).

**GAP #9 — DocTamper is calibrated to base rate on both formats; the PNG forced-review text-tamper path is dead** because the trigger requires `weight_for>0` and PNG DocTamper weight is 0 (`__init__.py:207`, `weights.yaml:96`). The one document-specialist model contributes nothing to a verdict on either format.

**GAP #10 — Soft-aggregate correlated inflation** (soft-spot #8 residual): three coefficient-family JPEG detectors can additively inflate a benign re-saved JPEG's soft score; only ghost/BAG are gated, not ADQ/NADQ.

---

## Assessment of the in-flight recalibration direction

The uncommitted `png.noise_residual` re-fit (from 20F/20A copy-move-only to 175-doc mixed-forgery) is **directionally correct and intellectually honest**: it stops the module claiming 0.95 certainty at saturation where the data shows P(forged)=0.59, and it acknowledges that text-edit/inpaint forgeries disturb noise less than copy-move. The concern is that it fits **one threshold across four forgery families** with very different noise footprints — averaging copy-move (easy) with inpaint (hard) into a single curve with AUC 0.555 produces a module that is barely above chance on the mixed set. The right move is **per-forgery-family calibration or, better, per-family modules** rather than one blended curve (see training plan §4). The 6 failing `test_classical_forensics.py` tests are **environmental, not a regression** — all six fail only because `jpegio` is absent from `.venv`; under Anaconda (which has jpegio) the full file passes 29/29. The WIP `load_doctamper.py` mask-lookup change is unrelated and benign (adds a same-stem mask layout for a synthetic dataset).
