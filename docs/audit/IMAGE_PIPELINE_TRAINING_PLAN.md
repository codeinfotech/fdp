# Image-Pipeline Deep Dive & Model Training Plan

**Audit date:** 2026-07-02 · **Branch:** `phase6-7-completion` · Read-only.

This is the priority section: per-model verdicts, why each underperforms on *documents*, a concrete fine-tuning data plan, a locked-benchmark proposal, and calibration-architecture recommendations. All model additions cite real, obtainable weights only.

Scope note on backends: the five light detectors (CAT-Net, ManTraNet, TruFor, IML-ViT, DocTamper — one adapter each, shared across JPEG+PNG pipeline entry points) have real `mps` adapters in `models/mps.py` with checkpoints on disk. SDiFL, ForgerySleuth, FakeShield, TextSleuth are `mps_capable=False` and stub-served even under `mps`. Default backend is `stub`. So "is it earning its place" is answered against the *real-weights* behaviour recorded in `weights.yaml`/`module_calibration.yaml`/`fusion_head.yaml` and the exploratory evals, not against stub output.

---

## 1. Per-model verdict — is it earning its place?

Removal test: "if I delete this module, does any verdict change?" A module contributes to a verdict only through (a) the soft aggregate (needs method/module weight > 0), (b) the learned head (needs a nonzero coefficient), (c) a forced-review trigger, or (d) co-location family membership.

| Model (module) | Weight | Head coeff | Calibration | Verdict | Rationale |
|---|---|---|---|---|---|
| **ELA** (`jpeg.ela`) | default 0.8 | **+2.01 (dominant)** | fitted, rises to 0.867 | **KEEP — carrying JPEG** | Strongest positive learned signal; genuine discrimination on re-save. |
| **NADQ** (`jpeg.nadq`) | 0.4 (Splicing) | **+0.72** | fitted, rises to 0.667 | **KEEP** | Second real JPEG contributor. |
| **BAG** (`jpeg.bag`) | 0.4 | **+0.48** | fires to 0.789 | **KEEP** | Grid-integrity, real contributor. |
| **CAT-Net** (`jpeg.catnet`) | **0.4** (Direct/Splicing) | +0.55 | fitted to 0.684 | **DEMOTE / retrain** | Anti-discriminative on receipts (fires 0.998 on authentic CORD 4K, ~0.3-0.5 on FCD-forged); explicitly excluded from corroboration (`synthesis/__init__.py:37-42`). Head coeff is positive but calibration + exclusion neuter it. Dead-ish weight. |
| **DocTamper** (`jpeg.doctamper`) | **0.4** | **−0.04 (anti)** | capped at base rate 0.5 | **DEAD WEIGHT — retrain or drop** | The *domain specialist* (trained on receipts/invoices) yet fires ~0.9 on all docs. Contributes nothing to a verdict except the forced-review text-tamper trigger. Its PNG twin is fully dead (GAP #9). |
| **TruFor/Noiseprint++** (`jpeg.trufor`) | 0.7 | +0.08 (near 0) | needs raw≈0.7 to move | **KEEP (only corroborator)** | The *one* neural model kept as a corroborating signal (`__init__.py:43`) — positive discrimination (0.309 forged vs 0.247-0.281 auth). Custom mps adapter deliberately ignores the global `det` head (`mps.py:442`). Weak but real. |
| **ManTraNet** (`jpeg.mantranet`) | **0.0** | absent | placeholder step | **DROP from JPEG** | AUC 0.22, inverted, ~40s/image > timeout. Excluded from co-location and corroboration. Pure dead weight. |
| **jpeg_ghost** (`jpeg.jpeg_ghost`) | default | **−1.27 (strongly negative)** | fires to 0.652 | **INVESTIGATE** | The learned head says *firing ghost lowers risk* — it's anti-correlated on the fit set. Either the fit is overfit to 15 docs or ghost genuinely fires on benign re-saves. Do not trust as-is. |
| **ADQ** (`jpeg.adq`) | default | absent from head | **placeholder step** (any raw>0→0.95) | **RE-CALIBRATE** | Real algorithm but degenerate calibration curve and absent from the head — currently a hair-trigger in the soft path only. |
| **All 7 PNG neural** (iml_vit, prnu_noiseprint, cfa_trufor, mantranet, copy_move, inpainting, doctamper_textsleuth) | **0.0** | absent | none | **DEAD — retrain the keepers, drop the rest** | Every one measured ~0 or negative separation on the synthetic eval. Real adapters exist for iml_vit/mantranet/trufor/doctamper; they are simply the wrong-domain weights. |
| **png.noise_residual** | **6.0 (dominant)** | rule-path only | WIP re-fit | **KEEP — the only live PNG discriminator** | Classical high-pass residual; +0.189 sep on copy-move, +0.084 on mixed. Barely-above-chance on the harder families. |
| **SDiFL / ForgerySleuth / FakeShield / TextSleuth** | — | — | stub | **NOT RUNNING** | Stub on every local backend. The AI-inpainting and explainable-rationale capability does not exist in practice. |

**Bottom line:** exactly four modules carry real JPEG discrimination (ELA, NADQ, BAG, TruFor), one carries PNG (noise_residual), and the arithmetic/CARE/registry synthesis layer carries the semantic cases. Every neural model imported for "document forgery" is either off, anti-correlated, or stubbed.

---

## 2. Why the neural models underperform on documents (per-model diagnosis)

The common root cause: these are trained on **natural-image manipulation datasets** (CASIA, IMD2020, tampCOCO, FantasticReality — visible in `models/weights/*/dataset_*.py`) whose statistics are photographs with rich texture and sensor noise. Our distribution is **document images**: flat white backgrounds, dense printed text, scanner/screenshot provenance, few natural gradients. Per model:

- **CAT-Net (double-JPEG DCT):** document text produces dense, regular 8×8 block structure that *looks like* double-compression artifacts to a model trained on photos. It fires on authentic high-quality receipts. This is domain shift, not a code bug. (Adapter preprocessing is otherwise sound; one item to verify — the DCT coefficient plane is nearest-resampled before block use on >640px inputs, `_jpeg_dct.py:67-81`, which can misalign coeffs vs their 8×8 blocks. Same *class* of bug as the fixed IML-ViT inversion — worth a check.)
- **ManTraNet (anomaly-from-385-manipulations):** trained to flag "unusual" local statistics; on a document, the *text itself* is the anomaly vs the flat background, so it lights up authentic documents. AUC 0.22 = confidently inverted. Wrong tool for the domain.
- **DocTamper/DTD:** the *right* tool in principle (trained on receipts/invoices) but the shipped weights are tuned to the Chinese FCD distribution and fire ~0.9 on all documents in our eval set. This is a *dataset* mismatch within-domain (our receipts ≠ their receipts), the most fixable of the group.
- **IML-ViT:** anti-discriminative (forged 0.932 < auth 0.982). The mps adapter correctly inverts polarity now (`mps.py:542`) and pads to 1024 without resizing — so the plumbing is right; the weights are natural-image weights.
- **TruFor/Noiseprint++:** the most domain-robust because noise fingerprints are less confounded by text; that's why it's the sole survivor. The custom adapter dropping the global `det` head (natural-scene-trained, near-uniform on docs) was the right call.
- **SDiFL / MLLMs:** never evaluated — too large for the 16GB MPS budget; stubbed. No diagnosis possible.

No preprocessing bug of the IML-ViT/DocTamper class was found in the other adapters beyond the CAT-Net DCT-resample item flagged above; RGB/BGR, normalization, and pooling are consistent (`mps.py` review).

---

## 3. Fine-tuning plan (for the models worth keeping)

Priority order by fixability × value: **DocTamper first** (right tool, wrong data), then **a new diffusion-inpainting detector** (the biggest gap), then **TruFor/noise_residual domain-adaptation**, then decide CAT-Net/IML-ViT.

### 3.1 Synthetic document-forgery generation (the core training corpus)
Build a programmatic forgery generator over **real Indian health-claim documents** (invoices, receipts, bills, discharge summaries) — the actual distribution, not CASIA. Per-family generators:
- **Erase-and-retype (A3/B1):** OCR a real doc, pick amount/date/id tokens, inpaint-erase the glyphs, re-render with a matched font at the same baseline/kerning, re-save. This is the modal fraud and the class every current model misses.
- **Diffusion inpainting (A4):** mask amount/date fields on receipt crops, run Stable-Diffusion-inpaint / a Firefly-like fill, composite back. Generate at multiple strengths.
- **Copy-move of amount fields (A2):** clone a digit block or a stamp to another location.
- **Splice (A1):** transplant a logo/signature/amount block from a different doc.
- **Hard negatives (the FP side — as important as positives):** benign re-saves at q75-95, benign screenshots, benign scanner output (Ghostscript/HP pipelines), benign WhatsApp 2-4× recompression, legitimate multi-font templates. The current false-positive problems (CAT-Net/ManTraNet on authentic receipts) come from *not* training against these.

**Dataset size / split:** target ≥20k forged + ≥20k authentic, stratified by {forgery family × format (JPEG/PNG) × source (born-digital / scan / screenshot / photo)}. Augmentation chains that mirror the laundering threats: recompression chains (double/triple JPEG), resize ±30%, mild Gaussian noise, JPEG↔PNG transcode, print-scan simulation (blur+noise+slight rotation). DocTamper's own public training corpus (`qcf-568/DocTamper`, 170k document images) is a strong *pretraining* base to fine-tune from, then adapt on the Indian-claims set for the final distribution.

### 3.2 Per-model specifics
- **DocTamper/DTD:** fine-tune the existing checkpoint on the erase-retype + splice synthetic set + hard negatives. Loss: keep its dice/focal segmentation head; add a document-level BCE calibration head so the doc-score isn't saturated at 0.9. Goal: restore separation on *our* receipts. This is the highest-ROI training task.
- **noise_residual (classical, no training) → keep, but split per family** (see §4).
- **TruFor:** self-supervised Noiseprint++ fine-tune on clean document scans to learn the document-scanner noise manifold, so splices from a foreign device stand out. Lower effort than full retrain.
- **CAT-Net / IML-ViT / ManTraNet:** only worth retraining if a fine-tune on the synthetic set moves them above the classical baseline on the locked benchmark; otherwise formally drop them (they are already weight 0). Do not spend effort before DocTamper.

### 3.3 Eval protocol — a locked, stratified benchmark (fixes the "exploratory-only numbers" problem)
The current `eval_results/` are tuning runs (relative comparisons only, per the audit ground rules). Replace with a **frozen benchmark**:
- **Strata:** forgery-family (auth / erase-retype / inpaint / copy-move / splice / full-synth) × format (JPEG / PNG) × source (born-digital / scan / screenshot / photo). Minimum ~50 docs/cell.
- **Frozen split:** commit a manifest (SHA-256 per file + label + stratum) under `eval_results/locked_benchmark/manifest.json`; never re-tune on it.
- **Metrics:** per-stratum AUC + Pixel-F1 (the DocForge-Bench gap means report *both* — high AUC with F1<0.05 is the failure mode to catch), plus document-level recall at a fixed FPR (e.g. recall @ 5% benign-FPR) so calibration changes are comparable across re-fits.
- **Acceptance rule for any calibration/weight change:** must not regress document-level recall @ 5% FPR on the locked set. This is the missing gate that would make the noise_residual re-fit (and future ones) auditable.

---

## 4. Calibration-architecture sanity check

**Is per-module scalar calibration enough, or are conditional curves needed?** — **Conditional calibration is needed, and the codebase already half-admits it.** Evidence:
- The `co_location.py` family map already *conditions* on input by excluding modules per-domain (jpeg.mantranet excluded but png.mantranet kept, L57-62; jpeg.doctamper excluded from co-location but kept in soft aggregate). That is manual, comment-driven conditioning — the pattern should be formalized.
- ManTraNet is trusted differently on JPEG vs PNG *by weight* (`weights.yaml`: jpeg 0.0 via method, png 0.0 via module) — but there is **no input-type conditioning** (scan vs photo vs screenshot) within a format, even though the `source_kind` (`native_image` / `scanned_image` / `embedded_image` / `screenshot-via-sensor_guard`) is available all the way through rollup. A model like ManTraNet might genuinely be usable on clean scans but not on high-texture photos — today it's all-or-nothing per format.

**Recommendation:** add a conditioning key to `module_calibration.yaml` of `{module × source_class}` (source_class already computed in `compression_context`/`sensor_guard`). Fit separate curves for e.g. `jpeg.catnet@scan` vs `jpeg.catnet@photo`. Low code cost (the calibration loader already does dict lookup by module name; extend the key), high payoff — it's the difference between dropping a model entirely and using it where it works.

**In-flight noise_residual re-fit direction:** fitting **one threshold across four forgery families is the wrong move**. The re-fit's own comment shows why: copy-move gives +0.189 separation, the mixed set gives +0.084, because inpaint/text-edit barely disturb global noise. Blending them yields an AUC-0.555 module — barely a coin flip on the hard families while diluting the easy one. Better: either (a) keep noise_residual as a *copy-move/splice* specialist and calibrate it on that family only (where it's genuinely +0.189), and cover text-edit/inpaint with the retrained DocTamper + a diffusion detector; or (b) fit per-family curves keyed on which other detector localized the region. Option (a) is cleaner and matches the module's actual physics.

---

## 5. What's missing from the model roster (real, obtainable models only)

1. **A dedicated diffusion-inpainting detector — the top priority.** SDiFL (`arXiv:2508.20182`) is already referenced but stubbed. Real obtainable alternatives that fit a lean budget better than a 7B MLLM: **DIRE / diffusion-reconstruction-error** detectors and **TruFor-style noiseprint on diffusion residuals**. For the MPS 16GB / forensichub-4bit-T4 constraint, a *small fine-tuned specialist* (a ResNet/EfficientNet-scale diffusion-artifact classifier trained on the synthetic inpaint set from §3.1) is far more practical than the 7B MLLMs and would actually run. **Recommendation: build the small specialist; do not pursue the 7B MLLM stubs on this hardware.**
2. **An OCR + layout-consistency model for text-edit detection (A3/B1/B2).** Glyph-level font/kerning/baseline inconsistency is exactly the erase-retype signal and needs no GPU. This directly attacks the modal fraud and complements DocTamper. TextSleuth (`arXiv:2412.14816`) is the referenced explainable version; a lighter approach is a font-embedding consistency check over OCR word boxes (which the pipeline already produces).
3. **A stamp/seal/signature verifier (G1).** Currently zero coverage. Obtainable direction: a signature-verification / seal-detection model fine-tuned on hospital seals; even a template/anomaly detector over detected seal regions beats nothing.
4. **Verdict on the 3 MLLM-class stubs:** **not worth pursuing on this hardware.** They are 7B-class, don't fit the 16GB MPS budget, and the forensichub-4bit path's `_quantize_4bit` raises NotImplemented (`forensichub.py:392`). A small fine-tuned specialist per capability (diffusion, text-edit) delivers most of the value at a fraction of the cost. Keep the honest forced-review-on-unavailable fallback until a real detector exists.

---

## Appendix — verified environment reality that shapes any training work

- **jpegio** (needed for real ADQ/NADQ/CAT-Net/DocTamper DCT reads + compression-provenance): present in **Anaconda**, absent in project **`.venv`** → the 6 `test_classical_forensics.py` failures are purely this; 29/29 pass under Anaconda.
- **torch**: `.venv` only. **pikepdf/pdfplumber**: `.venv` and Anaconda. **PaddleOCR**: neither env. **pytesseract + tesseract binary**: Anaconda only. **pdfsig / pngcheck**: not installed. **exiftool**: installed.
- **Consequence for training/eval:** any pipeline that needs *both* real PDF parsing (pikepdf) *and* real inference (torch) in one process is currently impossible in either single environment — `.venv` has torch but the classical DCT path needs jpegio, Anaconda has jpegio but the mps torch path is separate. **The environment must be unified (one env with torch + jpegio + pikepdf + an OCR engine) before the locked benchmark in §3.3 can be run end-to-end.** This is the first dependency for the entire training roadmap.
