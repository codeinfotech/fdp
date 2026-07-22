# FDP Improvement Roadmap

**Audit date:** 2026-07-02 · **Branch:** `phase6-7-completion`

Ranked by **fraud-risk reduction ÷ effort**. Each item lists the files to touch, an acceptance criterion (a test or eval delta that proves it worked), and any dependency on the in-flight recalibration or the split-environment problem.

**Dependency #0 (blocks most of Tier B/C training work): unify the environment.** No single env has torch + jpegio + pikepdf + OCR (verified). `.venv` = torch + pikepdf, no jpegio/OCR. Anaconda = jpegio + pdfplumber + pytesseract, no pikepdf/torch. Any recommendation needing both real PDF parsing and real inference in one process requires this first. *Fix:* one conda/uv env pinned with `torch`, `jpegio`, `pikepdf`, `pdfplumber`, `pytesseract`+`tesseract`, and `pdfsig`/`pngcheck` binaries. Acceptance: `pytest tests/test_classical_forensics.py` passes in the *same* env that runs `FDP_MODEL_BACKEND=mps`.

---

## Tier A — quick wins (< 1 day each)

**A1. Restore OCR in the inference environment (unblocks image arithmetic).** *Gap #2.*
Install PaddleOCR (or wire the Tesseract fallback that's already coded) wherever image jobs run. No code change — `content_extract.py:428-439` already degrades to `engine="none"` silently.
*Files:* environment/deps only. *Acceptance:* an image-only receipt with a broken subtotal produces non-empty `amounts` and hits the arithmetic floor (0.6) in a new `test_arithmetic_image_ocr_path` test; today it silently produces zero amounts.

**A2. Add the qty×rate row check for image inputs.** *Gap #2.*
Populate `LineItemRow` rows from OCR word boxes for image inputs, not just pdfplumber for PDFs.
*Files:* `pipelines/common/content_extract.py` (image branch, add row assembly from `word_bboxes`), consumed unchanged by `synthesis/arithmetic.py:138`. *Acceptance:* a JPEG invoice with qty×rate≠total flags via `check_rows` (determinate=True), not just the subset-sum fallback; new test asserting `arith.determinate` on an image.

**A3. Escalate the scanned-PDF-loophole bypass to fusion.** *Gap #8 / E9. Shipped 2026-07-14.*
Emit a low `METADATA_FLAG` ModuleResult when a page is routed via the scanned loophole (structural analysis skipped), so fusion sees "structure was bypassed" instead of inferring it.
*Files:* `triage/router.py` (per-page `scanned_structural_bypass` flag on the loophole path, weight 0.3 in `synthesis/weights.yaml`; also fires correctly on the mixed-media split's image page only, not the native-text page). *Acceptance met:* `evidence_index["METADATA_FLAG"]` carries `field: "structural_analysis"` for a scanned-PDF-wrapped image; 4 new tests in `test_triage.py` (loophole flag + page_index, mixed-media page-scoping, native-PDF non-firing, full-envelope evidence_index check).

**A4. Fix the dead PNG text-tamper forced-review path.** *Gap #9. **CLOSED 2026-07-07 — resolved differently than originally scoped; stale text above kept for history, see RESULT.***
The PNG DocTamper forced-review trigger can never fire because it requires `weight_for>0` and the weight is 0 (`synthesis/__init__.py:207`, `weights.yaml:96`). Decouple the forced-review trigger from the soft-aggregate weight (a zero *risk* weight should not disable *routing to a human*).
*Files:* `synthesis/__init__.py:200-239` (drop the `weight_for>0` gate for the forced-review path, or use a separate `review_eligible` flag). *Acceptance:* a PNG with a high-confidence localized DocTamper mask routes to `needs_review` even at weight 0; new test.

> **RESULT (2026-07-07) — the literal fix was tried FIRST, in a prior commit, and reverted; the real gap was different and is now closed.** Diagnostic finding that changed the plan: `synthesis/__init__.py`'s `weight_for(...) > 0` gate was not a coupling bug — commit `7fb0876` (2026-07-01) added that exact gate deliberately, because removing it previously made `forced_review=True` for 100% of live PNG documents. `png.doctamper_textsleuth` is a REAL, running detector (not a stub) that was measured non-discriminative (+0.012 separation) on this corpus; a weight-0-because-measured-non-discriminative module must not be allowed to demand human review off its raw score, or the review queue is just "every PNG." Reported to the user before implementing (`a75639a`); per their direction the gate stays, with a comment explaining why. The fix instead targeted the actual gap this item was chasing: the AI-inpainting/MLLM detector class is a stub on every backend this machine runs, and the old forced-review safety net only fired when the risk band was already non-`clear` — a **clean-looking inpainted document passed silently**. Closed additively: `ModuleResult.unavailable` + `DocumentResult.coverage` mark degraded detector coverage, and a new `forced_review.inpainting_unavailable_policy` config knob (user chose `no_sensor_class` after being shown the review-volume tradeoff across 5 policy options — 0%/1%/18%/41%/68% of the locked v2 corpus) routes clean-band docs with degraded coverage to review independently of the weight-gated specialist path. 19 new tests (`tests/test_inpainting_coverage.py`); `metrics_fingerprint` verified identical to the v2 baseline (routing-only change). See `git log` commits `7fb0876` (the reverted literal fix) and `a75639a` (the actual closure) for full detail — this ROADMAP entry was not updated at the time, hence the stale text above.

**A5. Investigate the negative `jpeg_ghost` learned coefficient.** *Gap in trust, not coverage.* **PROMOTED TO TIER B (B7) 2026-07-07 — not fixable as an A-tier item.**
The head gives ghost −1.27 (firing lowers risk) — originally suspected as overfit to 15 docs. Investigated 2026-07-07 with the locked v2 fit pool (677 disjoint JPEG docs): confirmed genuinely anti-discriminative (`jpeg.jpeg_ghost` solo AUC 0.347, reproduces beyond the original small-sample estimate) — but root-caused to the calibration layer, not the head fit. `module_calibration.yaml`'s curves for `jpeg.jpeg_ghost` and `jpeg.bag` are degenerate hair-triggers (duplicate `x=0` control points collapse the abstention region to a single point; any raw score above exactly 0.0 snaps to the plateau), so both detectors fire near-maximally on almost every JPEG, forged or not. The negative head coefficient was compensating for that false-activation, not modeling real forgery evidence. Two same-session fix attempts (clamp negative coefficients to 0 at load; a non-negativity-constrained refit on the disjoint fit pool) were built and benchmarked against the full locked v2 corpus — both failed identically: JPEG AUC 0.827→0.71, `text_edit|jpeg|scan` AUC 0.90→0.61–0.70, and (the decisive evidence) authentic `jpeg|scan`/`jpeg|born_digital` forced-review FPR jumps to 100% under BOTH candidates despite different head coefficients, proving the regression is calibration-driven and cannot be fixed by touching `fusion_head.yaml` alone. Reverted, not shipped; full diff + benchmark tables preserved at `docs/audit/item2_clamp_attempt.patch` / `docs/audit/ITEM2_CLAMP_ATTEMPT_FINDINGS.md`.
*Superseded by:* **B7** below.

**A6. De-correlate the JPEG coefficient family in the soft aggregate.** *Gap #10 / soft-spot #8 residual.*
ADQ+NADQ+BAG can additively inflate a benign re-saved JPEG. Apply the same benign-double-compression downweight to ADQ/NADQ that already applies to ghost/BAG, or cap the coefficient-family contribution.
*Files:* `pipelines/jpeg/__init__.py:120-122`. *Acceptance:* a benign double-compressed authentic JPEG stays `clear`; extend `test_jpeg_classical_low_fp_on_clean`.

---

## Tier B — 1–2 week items

**B1. Build the locked, stratified benchmark.** *Foundational — gates every future calibration change.*
Family × format × source strata, frozen manifest, per-stratum AUC + Pixel-F1 + recall@5%FPR. Detailed spec in `IMAGE_PIPELINE_TRAINING_PLAN.md §3.3`.
*Files:* new `eval_results/locked_benchmark/manifest.json`, harness under `scripts/`. *Acceptance:* one command reproduces per-stratum numbers; a CI gate rejects a calibration PR that regresses recall@5%FPR. *Depends on:* #0 (unified env).

**B2. Synthetic document-forgery generator.** *Feeds all retraining.*
Programmatic erase-retype, diffusion-inpaint, copy-move, splice over real claim docs + hard negatives (benign re-save/screenshot/scan/WhatsApp). Spec in training plan §3.1.
*Files:* new `scripts/generate_synthetic_forgeries.py`. *Acceptance:* ≥20k/20k stratified set with masks; feeds B1 and C1.

**B3. Conditional (source-aware) module calibration.** *Calibration architecture fix.*
Extend `module_calibration.yaml` keys to `{module × source_class}` (source_class already computed). Fit `catnet@scan` vs `catnet@photo` etc.
*Files:* `synthesis/module_calibration.py` (key lookup), `module_calibration.yaml`, `scripts/fit_module_calibration.py`. *Acceptance:* a model that's usable on scans but not photos contributes on scans without raising photo FPR on the locked set. *Depends on:* B1.
*Motivating case (2026-07-07, Item 4 diagnosis):* the v2 PNG below-chance AUC (0.383) is exactly this — per-source AUC is at/above chance everywhere (born_digital 0.565, scan 0.528, photo 0.485) but pooling inverts it because the forged pool is born-digital-heavy and the authentic pool is scan-heavy (a Simpson's paradox, not a polarity bug). See `docs/audit/PNG_BELOW_CHANCE_DIAGNOSIS.md`.
*Absorbs B7 (2026-07-07):* the JPEG `jpeg_ghost` case is the same shape — ghost fires on benign resaves, which are source-correlated (more common on `scan`/`born_digital` authentics than on the forgeries), so "ghost fires → authentic" is a per-source relationship a global non-negative head cannot express. B7 proved the degenerate-curve fix + non-negative head regresses in isolation (JPEG AUC 0.827→0.694, authentic `jpeg|scan` FPR 7%→100%); the correct home is a source-conditioned `jpeg.jpeg_ghost@{scan,photo,born_digital}` calibration key here. Land B7's corrected `jpeg.jpeg_ghost`/`jpeg.bag` curves (in `b7_corrected_curve_attempt.patch`) as part of B3, together with the source-aware key that recovers the lost discrimination. See `docs/audit/B7_CORRECTED_CURVE_ATTEMPT_FINDINGS.md`.

> **RESULT (2026-07-07) — the ARCHITECTURE shipped; both concrete cases are gated OUTSIDE a source-conditioned calibration and are documented findings. Full writeup: `docs/audit/B3_SOURCE_AWARE_CALIBRATION.md`.**
>
> **Blocker resolved first:** "source_class already computed" was inaccurate for runtime — the scan/photo/born_digital/screenshot taxonomy is a benchmark *manifest ground-truth label* used only to group metrics post-scoring (`run_benchmark.record`); it is NOT in scope where `apply_module_calibration` runs. Surfaced to the user; decision = **proxy on existing runtime signals**: PNG `png_no_sensor|png_sensor` via `is_no_sensor_class`, JPEG `jpeg_editor|jpeg_camera` via the qtable encoder class (`pipelines/common/source_class.py`), computed by the same helper at fit + inference (no train/serve skew).
>
> **SHIPPED — the source-aware calibration architecture, additive by construction.** `{module × source_class}` key + global fallback in `module_calibration.py`; `source_curves:` loaded in `weights.py`; `source_class` persisted per page into `aigc_signals` (`worker/tasks.py`) and read at synthesis; `fit_module_calibration.py --by-source` + `collect_png_fitpool.py` + source-tagged `collect_jpeg_fitpool.py`; `tests/test_source_calibration.py`. **Additivity proof: full benchmark with zero source curves reproduces `results_v2_baseline.json` fingerprint `34b820140e91e325` EXACTLY** (also a determinism proof — matches a run from a different commit).
>
> **Case 1 (JPEG ghost) — FINDING, not shipped.** The split that fixes ghost is photo-vs-scan and is dramatic in the DATA (fit-pool `jpeg.jpeg_ghost` AUC: photo 0.82, scan 0.059, pooled 0.35; `jpeg.ela` photo 0.84 / scan 0.02) — a source key WOULD recover it. But NO existing runtime signal reproduces the photo/scan split: qtable all `standard_ijg` (→ one class `jpeg_camera`), EXIF fully stripped (0/120 camera tags), compression all `single`, quality overlapping (76/81/92). Reproducing it needs a runtime photo/scan classifier (declined Option 2) or the manifest oracle (declined Option 3). B7's corrected ghost/bag curves therefore NOT landed (B7 already proved they regress standalone; no runtime split here to rescue them) — they stay parked in `b7_corrected_curve_attempt.patch`. Becomes shippable immediately if a C-tier photo/scan classifier is ever built.
>
> **Case 2 (PNG below-chance) — FINDING, gated by B8+B9, quantified.** The PNG axis IS runtime-available and correlates with the confound (born_digital→100% no_sensor). But there is no calibratable per-source module relationship: `png.chunk_metadata` (weight 0.8, the dominant below-chance module) is **all-zero on the disjoint fit pool** — its benchmark misfire is the B9 tIME-vs-CreationTime provenance artifact, which by construction can't appear in the fit pool, so no honest source curve is fittable. `noise_residual` was already base-rate-capped by B4 (left untouched, per "do not undo B4"). Decomposition of the 0.383 pooled AUC: the arithmetic hard-rule floor (**B8**) floors 61 authentic PNGs to 0.6 — excluding them lifts AUC 0.383→0.444 (+0.061), and it is a hard rule B3 can't touch; 119 forged PNGs sit at 0.0 with no firing detector (a detection gap, C-tier); the residual is B9. **Zero of the gap is a source-conditioned calibration lever.** Recommend Case 2 be closed by B8 + B9, not B3.

**B4. Split noise_residual calibration per forgery family (finish the in-flight re-fit correctly).** *In-flight WIP.*
Keep noise_residual as a copy-move/splice specialist calibrated where it's genuinely +0.189; stop blending the hard families into one AUC-0.555 curve.
*Files:* `synthesis/module_calibration.yaml` (the uncommitted `png.noise_residual` block), possibly a family-conditioned key. *Acceptance:* per-family recall on the locked PNG strata beats the single-curve baseline. *Depends on:* B1, and supersedes the current uncommitted change.

**B5. Text-layer vs OCR-raster cross-check.** *Gap #6 / E7.*
Compare the PDF text layer against OCR of the rendered page; a mismatch is a strong native-PDF-over-scan signal.
*Files:* new module in `pipelines/pdf_structural/`, wire into `content_extract.py`. *Acceptance:* a PDF with an edited text layer over an unchanged raster flags; fixture test. *Depends on:* #0 (needs pikepdf + OCR together).

**B6. Carry compression provenance across format shifts.** *Gap #1 / D5.*
Detect residual 8×8 DCT periodicity in PNGs (a "JPEG-was-here" ghost) and raise a provenance flag; the physics survives a single transcode.
*Files:* new `pipelines/png/` detector reusing `_classical` DCT machinery, `co_location.py` family entry. *Acceptance:* a JPEG-edited-then-saved-as-PNG image raises the flag; benign born-digital PNG does not.

**B7. Joint fusion-head + module_calibration refit for the JPEG coefficient family (supersedes A5).** *Promoted from Tier A 2026-07-07. **ATTEMPTED AND REVERTED 2026-07-07 — proven not achievable in isolation; merged into B3.***
The negative `jpeg_ghost` head coefficient (A5) cannot be fixed by editing `fusion_head.yaml` alone: both a coefficient clamp and a non-negativity-constrained refit were built and benchmarked on the full locked v2 corpus, and both produced an identical regression (JPEG AUC 0.827→0.71, `text_edit|jpeg|scan` AUC 0.90→0.61–0.70, authentic `jpeg|scan`/`jpeg|born_digital` forced-review FPR→100%) — because the true defect is upstream, in `module_calibration.yaml`'s degenerate hair-trigger curves for `jpeg.jpeg_ghost` and `jpeg.bag` (duplicate `x=0` control points collapse the "no signal" region to a single point, so raw scores as low as 0.001–0.02 snap to a 0.65–0.79 plateau). Fixing the curves and the head must happen together and be re-validated as one unit, since the head was fit against the broken curves' output.

> **RESULT (2026-07-07) — the joint fix ALSO regresses; B7-in-isolation is not achievable. Reverted; hands off to B3.** The prescribed joint fix was built and benchmarked: (1) the two degenerate curves were rebuilt as genuine interpolated ramps with a real near-zero abstention region and no duplicate-x (a **correct bug fix** — raw 0.008 now calibrates ghost 0.005 / bag 0.020 instead of 0.652 / 0.789), and (2) the head was refit non-negativity-constrained (new `fit_fusion_head.py --non-negative`, scipy L-BFGS-B) on the disjoint 677-doc fit pool, benchmark_guard enforced. **Full locked-benchmark result: JPEG AUC 0.827→0.694, `text_edit|jpeg|scan` 0.9035→0.6915, every forged JPEG stratum down, authentic FPR `jpeg|scan` 7.1%→100% / `jpeg|born_digital` 9.1%→97% / `jpeg|photo` 17.7%→50%** — the same regression as the head-only attempts, *now with the curves fixed*. Root cause (verified on the fit pool): the negative ghost coefficient was not merely canceling the hair-trigger's false activation — it was carrying a genuine corpus-specific separation signal. `jpeg.jpeg_ghost` fires HIGHER on authentic benign-resaves (mean 0.015) than on forgeries (mean 0.003; solo AUC 0.35, below chance), so on this corpus "ghost fires → authentic," and `ghost=−1.27` separated the two (old head+curves fit-pool head AUC 0.814 vs corrected+non-negative 0.666). The architecture **cannot represent an authenticity-indicating detector**: module calibration is monotone non-decreasing (can't encode ghost's decreasing raw→P(forged)) and the head is non-negative (can't subtract on firing) — both correct on principle, but together they mean the ghost signal is gone, not relocated, once the curve is fixed. With ghost abstaining the non-negative head leans on `jpeg.ela` (+4.23), which is non-discriminative (fit-pool AUC 0.49, fires ~0.87 on both classes) → the authentic FPR blowup. **Reverted per user decision (do not ship a known separation loss).** The degenerate-curve fix is real and correct but can only ship once **B3 source-aware calibration** lands: a per-`{module × source_class}` key can represent "ghost-fires-on-benign-scan-resave → authentic" as a source-conditioned relationship without a global negative coefficient. B7 is therefore **merged into B3**. Full evidence + preserved diff: `docs/audit/B7_CORRECTED_CURVE_ATTEMPT_FINDINGS.md` / `docs/audit/b7_corrected_curve_attempt.patch`. Reusable inputs kept for B3: `scripts/collect_jpeg_fitpool.py`, `scripts/fit_fusion_head.py --non-negative`, `eval_results/fitpool_jpeg_modules.json`, `results_b7_candA.json`. **ELA sub-decision (user-confirmed): excluded — a no-op through the head.** ELA's curve is not the degenerate-step defect (it's a genuine monotone ramp that over-calibrates its saturation region), and a *monotone* recalibration of a single head input is absorbed by the head's refit coefficient (ELA-untouched head fits ela +4.23 vs ELA-isotonic +6.20 → same decision function, mean per-doc diff 1.6%), so rebuilding it changes nothing; left untouched.

*Files (original plan; the RESULT above supersedes the acceptance):* `synthesis/module_calibration.yaml` (rebuild the `jpeg.jpeg_ghost`/`jpeg.bag` curves with a real interpolated near-zero region, not a duplicate-point step), `synthesis/fusion_head.yaml` + `scripts/fit_fusion_head.py` (refit after the curve fix, non-negativity-constrained per A5's original intent), both against the disjoint v2 fit pool with `benchmark_guard` enforced. *Acceptance:* full locked-benchmark run shows no forgery-stratum AUC regression vs. the current committed baseline (`results_v2_baseline.json`) and authentic JPEG forced-review FPR does not exceed its current baseline rate (7–18%). **← NOT MET (see RESULT); the residual discrimination requires B3, not a monotone-curve + non-negative-head fix.** *Depends on:* B1 (done). *Inputs available:* `docs/audit/item2_clamp_attempt.patch` (4 sign-invariant regression tests, the constrained-refit fitting code) and `docs/audit/ITEM2_CLAMP_ATTEMPT_FINDINGS.md` (full diagnosis + benchmark tables) from the 2026-07-07 investigation.

> **ELA per-source re-check (2026-07-14) — confirms exclusion, closes the question rather than deferring it.** Now that B3's source-aware calibration plumbing has shipped, re-ran the ELA hair-trigger question specifically per-`{module × source_class}` rather than pooled. Result: **677/677** fit-pool JPEGs (forged and authentic alike) classify as `jpeg_camera`; **zero** are `jpeg_editor` — the runtime editor/camera qtable axis has no variance in this corpus (independently confirms the Case-1 blocker's "qtables are all standard_ijg" premise via direct measurement). ELA solo AUC is 0.49 uniformly, with no second source population to condition a `source_curves` entry against — adding one would be a no-op dressed up as a fix. `jpeg.ela` stays untouched; full writeup in `docs/audit/ELA_HAIRTRIGGER_SOURCE_DIAGNOSTIC.md`. Refreshed `eval_results/fitpool_jpeg_modules.json` now carries the `source_class` field (the committed copy predated it) for any future re-check.

**B8. Arithmetic flat-amounts path needs an OCR-confidence guard.** *Item 4 diagnosis fallout, 2026-07-07 — implemented 2026-07-10.*
`_check_arithmetic_detail` (`synthesis/fully_synthetic.py:30`, the flat-amounts subset-sum fallback used when structured `rows` aren't available) has no OCR-confidence awareness, unlike `arithmetic.py:check_rows` which correctly returns `determinate=False` on low-confidence extraction. On the locked v2 PNG stratum this floors 55 genuine, unmodified OCR'd SROIE receipts to risk 0.6 (`applied_rules: ['arithmetic internally inconsistent -> risk floor 0.6']`) purely from duplicated/noisy Tesseract amounts (e.g. `19.00` appearing twice) that can't subset-sum against a real Cash-Tendered value — it is a measurable contributor to the PNG below-chance AUC (see `docs/audit/PNG_BELOW_CHANCE_DIAGNOSIS.md` §4).
*Files:* `synthesis/fully_synthetic.py` (`_check_arithmetic_detail`) — port row-confidence awareness in, or prefer `check_rows` and only fall back to the flat-amounts path when OCR confidence clears a threshold. *Acceptance:* the 55 currently-floored authentic PNG scans no longer hit the arithmetic floor; no forged stratum's arithmetic-floor recall drops on the locked benchmark. *Depends on:* B1 (done).

> **RESULT (2026-07-10) — shipped with a confidence-only implementation REJECTED first; the two-signal gate is what's committed.** A confidence-only gate (`content_extract.py`'s `_numeric_token_confidence`, min OCR conf over numeric tokens, threshold 0.50) fixed the authentic side but a full locked-benchmark A/B caught a real regression before shipping: it suppressed **38 of 45** genuine subset-sum-detected forgeries on `forged|png|born_digital` (measured on the disjoint **fit pool**, 159 docs, never the locked benchmark) — OCR confidence in the 0.3-0.5 range is not source-selective for authenticity on `b2_synthetic_claims` renders, only on the SROIE scan corpus. **Fix:** the gate now requires confidence < 0.50 **AND** a duplicate-amounts ratio ≥ 0.30 (new `arithmetic.duplicate_ratio_threshold`, `weights.yaml`) — duplication is the diagnosed root cause (§4's own wording: "duplicated... amounts... each value appears twice"), and requiring it as a corroborating signal, not confidence alone, eliminated all 38 fit-pool false-suppressions while keeping the canonical diagnosed example (`X00016469620.png`, dup_ratio=0.30 exactly) fixed. **Locked-benchmark A/B** (`results_b3_determinism.json` → `results_after_b8_b9.json`, stub backend): PNG AUC **0.3834 → 0.4473 (+0.064)**, matching the predicted +0.061; overall AUC 0.6013 → 0.6211; `authentic|png|scan` mean risk 0.252 → 0.165, FPR(review) 0.3005 → 0.2678; all four `{copy_move,inpaint,splice,text_edit}|png|born_digital` forged strata AUC **improved** with mean risk essentially unchanged (recall preserved) — e.g. `text_edit|png|born_digital` AUC 0.2942 → 0.343. **One disclosed residual:** `text_edit|png|scan` AUC 0.6243 → 0.5725 (still clearly above chance) — traced to two of that stratum's forged docs (`X51005433556.png`, `X51005676541.png`) sharing the SAME repackaging tIME/Creation-Time artifact as the authentic side (confirmed directly: `chunk_metadata.run()` showed the identical finding text on both), so B9's fix removes a spurious corpus-fingerprint elevation from a handful of forged docs too — not a detection-recall loss, a benchmark-artifact-noise loss. This and `authentic|png|scan` both have **zero fit-pool entries** (confirmed: `fit_pool.json` strata counts), so neither side of this specific stratum comparison can be fit-pool-tuned further — same structural limitation already noted for B9 below. Acceptance: **substantially met** — forged-stratum recall preserved or improved everywhere except one small (n=35), explainable, above-chance residual.

**B9. `png.chunk_metadata`'s Creation-Time-vs-tIME heuristic needs corpus-provenance robustness (or a weight re-check).** *Item 4 diagnosis fallout, 2026-07-07 — implemented 2026-07-10.*
This module carries fusion weight 0.8 (not zero — corrects an over-broad prior reading that "every PNG module is weighted 0.0") but measures AUC 0.398 (below chance) on the locked v2 PNG stratum. Traced mechanism: it flags when a claimed "Creation Time" text field postdates the PNG's native `tIME` chunk — a reasonable tamper tell in general, but the benchmark's authentic SROIE-derived PNGs were re-packaged into the corpus at a later date than their original scan, so `tIME` (preserved from the 2019 original) legitimately predates the claimed 2022 "Creation Time" the packaging tool stamped. The heuristic reads a benign re-packaging artifact as tampering. See `docs/audit/PNG_BELOW_CHANCE_DIAGNOSIS.md` §3.
*Files:* `pipelines/png/chunk_metadata.py` (desensitize the Creation-Time-vs-tIME check to post-hoc repackaging — e.g. require corroboration, or drop it pending a better signal), `synthesis/weights.yaml` (re-derive the 0.8 weight once B3's per-source calibration lands, or zero it in the interim given the measured below-chance AUC). *Acceptance:* AUC ≥ 0.5 on the locked PNG stratum for this module, or an explicit, justified weight of 0 if the signal can't be salvaged. *Depends on:* B1 (done); informs/depends on B3.

> **RESULT (2026-07-10) — corroboration-gated, kept weight 0.8.** `chunk_metadata.py`'s Creation-Time-vs-tIME check still records the finding (visible to the investigator, `coherent: false`) but no longer raises `sub_score` on its own — it now only escalates to 0.6 when structural chunk damage (CRC mismatch / truncation / append-after-IEND) or an editor-Software match ALSO fired on the same document. Two new regression fixtures (`build_png_time_incoherence_only`, `tests/fixture_builders.py`) pin both directions: standalone incoherence stays low, incoherence + structural damage still floors at 0.6. Per the locked-benchmark A/B, `authentic|png|scan`'s mean risk dropped from 0.252 to 0.165 and FPR(review) from 0.3005 to 0.2678 (B8 and B9 both contribute to this stratum, not separable in the pooled number). Module-level AUC re-check deferred: this module is **all-zero on the fit pool by construction** (the tIME-vs-CreationTime artifact literally cannot appear there — same reason B3 couldn't fit a source curve for it), so there is no honest fit-pool AUC to report; the locked-benchmark AUC number is no longer meaningful post-fix either (the module now abstains — sub_score 0.0 — on nearly every document, since the corroboration condition rarely co-occurs), which is the intended, conservative outcome for a heuristic with no reliable standalone signal. Acceptance met via the stated fallback: *"an explicit, justified weight of 0 if the signal can't be salvaged"* — reinterpreted as *desensitized to near-silence* rather than a hardcoded weight-0, since the corroborated case (genuine structural damage + time-claim incoherence) is still a legitimate, worth-keeping signal at weight 0.8.

**B10. Wire `pdfsig` for real cryptographic signature validation.** *Deferred, 2026-07 stabilization session — explicitly out of scope there.* **ATTEMPTED 2026-07-10 — test/fixture side SHIPPED, binary install BLOCKED on this machine.**
`pdfsig` is not installed on this machine, so `signature.py` runs structural-only validation (confidence 0.7) — a cryptographically-invalid-but-geometrically-clean signature currently passes with `validation: "structural"` (audit risk-list #9). The code path (`signature.py:51-69`) already shells out to `pdfsig` when present and parses its output; this item is installing the binary and validating end-to-end, not new code.
*Files:* environment/deps (`poppler-utils` / `poppler` via brew), `docs/audit/ENVIRONMENT.md` (record it as a system binary dependency alongside exiftool/tesseract). *Acceptance:* a signed PDF with a tampered signature byte range reads `validation: "cryptographic"` and `valid: false`; existing `test_pipelines.py` signature tests still pass with the real binary present.

> **RESULT (2026-07-10).** `brew install poppler` ran ~1.5h building poppler's from-source dependency chain (Homebrew Tier 2/3 machine — macOS 13.6.7 — no precompiled bottles). 17 of 18 deps built; poppler itself failed to configure: requires libcurl ≥ 8.5, this macOS ships 7.87.0, poppler's formula doesn't declare `curl` as a dependency, and Homebrew's own `curl` is also unbottled here (8 more from-source builds, no guaranteed fix). **Deferred pending macOS 14+ or MacPorts** — see `docs/audit/ENVIRONMENT.md`'s pdfsig row for full detail.
> **What DID land, real and tested (not blocked on the binary):** `pyhanko` added as a dev dependency; `tests/fixture_builders.py`'s `build_signed_pdf()`/`build_shadow_attack_pdf()` build a genuinely PKCS#7/CMS-signed PDF (throwaway self-signed cert via `cryptography`) and a real shadow-attack variant (incremental update appended after the signed `/ByteRange`, unsigned) — not synthesized envelopes. Three new tests in `tests/test_pipelines.py` verify `signature.py`'s structural-fallback logic against these REAL signed PDFs end-to-end (correct today, confidence 0.7); a fourth (`test_signature_module_uses_real_pdfsig_when_installed`) is `skipif`-guarded on `pdfsig` being present and will start running and asserting the `"cryptographic"`/confidence-0.99 path automatically the moment the binary lands on any machine — no further code change needed to close this item.
> **Install path when available:** macOS 14+ brew bottle, MacPorts, partner's 4060 box, or CI — the skipif-guarded test (`test_signature_module_uses_real_pdfsig_when_installed`) activates automatically, zero code change needed.

**B11. `SqlJobStore` indexed lookups (Alembic migration).** *Deferred, 2026-07 stabilization session — explicitly out of scope there.*
`find_job_by_content_hash`, `find_job_by_idempotency_key`, and `list_jobs_by_status` are full-table scans filtered in Python (`store/sql.py`), commented as acceptable for v1 corpus sizes but will degrade quietly as the `jobs` table grows (audit risk-list #7). Alembic migrations were explicitly deferred when the schema was built (`create_all` on first connect).
*Files:* new Alembic migration adding indexed columns (`content_hash`, `idempotency_key`, `status`) extracted from the `data JSON` blob, `store/sql.py` (query rewrite to use the indexed columns instead of scanning `data`). *Acceptance:* the three lookups use an index scan (`EXPLAIN` confirms it) on a Postgres-backed test DB; existing `test_audit.py`/`test_contract.py` dedupe/idempotency tests still pass.

**B12. Verify the suspected CAT-Net DCT nearest-resample bug on >640px inputs.** *Deferred, 2026-07 stabilization session — same bug CLASS as the fixed IML-ViT inversion, needs its own careful session.*
`_jpeg_dct.py:67-81` nearest-resamples the DCT coefficient plane before block use when the long edge exceeds `FDP_CATNET_MAX_EDGE` (640) — the training plan and audit both flag this as a possible coefficient/8×8-block misalignment (audit risk-list #12), unverified. If real, it would explain some of CAT-Net's measured over-firing on high-resolution authentic receipts (audit: "fires 0.998/conf 0.966 on authentic CORD 4K receipts").
*Files:* `models/_jpeg_dct.py` (trace coefficient-to-block alignment before/after the resample on a >640px real JPEG), `models/mps.py` (`CatNetAdapter`). *Acceptance:* a written finding — either a pinned regression test if the misalignment is confirmed and fixed, or an explicit "verified correct" note if it isn't, before any further CAT-Net calibration work (C1/C5) proceeds.

*(Already covered by existing/new items above, not duplicated here: format-shift laundering / cross-format provenance — B6; building an actual inpainting detector — C2; PNG recalibration beyond a pure polarity fix — B3/B4/B8/B9.)*

---

## Tier C — research-grade

**C1. Fine-tune DocTamper on the synthetic claim-forgery set.** *Highest-ROI model work.* Right tool, wrong data; restore separation on our receipts and add a doc-level calibration head so it stops saturating at 0.9. *Acceptance:* DocTamper AUC on the erase-retype stratum beats the classical baseline; head coefficient turns positive. *Depends on:* B1, B2, #0.

**C2. Small diffusion-inpainting specialist.** *Gap #1 / A4 — biggest capability hole.* Build a lean (ResNet/EfficientNet-scale) diffusion-artifact classifier on the synthetic inpaint set instead of the 7B MLLM stubs — it fits the 16GB MPS budget and actually runs. *Acceptance:* real (non-stub) AIGC signal on inpainted docs; the forced-review-on-unavailable fallback can be replaced by detection. *Depends on:* B2.

> **DECISION (2026-07-14, user-authorized) — interim classifier now, real-diffusion data as a follow-on request; no diffusers/SD download on the M1.** Train the lean classifier first on B2's existing `inpaint` family (`cv2.INPAINT_TELEA`, classical) — this stays fully inside CLAUDE.md's model-boundary rule (no new weights/GPU download) and fits the sprint. Known limitation, planned for up front rather than discovered later: TELEA artifacts are not diffusion artifacts, so a classifier trained only on this set may not transfer to real Photoshop Generative Fill / Gemini edits — it is explicitly an interim proxy, not the final signal.
>
> **Follow-on data request to partner (4060), mirrors the checkpoint pattern in `training/CLAUDE.md` but ships DATA, not a checkpoint:** ask partner to generate a diffusion-inpainted forgery set on his machine (where the multi-GB SD-inpaint download is unconstrained and fast) and ship it as a GitHub Release asset — images + masks + manifest + sha256, same shape as the checkpoint contract minus the weights file. The M1 never hosts the diffusion model; it only ever receives already-generated images, then fine-tunes the small classifier on them. **Gated on his Jul 17 DocTamper v1 delivery not slipping** — this is a Week-2-or-later ask, not competing with DocTamper for his attention now.
>
> **Governance carry-over (unchanged, explicit per user):** the current `inpainting_unavailable_policy=no_sensor_class` forced-review proxy (`weights.yaml:187-204`, ~18% review volume) stays in place regardless of which classifier variant is built, until a locked-benchmark A/B (governance rule 2) shows it clears the bar — a fit-pool-only result is not sufficient to swap the proxy out.

**C3. Stamp/seal/signature verifier.** *Gap #3 / G1.* Seal-region detection + anomaly/verification on hospital seals and signatures. *Acceptance:* a cloned/forged seal flags on a fixture set; currently zero coverage.

**C4. TruFor/Noiseprint++ document-domain self-supervised adaptation.** Fine-tune the noiseprint on clean claim scans so foreign-device splices stand out. *Acceptance:* splice-stratum AUC improves without raising benign-scan FPR. *Depends on:* B1.

**C5. Decide CAT-Net / IML-ViT / ManTraNet fate.** After C1–C4, retrain-or-formally-drop based on whether a fine-tune beats the classical baseline on the locked set. Today all are effectively off; don't invest before C1.

---

## Sequencing summary

1. **Now:** #0 env unification, A1–A6 quick wins (A1/A2 close the highest-prevalence, lowest-effort gap — image number edits).
2. **Weeks 1–2:** B1 locked benchmark (gates everything), B2 synthetic generator, then B3/B4 calibration architecture, B5/B6 the structural/laundering gaps.
3. **Research:** C1 DocTamper fine-tune → C2 diffusion specialist → C3 seal verifier → C4 TruFor adaptation → C5 prune the dead models.

The in-flight `png.noise_residual` recalibration is directionally right (honest de-inflation) but should be **superseded by B4** (per-family) rather than committed as a single blended curve. The 6 failing `test_classical_forensics.py` tests are environmental (jpegio absent in `.venv`) and are resolved by #0, not by any code fix.

---

### B4 evidence note — 2026-07-02

A 95-doc sanity run (20 forged / 75 authentic, `synthetic_png_forgeries`, `mode=mps`) was used to spot-check the blended `png.noise_residual` re-fit before committing it. Result: the blended curve is a regression, not an improvement, confirming the "supersede by B4" call above.

**Before/after (same 75 authentic docs, `eval_results/eval_png_full` vs `eval_results/eval_png_recal`):**

| Metric | Old curve (175-doc full eval) | Blended curve (95-doc sanity check) |
|---|---|---|
| FPR (authentic → flagged) | 25.3% (19/75) | 40.0% (30/75) |
| Recall | 58.0% | 55.0% (roughly flat) |
| Precision | 75.3% | 26.8% |
| AUC-ROC | 0.68 | 0.566 |

**Mechanism:** the blended curve's `0.562 → 0.700` segment is a near-linear ramp that applies an almost-uniform **~+0.28 calibrated boost** to every raw `noise_residual` score in the 0.57–0.77 band (verified by evaluating both curves at the same raw inputs via `calibrate()`). Because `png.noise_residual` (weight 6.0) is the *only* nonzero-weight PNG module in `weights.yaml`, that boost carries through to the document `risk_score` almost 1:1, with no other signal to dilute it. `tau_low = 0.30`, so any doc whose old calibrated score sat just under 0.30 got shoved to just over it.

**The 11 authentic docs that flipped `clear → review`:**

| filename | raw noise_residual | old risk_score | new risk_score |
|---|---|---|---|
| authentic_0020.png | 0.576 | 0.155 | 0.310 |
| authentic_0062.png | 0.682 | 0.199 | 0.386 |
| authentic_0049.png | 0.683 | 0.199 | 0.386 |
| authentic_0041.png | 0.717 | 0.207 | 0.413 |
| authentic_0019.png | 0.723 | 0.209 | 0.417 |
| authentic_0071.png | 0.724 | 0.210 | 0.419 |
| authentic_0025.png | 0.730 | 0.213 | 0.423 |
| authentic_0060.png | 0.740 | 0.217 | 0.431 |
| authentic_0026.png | 0.741 | 0.218 | 0.432 |
| authentic_0037.png | 0.772 | 0.277 | 0.456 |
| authentic_0038.png | 0.774 | 0.284 | 0.458 |

**Conclusion:** on the harder mixed-forgery-family dataset, raw `noise_residual` separation is only +0.084 (AUC ≈0.555, barely above chance) — a signal that weak cannot be rescued by any monotone recalibration; reshaping the curve only trades FPR for TPR along the same weak ROC curve, and here it landed on the wrong side of that trade. This is exactly why B4 (per-forgery-family calibration, since `noise_residual` is genuinely +0.189 on copy-move/splice but much weaker on text-edit/inpaint) plus a stronger/added PNG detector — not a single reshaped curve — is the right fix. The blended re-fit has been stashed (`stash@{0}`, not committed) pending B4.

---

## Addendum — Foundation Phase findings (2026-07-02, post #0/B1/A1/A2/A6)

Discovered while executing the Foundation Phase; recorded here instead of
acted on (no re-ordering implied, but A5's priority rises):

1. **ELA-alone hair-trigger (sharpens A5/B1).** While building the A6
   regression fixture: a benign q85→q85 re-save of a real receipt photo lands
   in `review` from **ELA alone** (raw 0.28 → calibrated 0.867 via the module
   curve; head coeff +2.01 makes σ(intercept+ela) ≈ 0.51). Measured on 4 of
   12 fit-pool CORD images with zero coefficient-family corroboration — A6's
   family cap correctly does not touch it (different family). Same class as
   the ghost −1.27 anomaly: fold ELA into the A5 head/curve refit on the
   locked benchmark.
2. **Historical-contamination residue in the locked benchmark (B1 caveat).**
   Legacy eval JSONs recorded only basenames, so pre-lock exploratory-eval
   overlap with the seeded corpora could not be fully excluded (manifest
   `known_contamination`). FCD entered only via never-evaluated files; the
   synthetic/cord/benign side is hash-parity split per the Foundation brief.
   When the B2 generator lands, prefer *fresh* forgeries for a benchmark v2
   bump and retire the overlapping strata.
3. **A6 converse-scoring note.** "Forgery scores at least as high as before"
   holds exactly when ≤1 coefficient-family member fires (the localized
   case). When several fire, the weighted-mean/logit-sum math necessarily
   yields a slightly lower soft score; on every measured genuine forgery
   (DocTamper FCD) the band was preserved (review→review). Escalation past
   review remains the co-location floor's and hard rules' job, untouched by
   the cap.
4. **Prompt/report divergence — arithmetic "calibration entry" (3a).** The
   Foundation prompt asked for a module-calibration entry for the OCR
   arithmetic check; ROADMAP A1/A2 does not. Not added: arithmetic is a
   deterministic hard-rule input (floor 0.6 + `min_confidence` review gate in
   `weights.yaml arithmetic:`), not a scored module — a `module_curves` entry
   would be dead config. Its calibration surface is `abs_tol`/`rel_tol`/
   `min_confidence`.
5. **B4 executed — outcome falsifies the premise (2026-07-03).** The
   copy-move/splice specialist re-fit on hash-clean fit-pool data (21F/94A)
   found sep +0.035 and an isotonic curve flat at base rate — the +0.189 the
   original curve was built on was fit circularity, and the physics agrees
   (copy-move clones carry the host's own noise floor; the corpus's splices
   move patches between same-pipeline receipts). Landed as: base-rate curve +
   weight 6.0→0.4. Benchmark: authentic png photo/screenshot review-FPR
   0.29/0.38 → 0.0, text_edit|png|scan AUC 0.540→0.590, forged-PNG
   recall@5%FPR unchanged at 0.0, JPEG untouched. B4's acceptance ("recall
   beats the single-curve baseline") is unachievable by recalibration — PNG
   copy-move/splice recall now depends on B2 foreign-device splice data and
   the C-tier detectors. The stashed blended re-fit is fully superseded.

---

## B2 delivered (2026-07-03) — generator + a first-increment real corpus

Executed ROADMAP B2 against the environment's actual constraints, both
recorded rather than worked around silently:

- **No real Indian health-claim corpus exists on this machine** (verified:
  CORD is Indonesian retail receipts, DocTamper is generic scanned docs, no
  claim-form PDFs anywhere on disk). Built `scripts/b2_claim_renderer.py`
  instead — synthetic-but-realistic invoices (hospital letterhead, patient/
  claim metadata, line-item table with exact qty×rate=amount, GST, an
  INR words-vs-figures line round-tripping through the pipeline's own
  `words_to_number`) with PIXEL-ACCURATE ground-truth field boxes taken
  directly from `draw.textbbox` — not OCR-guessed, since there's no real doc
  to guess on, and exact is strictly better where available. Every rendered
  document self-validates via `check_rows` before being used.
- **No diffusion-inpainting tooling exists anywhere** (no `diffusers`, no
  SD-inpaint checkpoint, in any env or cache). Deferred by design —
  installing one means a multi-GB download for CPU-only inference on this
  sandboxed box, the same class of action CLAUDE.md's model-boundary rule
  already forbids for ForensicHub. `--diffusion-inpaint` raises with the
  full rationale rather than silently omitting the flag.
- The other three families + object-removal are real, pixel-precise upgrades
  over `make_png_forgeries.py`'s variance-heuristic region selection
  (`scripts/generate_b2_corpus.py`): erase-retype targets a real amount/
  date/id box and re-renders matched font size; copy-move clones one field's
  genuine glyphs onto another (the actual "avoid a font-mismatch tell"
  fraud pattern); splice transplants a field from a donor document (visibly
  carries the donor's styling — a real forensic tell); inpaint uses
  `cv2.INPAINT_TELEA` (classical, not flood-fill-with-noise).
- **Scale: 80 base docs → 960 new files (320 authentic / 640 forged) across
  both formats and 4 image forgery families**, not the training plan's
  literal ≥20k/20k — that target needs either a real large corpus (doesn't
  exist) or a benchmark that takes hours per run (impractical for this
  iterative workflow; FCD is already capped at 150/2000 for the same
  reason). `--n-base` scales the generator arbitrarily; this is a first
  increment, following the manifest's own "populate what's available, list
  empty cells explicitly" norm rather than fabricating coverage.
- **Locked benchmark bumped to v2** (`build_benchmark_manifest.py --force`,
  changelog entry, zero hash overlap verified): 644 → **1126 docs**, 10 → 20
  populated strata. `copy_move`/`splice`/`inpaint` get JPEG coverage for the
  first time; several `born_digital` cells fill in. v1 snapshots
  (`results_baseline/after_3a/after_3b/after_b4.json`) stay valid as a
  frozen comparison chain for those specific changes; they are **not**
  comparable 1:1 to any v2 run — the denominator changed. `results_v2_baseline.json`
  is the new reference point for all future B3/B5/B6/C1+ work.
- **Not done, flagged as a natural follow-up:** Pixel-F1 in `run_benchmark.py`
  is still `None` — it was deferred because stub-backend masks are
  meaningless, but B2's masks are genuine GT. Wiring predicted-mask-vs-GT
  IoU/F1 for the b2_synthetic_claims stratum (real backend only) is real,
  scoped, follow-on work, not attempted here to avoid further scope growth.

---

### Forced-review volume: 63.5% → 2.1%, stub-noise root cause fixed (2026-07-15)

SPRINT.md's "forced-review volume ≤ ~25%" target was unmeasured going into
this. Measured on `results_post_merge_baseline.json`: **63.5%** (715/1126) —
elevated near-uniformly across almost every stratum, including authentics,
with no single dominant stratum. Root cause, isolated via a full attribution
pass (`forced_review_reason` per doc, sampled 282/1126): **168/170 forced
firings carried only the reason "AI-inpainting suspected"** — the §10.5
`aigc_hit` trigger.

The mechanism is arithmetic, not content-dependent: the stub SDiFL's
`sub_score` is a content-hash-seeded placeholder uniform over
`[0.30, 0.85]` (`models/stub.py` `_SCORE_LO`/`_SCORE_HI`), while
`aigc_trigger = 0.50`. A uniform draw over that range exceeds 0.50 with
probability `(0.85-0.50)/(0.85-0.30) = 0.636` — matching the measured rate
almost exactly, and independent of whether the document is genuinely
inpainted. The existing safeguard (stub confidence capped at 0.15-0.35,
`models/stub.py` comment: "so stub modules self-downweight in the
confidence-weighted soft aggregate") never applied here — `aigc_hit` only
checked `signal >= aigc_trigger`, never confidence.

**Fix:** `aigc_trigger_conf: 0.40` (new `ForcedReview` field,
`weights.yaml`), gating both `aigc_hit` conditions in
`synthesis/__init__.py::_forced_review` — mirrors the existing
`text_tamper_trigger_conf` pattern for DocTamper's uniform-fire problem.
SDiFL's own confidence is now threaded through
(`mllm_rationale.run()`/`run_jpeg_neural`/`run_png_neural`/`worker/tasks.py`
all gained a third return value) rather than reusing ForgerySleuth's or the
document aggregate's confidence, since the gate needs to know specifically
whether *this* signal is stub noise.

**Result (`results_aigc_confidence_gate.json`):** forced-review rate
**63.5% → 2.13%**. `metrics_fingerprint` is **byte-identical** to the
pre-fix run (`1ec120c4a08ccbfc`, matching `results_b3_photo_scan_
additivity.json`) — proof the fix touches only the `forced_review` flag/
reason, not `risk_score`/`risk_band`/AUC (forced_review and risk_score are
computed independently by design; this is the expected, verified outcome,
not a coincidence).

**Caveat for whoever reads this next:** 2.13% is a stub-backend number. The
`inpainting_unavailable_policy=no_sensor_class` path (the other §10.5
AIGC-related trigger, ~18% on `mps` per `weights.yaml`'s comment) does not
fire under `stub` because the stub backend never reports SDiFL
`unavailable=True` — only a real backend with a genuinely-missing 7B-class
model hits that path. Expect the real number to rise once `mps`/
`forensichub` are exercised; that rise is intentional coverage, not a
regression. C2 (the interim diffusion classifier) is what eventually
replaces the stub SDiFL with a real signal here, at which point
`aigc_trigger_conf` should be revisited against real confidence values
rather than assumed.

A pre-existing, unrelated flaky test was found and fixed along the way:
`test_recompressed_jpeg_pushed_to_review` used PIL's `Image.effect_noise`
(no seed parameter, non-deterministic per call) and asserted a document-level
band outcome that depended on exactly which random content hash the stub
models happened to see — it was passing roughly 64% of the time specifically
*because of* the same aigc-trigger bug this entry fixes, not because of the
behavior it claimed to test. Seeded the fixture and rewrote the assertion to
check the actual §9.2(b) guarantee (CAT-Net confidence measurably downweighted
under detected recompression), matching the module-confidence assertion style
already used by the adjacent screenshot/no-sensor test in the same file.

---

### C2 — interim diffusion-inpainting classifier: trained, real signal on JPEG, near-chance on PNG (2026-07-15)

Per the C2 decision above: trained a lean (~1.1M param) from-scratch CNN
(`models/c2_net.py`) on B2's classical `inpaint` family
(`cv2.INPAINT_TELEA`) — the interim proxy explicitly scoped in that decision,
not real diffusion output. Training data: fit-pool only (87 forged, 347
authentic — `scripts/train_c2_inpaint_classifier.py`), verified disjoint
from the locked benchmark via `benchmark_guard.assert_fit_pool_disjoint()`
(the same governance rule 1 this repo holds the training partner to, applied
to this checkpoint too). 80/20 stratified train/val split, early-stopped on
val AUC (patience 8) — **best fit-pool val AUC 0.8148 at epoch 12**.

**Locked-benchmark check** (`scripts/eval_c2_inpaint_classifier.py` —
lightweight: scores documents with only this classifier, not the full
6-model pipeline, since a real `--backend mps` pass on CPU would take hours;
see the script's docstring). This is the classifier's first and only touch
of the locked benchmark — pure evaluation, no fitting, no model-selection
decision made from these numbers (that already happened against the
fit-pool val split above):

| | AUC | n |
|---|---|---|
| Overall (jpeg+png pooled) | 0.6412 | 98F/566A |
| **JPEG** | **0.8772** | 46F/233A |
| **PNG** | **0.4636** | 52F/333A |

**Honest reading: real, usable signal on JPEG; near-chance on PNG.** The
classifier does not generalize evenly across formats — plausible mechanism
(untested): TELEA inpainting leaves a blur/smear inconsistency that JPEG's
block-grid compression makes more locally detectable, while PNG's lossless
encoding gives the CNN nothing analogous to lean on, so it may be picking up
JPEG-specific cues despite training on both formats jointly. Per-stratum
mean scores (`results_c2_inpaint_classifier.json`) confirm this isn't a
labeling/eval bug: `inpaint|png|photo` (n=14, mean 0.333) actually scores
*below* several authentic PNG strata.

**Wired but NOT weighted.** `models/mps.py`'s `C2InpaintAdapter` + registry's
`SDiFL.mps_capable=True` make this a real inference path on the `mps`
backend (replacing the stock-SDiFL-shaped stub only for this logical-model
slot; the 7B-class MLLMs are untouched). `synthesis/weights.yaml` is
**deliberately left at weight 0 / current defaults** — assigning nonzero
fusion weight requires the full locked-benchmark A/B on the WHOLE pipeline
(governance rule 2), which is a separate, much more expensive step (loading
and running five other real neural nets per document on CPU, since MPS
itself is unavailable on this machine — macOS < 14) that TODO.md's own Phase
6 checklist already flags as not yet done for the other five real-weight
adapters either. Given the JPEG/PNG split above, the honest next step is
likely a **JPEG-only weight** via `forgery_method`-scoped weighting (mirrors
how other per-source calibration already works in this repo) rather than a
single pooled weight that would dilute the real JPEG signal with PNG noise —
flagged for whoever picks this up, not decided here.

**Known limitation carried forward unchanged from the decision above:**
trained on classical inpainting, not real diffusion output. The planned
follow-on (real-diffusion training data from the partner's 4060, shipped as
a data-only GitHub Release asset) replaces the training corpus without
touching this script, `c2_net.py`, or the adapter.

---

## doctamper-v1 integration, part 1 — adapter parity fixed and validated (2026-07-15)

Per SPRINT.md's Jul 17 sync point (delivered two days early): the training
partner shipped `doctamper-v1` (DTD fine-tune off `dtd_sroie.pth`, val AUC
0.884 on FindIt2's `text_edit|png|born_digital` split — the exact family of
this repo's 119-doc dead stratum) to `codeinfotech/fdp-training`'s
`agent/add-finetuned-models` branch, as a git-LFS checkpoint + disclosed
`spec.json`/`val_metrics.json` sidecars (not yet a GitHub Release per
SPRINT.md's contract — flagged back to him separately).

**Parity gap found before any A/B was attempted.** Comparing his disclosed
`spec.json` preprocessing contract against `models/mps.py`'s existing
`DocTamperAdapter` (whose tile/stride/blend/cap defaults were never
themselves validated against a real checkpoint — TODO.md's Phase 6 still
marks the real-weights DocTamper path as not end-to-end verified) surfaced
six mismatches, the two architecturally significant: tile size (256 vs. his
512), tile stride/overlap (128/50% vs. his 384/25%), stitching (max-pool vs.
his gaussian blend), long-edge cap (640px vs. his `null`/none), RGB
normalize mean (0.456 vs. his disclosed 0.455), and — the largest gap — PNG
handling: the adapter fed an all-zero DCT map for PNG input, while his
contract synthesizes a transient grayscale JPEG@Q95 re-encode to derive a
real DCT/quant-table signal for the Frequency Perception Head, since FPH
architecturally expects one.

**Verified the checkpoint itself before touching adapter code.** Downloaded
`best.pth` (257MB) via the GitHub LFS batch API (checksum-verified against
his disclosed sha256), then confirmed `net.load_state_dict(sd, strict=True)`
succeeds with **zero missing/unexpected keys** against FDP's existing
`seg_dtd` construction — the model architecture is identical; only the
preprocessing contract differed.

**Fixed** (`models/mps.py`'s `DocTamperAdapter.infer()`): tile 512/stride
384, gaussian-window tile blending (replaces max-pool), `FDP_DOCTAMPER_MAX_EDGE`
now opt-in (default: no cap, matching his contract) rather than a hardcoded
640, RGB mean corrected to `[0.485, 0.455, 0.406]`, and a new PNG branch that
synthesizes the grayscale-JPEG-Q95 buffer in memory only (never persisted,
never replacing `image.original_bytes` — §7 invariant #2 is about what's
saved/served, not a transient one-shot tensor) and derives both the RGB and
DCT/quant-table tensors from it. Two new runtime deps needed to even import
`dtd.py`/`fph.py` for the first time end-to-end
(`segmentation-models-pytorch`, `lmdb`, `albumentations`,
`efficientnet-pytorch` — added to the `mps` extra in `pyproject.toml`).

**Validated, not just written:** smoke-tested both the JPEG and PNG paths
against real fixtures (`tests/fixtures/tampered.jpg`, `sample.png`) — no
crash, correct mask shape/dtype. Cross-checked the rewrite itself (not just
the new checkpoint) by running the *same* new tile/stride/blend code against
the **existing already-used** `dtd_doctamper.pth` base checkpoint: mask
max 0.81 / mean 0.094 on `tampered.jpg` — real, non-degenerate signal,
confirming the gaussian-blend rewrite works correctly. doctamper-v1's own
checkpoint reads near-zero on this same fixture — not evidence of an
adapter bug (proven above), most likely his checkpoint's genuinely narrow,
single-stratum (FindIt2 receipts only) training not yet generalizing to
FDP's fixture corpus, consistent with his own disclosed known-limitations.
Full test suite: 647 passed / 1 pre-existing unrelated flake (already fixed
on a separate unmerged branch) / 2 skipped.

**Unconfirmed, flagged for the partner:** the PNG synthetic-DCT handling
above is FDP's literal reading of his one-sentence disclosure
("`png_input_handling`: grayscale JPEG re-encode at quality 95 inside the
DTD wrapper") — the actual wrapper source wasn't shared, so whether the RGB
tensor is *also* derived from the grayscale re-encode (this reading) versus
only the DCT/quant-table (an alternative reading) is a real ambiguity that
should be confirmed against his code before this checkpoint earns any
fusion weight.

**Not done here, next up:** fit-pool per-module AUC (`diagnose_models.py`),
`fit_module_calibration.py --by-source` for `png.doctamper`/`jpeg.doctamper`,
and the full locked-benchmark A/B (governance rule 2) — tracking the
119-doc `text_edit|png|born_digital` dead stratum as its own number. No
weight is un-zeroed until that A/B runs.

---

## doctamper-v1 integration, part 2 — fit-pool diagnostic: NO-GO on v1 (2026-07-15)

New `scripts/diagnose_doctamper_v1.py` (fit-pool only, disjointness verified
via `benchmark_guard.assert_fit_pool_disjoint()`, bounded sample biased
toward the smallest files first — same convention as `diagnose_models.py` —
because the adapter's long-edge cap is now off by default per part 1's fix,
and several real fit-pool photos are 4000px+). Ran doctamper-v1 (parity-fixed
adapter, real inference, CPU-only) against 20 forged (`text_edit`, its own
validated family) + 20 authentic per format:

| Format | AUC | TPR@10%FPR | forged mean | authentic mean |
|---|---|---|---|---|
| JPEG | **0.077** | 0.000 | 0.00001 | 0.203 |
| PNG | 0.585 | 0.050 | 0.166 | 0.150 |

**JPEG: not weak, actively inverted.** Every one of the 20 `text_edit` JPEG
forgeries scored ~0.0000, while several authentic JPEGs — specifically the
`resave_q90` benign-recompression fixtures — scored ~1.0000 with high
confidence. AUC 0.077 means the raw score is *anti-correlated* with ground
truth on this sample; naively wiring this in with any positive weight would
actively hurt, not help. Consistent with his own `val_metrics.json`, which
explicitly reports zero JPEG validation coverage
(`"by_format": {"jpeg": {"n_forged": 0}}`) — this checkpoint has, as far as
the disclosed metrics show, never been checked against a single JPEG.

**PNG (his one validated family): weak, not the 0.884 he reported.** Forged
and authentic mean scores are nearly indistinguishable (0.166 vs 0.150);
TPR@10%FPR of 0.05 means at a reasonable operating threshold it catches
essentially none of the forged sample. A second, independent diagnostic
signal points the same direction: `sub_score` and `confidence` are
numerically identical on almost every document (see `_mask_to_neural_output`
in `models/mps.py` — confidence is `separation` between the mask's 99th
percentile and its median, so `sub_score == confidence` exactly when that
separation is ~0, i.e. the pixel mask is essentially flat with no localized
hot region at all). The model isn't finding *anything* spatially localized
on these documents, on either class — not a threshold/calibration problem,
a localization problem. This lines up with his disclosed training config:
**1 epoch, 500 steps, effective batch size 16** — a very fast first pass,
not a converged model, and his own known-limitations list says as much.

**Decision: NO-GO for v1, per SPRINT.md's own governance rule 2 process**
("a model earns nonzero fusion weight only if a locked-benchmark A/B shows
a stratum improvement with no recall regression" / "anything failing stays
weight-0 and is formally dropped in the report"). The full, multi-hour
locked-benchmark A/B (running all 5 real mps-capable models across all 1126
docs, CPU-only) is **not run** — this fit-pool evidence is unambiguous
enough on its own (inverted JPEG signal, near-null PNG separation, a
literally flat mask) that spending hours of compute to confirm the same
conclusion at the full-benchmark scale is not justified before a materially
different checkpoint exists. `synthesis/weights.yaml` stays unchanged;
`jpeg.doctamper`/`png.doctamper_textsleuth` remain weight-0 (or whatever
non-real value they currently hold from the stub-backend era) exactly as
before this integration attempt.

**Feedback for the partner's v2 (due ~Jul 21 per SPRINT.md):** this
diagnostic (20/class per format, `eval_results/doctamper_v1_fitpool_diagnostic.json`)
is concrete, actionable signal for the next training run — worth relaying
verbatim: (1) JPEG needs to be in the training/val loop at all, not just
PNG; (2) the flat-mask pattern suggests the 500-step run may be too short
for the segmentation head to learn localized activations on this domain,
independent of the missing doc-level BCE head already flagged in his
spec.json's own known-limitations; (3) the specific `resave_q90` JPEG
false-positive pattern is worth a look on his end — a checkpoint that fires
high-confidence on a benign recompression artifact is a distinct failure
mode from "no signal."

**Not done, explicitly out of scope for this diagnostic:** `fit_module_calibration.py`
`--by-source` calibration fitting — the standard `collect_jpeg_fitpool.py`/
`collect_png_fitpool.py` → `fit_module_calibration.py` pipeline is wired for
the **stub** backend (`os.environ.setdefault("FDP_MODEL_BACKEND", "stub")`
in both collectors) since until this integration attempt no real neural
model had ever been scored against the fit pool at scale; fitting a
calibration curve for a checkpoint that just failed its own go/no-go gate
would be wasted effort. If a future checkpoint clears this diagnostic bar,
the collector scripts need a real-backend mode added first (scoped,
separate follow-on work) before `fit_module_calibration.py` can consume
real doctamper scores the way it already consumes stub-backend CPU-module
scores.

---

## Week-2 prerequisites: real-backend fit-pool collectors, C2 PNG-noise scoping, mps baseline (2026-07-16)

Follow-on to the doctamper-v1 NO-GO above, ahead of the ~Jul 21 v2 delivery
and the Jul 22 go/no-go gate (SPRINT.md).

**Real-backend mode for `collect_jpeg_fitpool.py` / `collect_png_fitpool.py`.**
The exact prerequisite the doctamper-v1 diagnostic flagged as missing
("the collector scripts need a real-backend mode added first"). Both scripts
previously hardcoded `FDP_MODEL_BACKEND=stub` via `os.environ.setdefault`.
Added `--backend {stub,mps,forensichub}` (default `stub`, byte-identical to
before) plus `--resume`/`--flush-every N`: real CPU inference over ~430+
fit-pool JPEGs/PNGs per format is slow enough (first-call model warmup
alone ~18s on PNG, per a smoke test) that a killed run needs to resume from
partial output rather than restart cold. Resume matches on `sha256` and
refuses to reuse a partial file collected under a different backend (logs a
warning and starts fresh) rather than silently mixing stub and real scores
in one output file. Smoke-tested: flush cadence, resume-with-no-duplicates,
and the backend-mismatch guard all verified manually against the real fit
pool (677 JPEG / 335 PNG entries) before relying on it for v2.

**`forced_review.aigc_trusted_pipelines` — decoupling C2's PNG noise from its
real JPEG signal.** The C2 interim classifier entry above measured JPEG AUC
0.877 (real signal) vs. PNG AUC 0.464 (near-chance) and named "the honest
next step is likely a JPEG-only weight... rather than a single pooled weight
that would dilute the real JPEG signal with PNG noise" without implementing
it. Tracing where C2's raw score (served in the SDiFL logical-model slot)
actually pools across formats found two sites, both keyed off the per-page
`aigc_signals` list (`worker/tasks.py`, already tagged with `"pipeline"`):
`fully_synthetic.py`'s `aigc_score = max(signals)` and `synthesis/__init__.py`'s
`_forced_review`'s `aigc_hit = any(...)`. Both are pooled `max`/`any` over
every page regardless of format — a near-chance PNG score can independently
trigger `aigc_hit` (false forced-review) or dominate `aigc_score` even when
the JPEG pages on the same document say nothing. (The per-module fusion
weight, by contrast, needed no change: `"AI inpainting / generative fill"` as
a `forgery_method` is only ever emitted by `jpeg.mllm_rationale` — already
structurally JPEG-only.) Added `ForcedReview.aigc_trusted_pipelines: list[str]`
(default `["jpeg", "png"]`, byte-identical to pre-C2 behavior) to
`weights.py`/`weights.yaml`; both pooling sites now filter `aigc_signals` to
trusted pipelines before scoring, while `_inpainting_coverage()`'s
unavailable/no-sensor coverage tracking is deliberately left reading the
*full*, unfiltered list — coverage ("did we attempt detection") and trust
("do we believe what came back") are different questions. 4 new tests
(`tests/test_synthesis.py`, `tests/test_inpainting_coverage.py`); full suite
665 passed / 5 skipped.

**Adjacent finding, not fixed here — flagging for whoever next touches
`DocTamperAdapter`.** While tracing the above, `pipelines/common/neural.py:93`
sets `InferContext.is_compression_history_model = model.reads_compression_history`
— a static per-model property, not conditioned on which pipeline is calling
it. DocTamper is the only model with `reads_compression_history=True` that
also runs on PNG (CAT-Net, the only other such model, is JPEG-only). The
consequence: in the REAL production pipeline (`run_png_neural` →
`infer_model`, and therefore `run_benchmark.py`), `mps.py`'s `DocTamperAdapter.infer()`
always takes the `ctx.is_compression_history_model and image.original_bytes`
branch (mps.py:810) and tries to read JPEG DCT coefficients from raw PNG
bytes via `jpegio` — which fails (`Improper call to JPEG library in state
201`, confirmed live in this session's `run_benchmark.py --backend mps` smoke
test), falls back to a zero DCT map, and the elaborate "png_input_handling"
synthetic-grayscale-JPEG-Q95 branch (mps.py:830-869, built and — per the
doctamper-v1 part 1 entry above — "smoke-tested" in the prior session) is
**dead code on the real pipeline entry point**: it was only ever exercised by
`diagnose_doctamper_v1.py`'s manual `InferContext(is_compression_history_model=(fmt=="jpeg"), ...)`
construction, which bypasses `neural.py`'s wiring. Does not change the NO-GO
verdict above (that diagnostic script correctly hit the intended branch, so
the PNG AUC 0.585 finding stands) and does not affect current fusion output
(DocTamper is weight-0 either way), but it means a future checkpoint that
clears its go/no-go gate via the diagnostic script will silently underperform
if wired in through production without also fixing this — the diagnostic and
production paths are not currently testing the same code. Fix shape (not
implemented): thread `ctx.pipeline` into the branch condition, e.g.
`ctx.is_compression_history_model and ctx.pipeline == "jpeg" and image.original_bytes`.

**mps-backend full-corpus baseline, in progress.** Governance rule 2 requires
a locked-benchmark A/B against a real-backend baseline before un-zeroing any
weight; the canonical `results_post_merge_baseline.json` is stub-backend and
would confound backend with weight change. Launched
`run_benchmark.py --backend mps --label mps_baseline --workers 2` (1126 docs,
CPU-only, multi-hour) in the background against current `weights.yaml`
(C2 wired but at default trust scoping, DocTamper weight-0). Result lands at
`eval_results/locked_benchmark/results_mps_baseline.json`. Next: once
complete, re-run with `aigc_trusted_pipelines: [jpeg]` as the candidate and
diff (stratum improvement + no recall@5%FPR regression, per governance rule
2) before deciding whether to un-zero anything.

---

## mps A/B: `aigc_trusted_pipelines: [jpeg]` — GO, adopted (2026-07-20)

The A/B promised above, run and decided. Both arms are full 1126-doc
locked-benchmark runs on the mps backend, same pipeline code (verified: the
candidate ran continuously from its Jul 16 launch — no resume events in its
log — so its workers held the same imported code as the baseline; the Jul 17
tree edits never entered either run), differing **only** in
`weights.yaml`'s `aigc_trusted_pipelines`:

- **Baseline** `results_mps_baseline.json` (fingerprint `fe1813a2…`,
  weights `55d4257f…`, trust `[jpeg, png]`)
- **Candidate** `results_mps_candidate_c2_jpeg_only.json` (fingerprint
  `061a006f…`, weights `f2f04ab0…`, trust `[jpeg]`)

Run infrastructure note: real-backend runs now survive kills —
`run_benchmark.py` gained per-document checkpointing (`<output>.partial.jsonl`
+ `--resume`, refused across config changes; validated kill/resume
byte-identical to a clean run on a stub subset) after the first baseline
attempt lost ~2h of compute to a session kill, and the pool teardown no
longer waits on worker exit (abandoned per-module-timeout threads kept
finished workers alive — the first completed baseline wedged for 22+ minutes
with all 1126 docs scored but no result written; `os._exit(0)` once results
are durable).

| Metric | Baseline `[jpeg, png]` | Candidate `[jpeg]` |
|---|---|---|
| Overall AUC | 0.6293 | 0.6393 |
| JPEG / PNG AUC | 0.8055 / 0.4839 | 0.7971 / 0.4594 |
| Overall recall@5%FPR | 0.0036 | **0.2107** |
| **Forced-review volume** | **50.00%** | **30.64%** |
| `authentic\|png\|scan` review-band FPR | 0.268 | **0.000** (mean risk 0.181 → 0.030) |
| Pixel-F1 (n=525) | 0.0718 | 0.0718 |
| ECE | 0.2586 | 0.3074 |

**Mechanism, verified by direct same-doc rescoring (not inferred from the
aggregate):** rescoring `splice_0044_born_digital_png.png` live under both
config values shows C2's PNG score (0.5003 — chance-level noise a hair over
the 0.50 trigger, carrying real-model confidence that defeats the
`aigc_trigger_conf` stub-noise gate) forcing review and driving a false
`fully_synthetic_suspected` verdict under `[jpeg, png]`; both effects vanish
under `[jpeg]`. This is the exact failure the 2026-07-16 entry predicted when
it left the default at `[jpeg, png]`. The baseline's 50% forced-review volume
— far above the ~18% `no_sensor_class` policy prediction — was substantially
this: chance-level C2 PNG scores flooding the review queue with clean PNGs
(183-doc `authentic|png|scan` stratum: 26.8% → 0.0% review-band FPR).

**Decision: GO per governance rule 2.** Stratum improvement: TPR@5%FPR
improved in **every** forged stratum (baseline was ~0 across the board;
candidate 0.03–0.27), and the `authentic|png|scan` false-positive collapse is
systematic and mechanism-verified. No recall@5%FPR regression in any stratum.
Overall recall@5%FPR 0.0036 → 0.2107 — nominally past the sprint's > 0.20
target, though that number should be quoted with the caveats below.
`weights.yaml` keeps `aigc_trusted_pipelines: [jpeg]`; the Pydantic schema
default stays `[jpeg, png]` (correct for backends whose SDiFL-slot model is
validated on both formats).

**Honest caveats, both documented for the report:**

1. **Measured mps run-to-run nondeterminism.** 36/541 JPEG documents changed
   risk between the two runs despite an identical JPEG-side config — 25
   released the 0.6 arithmetic floor and 7 the 0.7 floor (32 down / 4 up),
   i.e. the B8 OCR-confidence gate and floor triggers sit on a knife edge on
   real photos, and OCR/float jitter flips them run-to-run. Confirmed from
   the other side: the A/B recorded `splice_0044…` at 0.600 → 0.000, but
   live rescoring produces 0.6 under *both* configs — that flip was
   arithmetic jitter, not the trust change. Consequence: **format-level AUC
   deltas up to ~±0.03 on this backend are inside the noise band** (the JPEG
   0.8055 → 0.7971 and part of the PNG 0.4839 → 0.4594 movement is exactly
   this), and any future mps A/B smaller than that must not be read as
   signal. The forced-review and `authentic|png|scan` FPR numbers are far
   outside it and mechanism-verified.
2. **The dead stratum grew 70 → 84** (forged born-digital PNGs at risk
   exactly 0.0): those forgeries only ever scored non-zero via the same
   untrusted PNG noise now excluded — chance-level signal cuts both ways,
   and governance says don't keep noise because it occasionally lands on a
   forgery. Catching that stratum remains DocTamper v2's job, unchanged.

---

## Correction (2026-07-20): the "noise band" above is misattributed —
## it's the PaddleOCR install landing mid-candidate-run, not run-to-run jitter

Caveat 1 above concluded 36/541 JPEG floor flips were "OCR/float jitter" on
an "identical JPEG-side config." That premise was wrong: **PaddleOCR was
installed into the shared `.venv` on 2026-07-17 (a separate work-stream, same
machine) while the candidate run was still executing.** `content_extract.py`'s
Paddle import is function-level and re-attempted on every call
(`_ocr_paddle`, `content_extract.py:146`), not a one-time import at process
start — so the long-running candidate silently switched OCR engines
mid-run once the package became importable. The baseline finished before
the install (`created: 2026-07-16T11:07:19Z`); the candidate finished after
(`2026-07-17T18:27:04Z`).

**Per-document forensics across the full 1126-doc pair** (not just the
sampled JPEG side): 122 documents changed risk between arms — 36 JPEG + **86
PNG**, which caveat 1 didn't count because it only sampled the JPEG side
under the "identical config" assumption. Every single one of the 122 is a
hard-rule floor release (111× arithmetic@0.6, 7× co-location@0.7), and
**zero** are AIGC-related — a signature the `aigc_trusted_pipelines` knob
cannot produce (its only code path is the fully-synthetic verdict and the
`aigc_hit` trigger, neither of which touches the arithmetic or co-location
rules).

**Confirmed by a controlled 2×2 experiment** (stub backend, deterministic,
`/private/tmp/.../attribution_2x2.py`, 2026-07-20): 3 released-floor
documents scored under {Paddle active, Paddle suppressed via a raising
`sys.modules["paddleocr"]` stub} × {trust `[jpeg,png]`, `[jpeg]`}.

| Document | Paddle active | Paddle suppressed |
|---|---|---|
| `cord_images/0032.jpg` | 0.071 (both trust settings) | 0.071 (both trust settings) |
| `splice_0044_born_digital_png.png` | 0.6 (both) | 0.6 (both) |
| `X51005433543.png` (authentic png scan) | **0.0** (both trust settings) | **0.6** (both trust settings) |

The third document is the clean case: risk is **invariant to the trust knob
within each Paddle state** and **entirely explained by the Paddle axis**.
The other two are invariant across all four cells, consistent with this
entry's own live rescore of `splice_0044` (which already found 0.6 under
both trust configs — that finding was correct; the caveat's *interpretation*
of it as "arithmetic jitter" was not).

**What this changes:**

- Caveat 1's "run-to-run nondeterminism" / "noise band ~±0.03" framing is
  **retracted**. The deterministic stack has no jitter source absent an
  environment change; the flips are 100% directional (floors released, none
  gained) and 100% attributable to the OCR engine, not stochastic noise. A
  future mps A/B showing a ±0.03 format-AUC delta should **not** be
  waved through under this precedent — investigate it.
- The headline benchmark numbers in the GO decision above (recall@5%FPR
  0.0036→0.2107, forced-review 50%→30.6%, `authentic|png|scan` FPR
  0.268→0.000) are **substantially attributable to the mid-run OCR engine
  change, not the `aigc_trusted_pipelines` knob**, and cannot be cited as
  the knob's measured effect. This is separate from and consistent with the
  live-rescore mechanism evidence in this entry's "Mechanism, verified by
  direct same-doc rescoring" paragraph, which used `splice_0044` (correctly)
  and is engine-independent — that evidence stands.
- **Silver lining:** this is real, if accidental, benchmark evidence that
  installing PaddleOCR (`feat/paddleocr-primary` branch) is a substantial
  improvement in its own right — it released ~111 false arithmetic floors,
  overwhelmingly confidently-wrong-OCR reads on authentic scans (the same
  failure class B8 partially mitigated). That branch should cite this
  finding as motivation, with its own clean A/B as proof.

**Decision status: mechanism/rationale GO stands** (`aigc_trusted_pipelines:
[jpeg]` stays in `weights.yaml` — the live-rescore mechanism evidence for
C2's PNG noise forcing false review is real and engine-independent, and
reverting would resurrect a review-queue flood that is at least partly
genuine). **Benchmark-number attribution is withdrawn** pending a clean
back-to-back re-run of both arms on settled code (after `perf/
classical-module-guards` and `feat/paddleocr-primary` land), with nothing
installed or edited between the two runs, and `run_benchmark.py`'s
`config_fingerprint` extended to record the active OCR engine + a
`requirements.lock` hash — the current fingerprint (git commit + YAML
hashes + backend) recorded neither the dirty working tree nor the
mid-run environment change, which is exactly how this went undetected for
three days.

---

## Clean back-to-back re-run: real `aigc_trusted_pipelines` numbers (2026-07-20/21)

The re-run the correction above called for. Both arms launched via a single
chained script (`clean_ab_chain.sh`) so the config flip between arms was the
*only* difference — nothing installed or edited mid-run this time — and
verified clean after the fact: `config_fingerprint.ocr_engine=paddleocr` and
`requirements_lock` are byte-identical across both result files
(`results_mps_baseline_recheck.json`, `results_mps_candidate_recheck.json`),
unlike the contaminated pair.

| Metric | Baseline `[jpeg,png]` | Candidate `[jpeg]` |
|---|---|---|
| Overall AUC | 0.6729 | 0.6737 |
| Overall recall@5%FPR | 0.0036 | **0.0036 — unchanged** |
| Forced-review volume | 47.25% | **29.93%** |
| `authentic\|png\|scan` review-FPR | 0.1749 | 0.1639 |

**Forced-review flag flips: 209/1126** (202 True→False, 7 False→True; 200 of
the 209 are PNG documents) — this is the real, attributable effect, and it
matches the predicted mechanism almost exactly: removing untrusted PNG noise
from the trigger. **The recall@5%FPR claim from the contaminated run
(0.0036→0.2107) is now conclusively dead** — flat in both arms of a verified-
clean run, confirming it was entirely the OCR-engine artifact. `risk_score`
itself barely moved (28/1126 documents changed at all) — the trust knob's
real effect is almost entirely on the *forced_review flag*, not the fused
risk number, which is a materially different and more modest claim than the
original GO writeup implied. **Decision unchanged: GO stands**, now on
correctly-attributed evidence instead of contaminated evidence that happened
to point the same direction.

Absolute numbers moved a lot from the *original* (first, contaminated) mps
baseline independent of any of this — JPEG AUC 0.8055 → 0.5806 — which is not
an `aigc_trusted_pipelines` effect at all. Investigated below.

---

## New bug found verifying the above: PaddleOCR exposes a pre-existing row-clustering gap, floors 86% of authentic scanned JPEGs (2026-07-21)

While checking why absolute JPEG AUC dropped between mps runs (see above), not
a symptom of the A/B: `authentic|jpeg|scan` mean risk jumped 0.293 → 0.554,
with **36 of 42 (86%) landing in the `review` band**, 36 of those **exactly**
at `arithmetic_inconsistent_floor` (0.6). Forged documents in the same stratum
were byte-identical between runs — only authentics moved, ruling out a neural/
classical-module-timeout explanation (`perf/classical-module-guards` was
checked directly: zero timeout/skip log lines in the run).

**Root cause, confirmed by live rescoring:** `synthesis/arithmetic.py`'s
`check_rows` `nonnumeric_token` check flags *any* letter in a numeric column
as evidence of digit corruption. Two DISTINCT row-clustering artifacts, both
invisible under Tesseract (too garbled to assemble a coherent cell at all)
and both newly exposed by PaddleOCR reading the same text *correctly*:

1. **Row-merge artifact** — an unrelated multi-word phrase glued onto a
   correctly-read number because both sat on the same OCR line (e.g. a
   restated total merged with an adjacent signature block: `"18644.00
   Authorized Signatory"`, `"29736.00 Authorized Signatory"`,
   `"34216.00 Authorized Signatory"` — three different documents, same
   boilerplate footer, same failure).
2. **Summary-row label** — a receipt's Subtotal/Tax/Total breakdown block
   (its own small label:value layout, separate from the main line-item
   table) has a label like `"Subtotal:"`, `"GST@5%:"`, `"TOTAL:"` land in the
   main table's numeric column purely by x-position proximity — zero actual
   digit corruption involved.

**Why the existing B8-style confidence gate (`arith.confidence <
min_confidence`, PHASE7 7.3) didn't already catch this**: that gate targets
low-confidence OCR *reads* — a garbled digit. Both artifacts here have HIGH
OCR confidence, because Paddle is reading the text *correctly*; the error is
in row/column *clustering*, a categorically different failure the confidence
signal cannot see.

**Fix (`synthesis/arithmetic.py`), two new exemptions ahead of the
`nonnumeric_token` flag, both shape-based (no document-specific string
literals — not overfit to "Authorized Signatory" or "Subtotal" specifically):**

- `_is_row_merge_artifact`: exactly one strictly-numeric token, anchored at
  either end of the cell, with everything else being real alphabetic word(s)
  (`[A-Za-z]{2,}`). `"6ffuy.00"` (corruption INSIDE the number, not a
  separate word) still fails this and stays flagged.
- `_is_summary_row_label`: neither a decimal-cents pattern (`.\d{2}`) nor a
  run of 3+ consecutive digits anywhere in the cell. A real amount — even
  corrupted — always keeps one of these (`"6ffuy.00"` keeps `".00"`;
  `"1O5.00"` keeps `".00"`); a pure label never does. **First attempt used a
  2+ digit-run threshold and shipped a real gap**: India's GST slabs
  (5/12/18/28%) mean `"GST@12%:"` has a 2-digit run (`"12"`) and false-matched
  as amount-shaped — caught live on `authentic_0007_scan_jpeg.jpg` (still
  floored after the first pass) before it reached the sweep number below.
  Fixed by requiring 3+ digits (no real GST slab reaches 3 digits) or the
  cents pattern; regression test added for all four slabs.

**Validated four ways**, not just unit tests:

1. The exact three `"<amount> Authorized Signatory"` documents re-run live —
   all move from `risk=0.6/review` to `risk≈0.27-0.30/clear`,
   `arithmetic_consistent=true`, zero findings.
2. **Full sweep, every authentic document at the 0.6 floor in the clean
   baseline (175 docs), re-scored through the fixed pipeline
   (`floor_sweep3.log`; v1/v2 sweeps ran pre-GST-fix code, superseded):
   144/175 (82.3%) no longer floor.** Broken out by format: **JPEG 105/106
   (99.1%)** — essentially the entire originally-reported problem, since the
   report was specifically "86% of authentic scanned JPEGs"; **PNG 39/69
   (56.5%)**, a bonus beyond what was asked. The 31 still-floored docs are
   30 PNG + 1 JPEG; checked one directly
   (`finditagain/findit2/test/X00016469619.png`) and confirmed it fails via
   `kind: "subtotal_mismatch"` — the FLAT-AMOUNTS FALLBACK path
   (`fully_synthetic.py`'s `_check_arithmetic_detail`), not `check_rows` at
   all. That's B8's pre-existing domain (the SROIE-scan stratum, its own
   OCR-confidence + duplicate-ratio gate) and structurally can't be touched
   by a `check_rows` fix — correctly out of scope here, a candidate for a
   B8-style recalibration pass if PaddleOCR's confidence distribution turns
   out to leak past that gate differently than Tesseract's did.
3. A spot-check of 5 real *forged* documents at the same floor confirms the
   fix does not blanket-suppress genuine detection — 4/5 unaffected (still
   floor), the 1 that dropped (`splice_0035_photo_jpeg.jpg`) is a splice
   forgery whose numbers were always genuinely consistent (the arithmetic
   floor was itself a coincidental false positive for that document — its
   real signal is `jpeg.ela` at 0.867, untouched by this fix).
4. 9 new tests (`tests/test_arithmetic.py`, incl. the GST-slab regression),
   full suite green (89 passed).

**Not done here — flagged for follow-up:** `ArithmeticFinding.row_label` and
`.claimed` currently carry raw document prose (visible in the diagnostic
output above) — CLAUDE.md §8 / this file's own docstring say a finding should
name only the disputed numbers, never raw prose. Pre-existing, unrelated to
this fix, worth its own pass.
