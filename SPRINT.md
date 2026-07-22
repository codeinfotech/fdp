# Sprint board — FDP to demo-ready with trained models (Jul 9 → Jul 30)

Two people, three weeks. **Aryan (M1 16 GB)** owns the FDP repo — integration,
calibration, locked-benchmark refereeing, demo. **Partner (RTX 4060, torch 2.6
+ CUDA)** owns training. Full plan: `~/.claude/plans/serialized-percolating-aho.md`
(local to Aryan's machine — this file is the shared, repo-tracked summary both
of us tick).

## Ground rules

- **FDP is the system.** Partner's `pdf_forgery` repo is the training factory;
  the only interface between the two repos is **checkpoints + preprocessing
  specs + val metrics**. No code merging.
- **Ownership split (avoids merge conflicts):** Aryan owns `src/fdp/`,
  `synthesis/*.yaml`, `eval_results/locked_benchmark/`. Partner owns the new
  top-level `training/` directory (deliverable-producing code only — his
  `pdf_forgery` repo stays his sandbox and is never merged here).
- **Checkpoints ship as GitHub Release assets** (tag `doctamper-v1`, etc.):
  `checkpoint.pth` + `spec.json` + `train_manifest.sha256` + `val_metrics.json`
  + `config`. Never committed to git.
- Read `training/CLAUDE.md` before touching anything under `training/` —
  it's the scoped contract (benchmark_guard check mandatory, DCT parity,
  kit eval script only, spec sidecar per checkpoint).

## Governance (non-negotiable)

1. Partner never trains/tunes on locked-benchmark hashes
   (`eval_results/locked_benchmark/manifest.json`). Aryan ships the sha256
   blocklist (`training/kit/blocklist.json`); every training manifest is
   checked against it before a run starts (`training/kit/check_blocklist.py`).
2. A model earns nonzero fusion weight **only if** a locked-benchmark A/B
   shows a stratum improvement with no recall@5%FPR regression.
3. All calibration fitting happens on the disjoint fit pool only
   (`fit_pool.json`) — already enforced by `fit_module_calibration.py`.

## Verified ground truth (corrects earlier assumption)

Partner's "TruFor" integration is the **stock CVPR-2023 checkpoint**
(byte-identical `trufor.pth.tar` already in this repo) behind an inference
wrapper — **no fine-tune exists yet**. All training is still ahead of us. His
wrapper also uses `sigmoid(det)` as its score; FDP's adapter deliberately
ignores `det` (near-uniform on documents — see `models/mps.py` TruFor adapter
comment) — flag this to him so his val numbers use the same scoring
convention as FDP's.

**DocTamper fine-tune is his first training task** (highest ROI per his
training plan: right tool, wrong data — the base checkpoint is undertrained
on our document distribution).

## Metric targets (locked-benchmark, referee = Aryan)

Baseline (`results_b3_determinism.json`, stub backend, HEAD of
`phase6-7-completion`): overall AUC 0.601, JPEG 0.827, PNG 0.383, overall
recall@5%FPR 0.0.

**Post-B8/B9 (2026-07-10, `results_after_b8_b9.json`):** overall AUC
**0.621**, JPEG AUC 0.825 (no regression), PNG AUC **0.447** (target "≥
~0.45" met), overall recall@5%FPR still 0.0 (unchanged — needs the DocTamper
work below, B8/B9 were never expected to move this one).

**Canonical reference anchor for all future work (2026-07-14,
`results_post_merge_baseline.json`):** measured on `phase6-7-completion`
post-merge (commit `2e71ef5`, PR #3's B8/B9 + disclosed B10 content landed).
Metrics fingerprint (`9e920f8d276c94ef`) is byte-identical to
`results_after_b8_b9.json` across all 21 strata — B10 adds only signature
validation, which fires exclusively on signed-PDF fixtures not present in
this corpus, so the numbers carry forward unchanged. **This file, not
`results_after_b8_b9.json`, is the baseline all C-tier/future work A/Bs
against going forward.**

| Metric | Target | Stretch | Current |
|---|---|---|---|
| PNG AUC | ≥ 0.60 | 0.70 | 0.484 (2026-07-15, `results_aigc_confidence_gate.json`; drifted up from 0.447 via inert B5/B6/B12/A3 merges, not a targeted fix) — DocTamper still needed |
| JPEG AUC | ≥ 0.82 (no regression) | — | 0.825 |
| Overall recall @ 5% benign-FPR | > 0.20 | — | 0.0 |
| Forced-review volume | ≤ ~25% | — | **2.13%** (2026-07-15, `results_aigc_confidence_gate.json`) — was 63.5%, a stub-noise artifact (`aigc_trigger` vs. stub SDiFL's score range), fixed via `aigc_trigger_conf`; see ROADMAP.md's "Forced-review volume" entry. Caveat: this is a stub-backend number — expect it to rise (intentionally) once `mps`/`forensichub` exercise the real `inpainting_unavailable_policy` path (~18% on `mps`). |

Known PNG-number decomposition, now **closed for B8/B9**: the arithmetic
floor on 61 authentics and the chunk_metadata provenance misfire together
accounted for +0.064 of the PNG AUC gap (matches the predicted +0.061) — see
`docs/audit/ROADMAP.md`'s B8/B9 RESULT sections for the full A/B and the one
disclosed residual (`text_edit|png|scan`, still above chance). Still open:
119 forged born-digital PNGs sitting at risk 0.0 with **no detector
firing** — the stratum a document-trained DocTamper should catch, and the
next lever toward the PNG AUC ≥ 0.60 target.

## Sync points

- **Jul 17** — checkpoint v1 (DocTamper fine-tune) delivered.
- **Jul 22** — go/no-go per model against governance rule 2.
- **Jul 25** — training freeze. No new checkpoints after this date.
- **Jul 27** — internal deadline.
- **Jul 28–30** — buffer.

## Day-21 deliverables (all four due Jul 30)

- [ ] Live demo (UI at port 8077: upload → poll → masks/rationale, on the M1,
      no GPU).
- [ ] Report with locked-benchmark numbers (baseline → final metric table,
      per-stratum, the B8/B9/DocTamper attribution story).
- [ ] Trained checkpoints + training writeup (data, configs, curves, val
      metrics).
- [ ] Metric targets table above, filled in with final numbers.

---

## Week 1 (Jul 9–15) — deterministic fixes + unblock training

### Aryan (M1)
- [x] B8 — OCR-confidence guard on the flat-amounts arithmetic fallback
      (spec below). **2026-07-10: shipped as a two-signal gate** (confidence
      < 0.50 AND duplicate-amounts ratio ≥ 0.30 — confidence alone was
      caught by a fit-pool A/B suppressing 38/45 genuine forgeries on
      `forged|png|born_digital`; see `docs/audit/ROADMAP.md`'s B8 RESULT).
      Locked-benchmark PNG AUC 0.383 → **0.447** (target was "≥ ~0.45").
- [x] B9 — corroboration-gate `chunk_metadata`'s Creation-Time-vs-tIME check
      (spec below). **2026-07-10: shipped** — see ROADMAP's B9 RESULT.
- [x] Training kit for partner (`training/kit/` — see `training/CLAUDE.md`):
      corpus generation pointers, sha256 blocklist + check script, fit-pool
      val split + `diagnose_models.py` protocol, checkpoint interface spec,
      the det-head note. Shipped as `kit-v1` GitHub Release + PR #2 (merged).
- [ ] Slack for B8/B9 fallout; start week-2 items early if time allows.

### Partner (4060)
- [ ] Stand up DocTamper training: base `dtd_doctamper.pth` (+
      `load_doctamper.py` + `DocTamperV1-TrainingSet.pk`), optionally warm on
      the public DocTamper 170k, then fine-tune on Aryan's corpus. 8 GB VRAM
      budget: 512×512 crops, AMP, grad accumulation.
- [ ] Keep the dice/focal seg head, **add a document-level BCE head** so the
      doc score isn't saturated at ~0.9 (current failure mode).
- [ ] Val on the fit-pool split only; report per-family + per-source AUC.

## Week 2 (Jul 16–22) — the train→integrate loop

### Partner
- [ ] DocTamper iterations — target real separation on FDP receipts,
      especially the born-digital PNG forged stratum. Checkpoint v1 by
      ~Jul 17, v2 by ~Jul 21.
- [ ] If converged early: diffusion-inpainting specialist (ResNet/
      EfficientNet-scale classifier on the synthetic inpaint set) — fills the
      stubbed-SDiFL gap, would convert `inpainting_unavailable_policy`
      forced-review hack (~18% volume) into a real detector.
- [ ] **New (2026-07-14, gated on DocTamper v1 not slipping): generate a
      diffusion-inpainted forgery set** (real SD-inpaint or similar, on the
      4060 where the multi-GB download is unconstrained) and ship it as a
      GitHub Release asset — images + masks + manifest + sha256, same shape
      as the checkpoint contract (`training/CLAUDE.md` §4) but **data, not a
      checkpoint**. Aryan's interim classifier trains first on B2's existing
      classical `inpaint` (cv2 TELEA) set; this real-diffusion set replaces
      that training data once delivered, without ever hosting a diffusion
      model on the M1. See `docs/audit/ROADMAP.md`'s C2 decision note.

### Aryan — per checkpoint received
- [x] Adapter parity check (preprocessing matches his spec exactly).
      **2026-07-15: done for doctamper-v1** — 6 mismatches found and fixed
      (tile/stride/blend/cap/RGB-mean/PNG-DCT-handling); see ROADMAP's
      "doctamper-v1 integration, part 1". Loop repeats per checkpoint — v2
      needs its own pass if his contract changed.
- [x] Fit-pool per-module AUC (`diagnose_models.py`).
      **2026-07-15: done for doctamper-v1 via `diagnose_doctamper_v1.py`** —
      JPEG AUC 0.077 (inverted), PNG AUC 0.585 (near-chance, flat masks) →
      **NO-GO**. See ROADMAP's "part 2" entry. Re-run against v2 when it lands.
- [ ] Calibration curve fit on fit pool (`fit_module_calibration.py
      --by-source`). Correctly skipped for v1 (failed its own gate before
      this step). **Prerequisite now unblocked (2026-07-16):**
      `collect_jpeg_fitpool.py` / `collect_png_fitpool.py` gained a
      `--backend`/`--resume`/`--flush-every` real-weights mode (previously
      hardcoded to `stub`) — the real-backend collector gap ROADMAP's part 2
      flagged as needed "before `fit_module_calibration.py` can consume real
      doctamper scores." Ready for v2.
- [ ] Re-derive `weights.yaml` entries (un-zero only what earned it).
- [x] **Locked-benchmark A/B** — the gate. Track the 119-doc dead stratum as
      its own number. **2026-07-20: first real-backend A/B run — GO on
      mechanism, benchmark numbers under correction.**
      `aigc_trusted_pipelines: [jpeg]` adopted (mechanism verified by
      same-doc rescoring, engine-independent). **But**: PaddleOCR was
      installed into the shared env mid-candidate-run (separate work-stream),
      and `content_extract.py` re-imports Paddle per call, so the candidate
      arm silently ran a mixed OCR engine. Per-document check across all 1126
      docs: every one of the 122 changed-risk documents is a hard-rule
      floor release (111 arithmetic, 7 co-location) — a signature the trust
      knob cannot cause — confirmed by a controlled Paddle-on/off ×
      trust-on/off experiment. **The headline numbers (recall@5%FPR
      0.0036→0.2107, forced-review 50.0%→30.6%) are substantially the OCR
      engine's effect, not the knob's, and are withdrawn pending a clean
      back-to-back re-run** once the perf/OCR branches land. The born-digital
      PNG dead stratum (70–84 docs) remains DocTamper v2's target either way.
      ~~mps run-to-run noise band~~ **retracted as a finding** — the flips
      were the OCR switch, not jitter. Full entry: ROADMAP 2026-07-20
      ("Correction"). **This A/B covers the C2 trust scoping only; DocTamper
      v2 gets its own A/B when it lands.**
- [ ] If the diffusion specialist lands: wire as the SDiFL replacement in the
      registry + rewire `forced_review.aigc_trigger` to a real signal.
      **2026-07-15: C2 interim classifier already wired as the SDiFL slot's
      real inference on mps** (`models/mps.py` `C2InpaintAdapter`) — JPEG AUC
      0.877, PNG AUC 0.464 (`eval_c2_inpaint_classifier.py`). **2026-07-16:**
      added `forced_review.aigc_trusted_pipelines` (default `[jpeg, png]`,
      byte-identical to before) so a PNG-noise score from a format-asymmetric
      SDiFL-slot model like C2 can be scoped to `[jpeg]` without polluting the
      `aigc_hit` forced-review trigger or `fully_synthetic`'s `aigc_score` with
      near-chance PNG noise. Un-zeroing an actual fusion weight still needs the
      locked-benchmark A/B above (governance rule 2) — not done here.

### Both — end-of-week-2 gate (Jul 22)
- [ ] Go/no-go per model against governance rule 2. Anything failing stays
      weight-0 and is formally dropped in the report.

## Week 3 (Jul 23–30) — freeze, calibrate, deliver

- [ ] Training freeze Jul 25 — no new checkpoints after.
- [ ] Aryan: final calibration + weights → full locked-benchmark run
      committed as the release snapshot → forced-review volume check →
      end-to-end demo hardening on real PDF/JPEG/PNG.
- [ ] Partner: training writeup (data, configs, curves, val metrics) — the
      report's methods section; then joins eval/report writing.
- [ ] Report: baseline→final metric table (v2_baseline vs release snapshot),
      per-stratum, the B8/B9/DocTamper attribution story.
- [ ] Jul 28–30 = buffer.

---

## B8/B9 spec (Week 1 item — approved)

**B8 — OCR-confidence guard on the flat-amounts arithmetic fallback**
(`check_rows`-first shape):
- `pipelines/common/content_extract.py`: add `amounts_confidence` to
  `ExtractedContent`; compute on OCR branch as min conf over numeric tokens
  from `ocr_words` (both `_ocr_paddle`/`_ocr_tesseract` carry `conf`); `None`
  on PDF-text path.
- `worker/tasks.py`: persist it in the `extracted_content` entry.
- `synthesis/fully_synthetic.py` flat-amounts `else` branch: when
  `arithmetic_consistent is False` and confidence <
  `config.arithmetic.min_confidence` → set `None` +
  `arithmetic_low_confidence=True` (mirrors rows path at lines 185-187;
  routes to review instead of the 0.6 floor).
- Measurement gate: dump computed confidence for the ~55 floored authentic
  SROIE PNGs first; if Tesseract is confidently wrong (conf ≥ 0.5), add the
  duplicate-amounts-ratio guard in the same branch (tuned on fit pool only).

**B9 — corroboration-gate chunk_metadata's Creation-Time-vs-tIME check**
(desensitize, keep weight 0.8):
- `pipelines/png/chunk_metadata.py:152-162`: keep the finding text, but only
  raise `sub_score` when structural chunk damage or the editor-Software match
  also fired. Standalone time-incoherence no longer scores 0.6.

**Tests:** low-conf OCR mismatch → indeterminate + low-confidence flag;
high-conf genuine mismatch → still floors. Time-incoherence alone → low
score; + structural damage → 0.6. Suites: `test_arithmetic_image_ocr.py`,
`test_arithmetic.py`, `test_synthesis.py`, `test_pipelines.py`.

**Acceptance:** the ~55/61 authentics unfloored; no forged stratum recall
drop; `png.chunk_metadata` module AUC ≥ 0.5 (re-run `diagnose_models.py`).

---

## Verification (whole sprint)

- Every change lands with a locked-benchmark A/B
  (`scripts/run_benchmark.py --label <step>`); fingerprints committed under
  `eval_results/locked_benchmark/`.
- Weekly snapshots: week1 (post-B8/B9), week2 (post-DocTamper), release
  (freeze).
- Final demo rehearsal: POST real .pdf/.jpeg/.png → poll → full envelope
  with masks in UI, on the M1, no GPU.
