# FDP Sprint Report — Document Forgery Detection Pipeline (Jul 9 → Jul 30, 2026)

> **STATUS: DRAFT, reconciled through 2026-07-20.** §6 (mps A/B) already
> reflects the 2026-07-20 correction (benchmark-number attribution withdrawn,
> mechanism GO stands); §7 now carries the demo rehearsal record. Sections
> still marked `TBD(...)` are genuinely pending — the release snapshot, the
> clean C2 A/B re-run, and DocTamper v2 — and get filled once those land.
> Every number in this report is reproducible from a committed
> `eval_results/locked_benchmark/results_*.json` snapshot; each table cites
> its source file and `metrics_fingerprint`.

Two people, three weeks: Aryan (M1 16 GB — integration, calibration,
locked-benchmark refereeing, demo) and partner (RTX 4060 — model training).
Full sprint plan: `SPRINT.md`. Audit trail for every change:
`docs/audit/ROADMAP.md`.

---

## 1. Methodology & governance

**The locked benchmark.** All headline numbers come from a frozen 1126-doc
manifest (`eval_results/locked_benchmark/manifest.json`: 541 JPEG / 585 PNG;
21 populated (family, format, source) strata) scored end-to-end through the
full pipeline by `scripts/run_benchmark.py`. Every run records a config
fingerprint (git commit + sha256 of weights/calibration/fusion-head YAMLs +
backend) and a metrics fingerprint, committed under
`eval_results/locked_benchmark/`.

**Never fit on the benchmark.** Three rules were enforced mechanically, not
by convention:

1. The training partner never trains/tunes on locked-benchmark hashes — every
   training manifest is checked against a sha256 blocklist
   (`training/kit/check_blocklist.py`) before a run starts.
2. A model earns nonzero fusion weight **only if** a locked-benchmark A/B
   shows a stratum improvement with no recall@5%FPR regression (governance
   rule 2). Anything failing stays weight-0 and is formally dropped here.
3. All calibration fitting happens on a disjoint fit pool (`fit_pool.json`,
   677 JPEG / 335 PNG), verified disjoint at fit time by
   `scripts/benchmark_guard.py::assert_fit_pool_disjoint()`. The same rule was
   applied to FDP's own in-repo training (the C2 classifier, §5) as to the
   partner's checkpoints.

**Scoring conventions.** Raw model scores are treated as ranking signals, not
probabilities (DocForge-Bench calibration gap); fusion is calibrated
rule-based with hard floors/ceilings (`ARCHITECTURE.md` §10.4). Per-stratum
AUC is computed against same-format authentics. Recall\@5%FPR uses the pooled
benign-FPR threshold.

## 2. Headline metric trajectory

Backend: `stub` for all rows (deterministic; the neural adapters contribute
no real signal in these snapshots — the deterministic/classical modules and
fusion stack are what moved). Real-backend (`mps`) baseline: §6.

| Snapshot | Date | Overall AUC | JPEG AUC | PNG AUC | Recall@5%FPR (overall) | Forced-review vol | Source file (fingerprint) |
|---|---|---|---|---|---|---|---|
| Sprint baseline | 2026-07-09 | 0.601 | 0.827 | 0.383 | 0.0 | 63.2% | `results_b3_determinism.json` (`34b820…`) |
| After B8/B9 | 2026-07-10 | 0.621 | 0.825 | 0.447 | 0.0 | 63.5% | `results_after_b8_b9.json` (`9e920f…`) |
| Post-merge canonical | 2026-07-14 | 0.621 | 0.825 | 0.447 | 0.0 | 63.5% | `results_post_merge_baseline.json` (`9e920f…`, byte-identical strata) |
| AIGC confidence gate | 2026-07-15 | 0.635 | 0.825 | 0.484 | 0.0 | **2.13%** | `results_aigc_confidence_gate.json` (`1ec120…`) |
| **Release snapshot** | TBD(freeze) | TBD | TBD | TBD | TBD | TBD | TBD(`results_release.json`) |

Against the SPRINT.md targets:

| Metric | Target | Stretch | Current (2026-07-16) | Final |
|---|---|---|---|---|
| PNG AUC | ≥ 0.60 | 0.70 | 0.484 | TBD(freeze) |
| JPEG AUC | ≥ 0.82 (no regression) | — | 0.825 ✓ | TBD(freeze) |
| Overall recall @ 5% benign-FPR | > 0.20 | — | 0.0 (but JPEG-only: 0.31 — see §3.3) | TBD(freeze) |
| Forced-review volume | ≤ ~25% | — | 2.13% ✓ (stub-backend; expect ~18% on `mps` via `inpainting_unavailable_policy`) | TBD(freeze) |

## 3. Attribution — what moved each number

### 3.1 PNG AUC 0.383 → 0.484 (+0.101)

- **B8 (+0.064 jointly with B9, predicted +0.061):** OCR-confidence guard on
  the flat-amounts arithmetic fallback. ~55 of 61 authentic PNGs (SROIE scans)
  were being floored to risk 0.6 by a confidently-wrong Tesseract read of
  their totals. Shipped as a two-signal gate (OCR confidence < 0.50 AND
  duplicate-amounts ratio ≥ 0.30) after a fit-pool A/B showed confidence
  alone suppressed 38/45 genuine forgeries on `forged|png|born_digital`.
  Full A/B: ROADMAP.md B8 RESULT.
- **B9 (same joint A/B):** corroboration-gated `chunk_metadata`'s
  Creation-Time-vs-tIME check — standalone time-incoherence no longer scores
  0.6 (it fired on legitimately-edited authentics); it now requires
  structural chunk damage or an editor-Software match.
- **Remaining +0.037 (0.447 → 0.484):** drift from inert-elsewhere merges
  (B5/B6/B12/A3), not a targeted fix.
- TBD(DocTamper v2): the deliberate lever for the remaining gap to 0.60 —
  see §4.

### 3.2 Forced-review volume 63.5% → 2.13%

A stub-noise artifact, not a modeling win, and worth reporting honestly as
such: the stub SDiFL's placeholder score is uniform in [0.30, 0.85], and the
`aigc_trigger=0.50` forced-review rule fires on ~64% of documents by
uniform-draw math alone. Fixed by gating the trigger on the detector's
confidence (`aigc_trigger_conf=0.40`, above the stub's 0.35 ceiling) so only
a real model's detection routes to review. On the `mps` backend the
`inpainting_unavailable_policy=no_sensor_class` coverage rule intentionally
routes ~18% (screenshots + born-digital renders, where AI inpainting is most
plausible and pixel forensics weakest).

### 3.3 The recall@5%FPR = 0.0 decomposition

Overall recall\@5%FPR is 0.0 while JPEG-only recall\@5%FPR is 0.31: the pooled
benign-FPR threshold is dominated by PNG — authentic PNGs score high enough
(and forged PNGs low enough) that the pooled 5%-FPR threshold sits above
every forgery's score. The single biggest cause is the **dead stratum**:
forged born-digital PNGs where no detector fires at all — 119 docs at
risk 0.0 at sprint start, 70 as of `results_aigc_confidence_gate.json`.
This is exactly the stratum a document-trained DocTamper should catch (§4).

TBD(freeze): final decomposition + whether the >0.20 target was met, and by
which change.

## 4. DocTamper fine-tune (partner) — the v1 NO-GO and TBD(v2)

**v1 (delivered 2026-07-15, two days early): NO-GO.** Full record: ROADMAP.md
"doctamper-v1 integration" parts 1–2.

- **Adapter parity first:** six preprocessing mismatches between FDP's
  adapter and the disclosed `spec.json` contract were found and fixed before
  any evaluation (tile 256→512, stride 128→384, max-pool→gaussian-blend
  stitching, long-edge cap removed, RGB mean corrected, PNG synthetic-DCT
  handling added). The checkpoint itself strict-loaded with zero
  missing/unexpected keys.
- **Fit-pool diagnostic (20 forged `text_edit` + 20 authentic per format):**
  JPEG AUC **0.077** — actively inverted; every forgery scored ~0.0000 while
  benign `resave_q90` recompressions scored ~1.0 (his val metrics disclose
  zero JPEG coverage). PNG AUC **0.585** — near-chance, with flat masks (no
  spatial localization on either class), consistent with the disclosed
  1-epoch/500-step config.
- **Decision:** weight stays 0 per governance rule 2; the full multi-hour
  locked-benchmark A/B was not spent confirming an unambiguous fit-pool
  result. Feedback relayed for v2 (JPEG in the train/val loop; longer
  schedule for localized seg activations; the `resave_q90` false-positive
  mode).

**v2:** TBD(v2 delivery ~Jul 21) — parity re-check, fit-pool diagnostic,
and (if passed) calibration fit + locked-benchmark A/B with the
`text_edit|png|born_digital` dead stratum tracked as its own number.

## 5. C2 interim diffusion-inpainting classifier (in-repo)

A lean (~1.1M param) CNN trained in-repo on the classical-inpaint proxy set
(fit-pool only, disjointness enforced): fit-pool val AUC 0.815;
locked-benchmark (single-classifier scoring, first-and-only touch) JPEG AUC
**0.877**, PNG AUC **0.464**. Wired as the SDiFL logical-model slot on the
`mps` backend, **weight-0** pending the governance-rule-2 A/B (§6).

Because its signal is format-asymmetric, `forced_review.aigc_trusted_pipelines`
(added 2026-07-16) scopes which pipelines' AIGC signals are trusted for the
fully-synthetic score and the forced-review trigger — so the real JPEG signal
can be used without PNG noise causing false forced-reviews. Known limitation:
trained on classical (TELEA) inpainting, not real diffusion output; the
partner's diffusion-generated dataset (TBD, data-only GitHub Release) replaces
the training corpus without code changes.

## 6. Real-backend (`mps`) evaluation

First full-corpus runs with the five real CNN/ViT checkpoints (CAT-Net,
TruFor, ManTraNet, IML-ViT, DocTamper) + the C2 classifier active on
Apple-Silicon CPU (2026-07-16/17; ~8h and ~31h wall-clock respectively).
These are the comparison arms for all real-model weight decisions —
stub-backend snapshots would confound backend with weight change.

| Metric | mps baseline (`fe1813a2…`) | mps candidate `[jpeg]` (`061a006f…`) |
|---|---|---|
| Overall AUC | 0.629 | 0.639 |
| JPEG / PNG AUC | 0.806 / 0.484 | 0.797 / 0.459 |
| Overall recall@5%FPR | 0.004 | **0.211** |
| Forced-review volume | 50.0% | **30.6%** |
| `authentic\|png\|scan` review-FPR | 0.268 | **0.000** |
| Pixel-F1 (n=525 GT-masked) | 0.072 | 0.072 |

**A/B verdict (2026-07-20): GO on mechanism, benchmark numbers under
correction.** `aigc_trusted_pipelines: [jpeg]` is adopted — C2's near-chance
PNG scores (AUC 0.464) were crossing the AIGC trigger with real-model
confidence, flooding the review queue with clean PNGs and driving false
fully-synthetic verdicts; verified by rescoring one document under both
config values, a result that is engine-independent and stands.

**However, the table above cannot be attributed to the knob.** PaddleOCR
was installed into the shared environment while the candidate run was still
executing (a separate work-stream, same machine); `content_extract.py`
re-attempts its Paddle import on every call, so the long-running candidate
silently switched OCR engines mid-run. Per-document forensics across all
1126 docs: every one of the 122 documents that changed risk between the two
arms (36 JPEG + 86 PNG) is a hard-rule arithmetic/co-location floor
release — a signature the knob cannot produce — confirmed by a controlled
experiment toggling Paddle on/off independently of the trust setting. The
table's numbers (recall@5%FPR 0.004→0.211, forced-review 50%→30.6%) are
therefore substantially the OCR engine's effect, not the knob's, and are
withdrawn pending a clean re-run on settled code. Full record and the
retraction of the "noise band" framing below: ROADMAP 2026-07-20
("Correction" entry).

Silver lining: this is real accidental evidence that the PaddleOCR switch
itself (§ below) is a substantial improvement — it released ~111 false
arithmetic floors, overwhelmingly wrong reads on authentic scans.

One finding, corrected, to carry into any future mps comparison:

- ~~Run-to-run noise band~~ **retracted** — the 36 JPEG floor flips were the
  OCR engine switching mid-run, not stochastic jitter; the deterministic
  stack has no jitter source absent an environment change. A future ±0.03
  format-AUC delta should be investigated, not waved through as noise.
- **Pixel-F1 0.072** on 525 GT-masked forgeries: the DocForge-Bench
  "high AUC, near-zero pixel localization" gap reproduced on our corpus —
  grounds for the §1 rule that masks are evidence pointers, not proof.

Known caveat (found 2026-07-16, fix on branch `fix/doctamper-png-dct-routing`):
DocTamper's PNG synthetic-DCT path is dead code on the production pipeline
entry point (static `reads_compression_history` routing) — production and
diagnostic paths did not exercise the same code. Does not affect any number
above (DocTamper weight-0 throughout); must land before a v2 A/B.

## 7. Deliverables checklist (due Jul 30)

- [x] Live demo — UI at port 8077, upload → poll → masks/rationale on the
      M1, no GPU. **Rehearsed 2026-07-20** (stub backend, self-contained
      `FDP_CELERY_EAGER=true FDP_STORE_BACKEND=memory FDP_BLOB_BACKEND=local`
      run, no Docker/Postgres/MinIO needed): POSTed one real file per format —
      `tests/fixtures/sample.pdf`, `tampered.jpg`, `suspicious.png` — through
      `/v1/documents` → polled `/v1/documents/{id}` to a terminal status for
      all three (`completed`/`completed`/`needs_review`). Every §5 tag
      populated (`REVISION_CHAIN`/`METADATA_FLAG`/`SIGNATURE_FLAG` for the
      PDF; `PIXEL_MASK`/`METADATA_FLAG`/`MASK_RATIONALE` for the JPEG and
      PNG), zero module errors across all three, `audit_ref` present on each.
      Verified mask retrieval end-to-end: pulled the overlay manifest
      (`GET /overlay`) and fetched one mask artifact by its overlay id
      (`GET /evidence/{overlay_id}` → 200; the tag name alone, e.g.
      `PIXEL_MASK`, is not a valid overlay id — that 404s by design since a
      page can carry several masks under one tag). `GET /` (the UI page)
      returns 200. **Known pre-existing gap, not a regression:** `/readyz`
      returns 503 on this bare-metal config because it unconditionally probes
      redis/postgres/minio regardless of `FDP_STORE_BACKEND=memory` /
      `FDP_BLOB_BACKEND=local` — already fixed on the unmerged branch
      `fix/readyz-respect-backends` (commit `f3a26b4`, gates each check on
      the configured backend); `/healthz` and the full document flow are
      unaffected. Land that branch before the release snapshot so `/readyz`
      is green for the actual demo.
- [ ] This report with final numbers. TBD(freeze).
- [ ] Trained checkpoints + training writeup (partner's methods section).
      TBD(partner).
- [ ] Final metric targets table (§2). TBD(freeze).

## Appendix A — snapshot index

| File | What it pins |
|---|---|
| `results_b3_determinism.json` | Sprint baseline (stub, `phase6-7-completion` HEAD) |
| `results_after_b8_b9.json` | B8+B9 landed |
| `results_post_merge_baseline.json` | Canonical post-merge anchor (byte-identical strata to B8/B9) |
| `results_aigc_confidence_gate.json` | Forced-review fix + inert-merge drift |
| `results_c2_inpaint_classifier.json` | C2 classifier-only locked-benchmark check |
| `eval_results/doctamper_v1_fitpool_diagnostic.json` | doctamper-v1 NO-GO evidence (fit-pool) |
| `results_mps_baseline.json` | TBD(in flight) — real-backend baseline |
| `results_release.json` | TBD(freeze) — the release snapshot |
