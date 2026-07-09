# B3 — Conditional (source-aware) module calibration (2026-07-07)

Absorbs B7 (JPEG ghost) and is the convergence point for the PNG below-chance
Simpson's-paradox finding. This document records what shipped, the two concrete
cases, and — for the two that did not ship — the evidence that they are gated by
factors outside B3's mechanism.

## TL;DR

- **Shipped: the source-aware calibration ARCHITECTURE**, backward-compatible by
  construction (proven byte-identical to `results_v2_baseline.json`). Module
  calibration now keys on `{module × source_class}` with fallback to the global
  per-module curve; `source_class` is a runtime-derived class persisted per page.
- **Case 1 (JPEG ghost): documented finding, not shipped.** The split that fixes
  ghost (photo vs scan) is dramatic in the data but is NOT reproducible from any
  existing runtime signal, so it is out of the user-chosen "proxy on existing
  runtime signals" scope.
- **Case 2 (PNG below-chance): documented finding, not shipped.** The PNG
  inversion is driven by B8 (arithmetic hard-rule floor) and B9 (`chunk_metadata`
  provenance artifact). Neither is reachable by B3's calibration mechanism — the
  arithmetic floor is a hard rule, and `chunk_metadata` does not fire at all on
  the disjoint fit pool, so no honest source curve can be fitted for it.

## The blocker resolved first: `source_class` is not free

The ROADMAP B3 entry says "source_class already computed." On inspection the
scan/photo/born_digital/screenshot taxonomy the diagnosis uses is a **benchmark
manifest GROUND-TRUTH label**, not a runtime signal. `run_benchmark.py` uses it
only to *group metrics after scoring* (`record()`); the pipeline is POSTed raw
bytes and never sees it. At the calibration-lookup point
(`synthesis/__init__.py` → `apply_module_calibration`), no scan/photo class is in
scope.

Surfaced to the user (2026-07-07). Decision: **proxy on existing runtime
signals** — key calibration on a class we CAN derive from the bytes at pipeline
time, computed by the SAME helper at fit time (collectors) and inference
(worker) so there is no train/serve skew:

- PNG → `png_no_sensor` | `png_sensor` via `is_no_sensor_class` (png/sensor_guard).
- JPEG → `jpeg_editor` | `jpeg_camera` via the luma qtable encoder class
  (qtable_fingerprints.classify_source via build_compression_context).

`src/fdp/pipelines/common/source_class.py::source_class_for(data, fmt)`.

## What shipped (the architecture)

Additive by construction — with zero source curves defined, behaviour is
byte-identical to pre-B3:

- `synthesis/module_calibration.py::apply_module_calibration` — new
  `source_curves` + `page_source_class` args; per module, look up
  `source_curves[source_class][module]` first, else the global curve, else
  identity.
- `synthesis/weights.py` — loads `source_curves:` from `module_calibration.yaml`
  into `FusionConfig.source_module_calibration`.
- `synthesis/__init__.py` — builds `page_source_class` from `job.aigc_signals`
  (page_index → source_class) and passes it to `_calibrate_modules`.
- `worker/tasks.py::_run_image_page` — persists `source_class` per page into
  `aigc_signals` (the plumb point that already reaches synthesis).
- `scripts/fit_module_calibration.py --by-source [--modules ...]` — fits
  per-`{source_class, module}` curves, emits a `source_curves:` block.
- `scripts/collect_png_fitpool.py`, extended `collect_jpeg_fitpool.py` — record
  the runtime `source_class` per fit-pool doc.
- Tests: `tests/test_source_calibration.py` (additivity, precedence, fallback).

**Additivity proof:** full locked benchmark (1126 docs) with zero source curves
reproduces `results_v2_baseline.json`'s `metrics_fingerprint` = `34b820140e91e325`
**exactly** (`results_b3_additivity_full.json`). JPEG AUC 0.8272, PNG AUC 0.3834
— both unchanged. Since the baseline was produced at a different commit, this is
simultaneously an additivity proof (the plumbing changed nothing) and a
determinism proof (byte-identical metrics across independent runs).

## Case 1 — JPEG ghost: the split is real, but not runtime-derivable

The ghost signal IS source-conditioned, and dramatically so. On the disjoint
677-doc JPEG fit pool, per manifest source:

| module | pooled AUC | photo AUC | scan AUC |
|---|---|---|---|
| `jpeg.jpeg_ghost` | 0.35 | **0.82** | **0.059** |
| `jpeg.ela` | 0.49 | **0.84** | **0.019** |
| `jpeg.nadq` | 0.58 | 0.37 | 0.71 |

On photos ghost fires on forgeries (AUC 0.82); on scans ghost fires on benign
re-saves → authentic (AUC 0.059, below chance). Pooling inverts it (0.35). A
source-conditioned `jpeg.jpeg_ghost@{photo,scan}` key WOULD recover the photo
discrimination without any negative head coefficient — exactly B3's thesis.

**But the photo/scan split is not reproducible from any existing runtime signal
on this corpus:**

| candidate runtime signal | photo | scan | born_digital |
|---|---|---|---|
| qtable class (editor/camera) | all `standard_ijg` | all `standard_ijg` | all `standard_ijg` |
| EXIF camera tags present | 0/40 | 0/40 | 0/40 |
| compression class | all `single` | all `single` | all `single` |
| est. JPEG quality (mean) | 81 | 76 | 92 |

The qtable proxy collapses every JPEG to one class (`jpeg_camera`) — the
synthetic generators and the source JPEGs all carry standard IJG tables. EXIF is
fully stripped. Compression reads single everywhere. Quality is a weak,
overlapping gradient. **No existing runtime signal separates photo from scan**,
so the source split that fixes ghost cannot be keyed at inference within the
"proxy on existing runtime signals" scope. Reproducing it needs a runtime
photo/scan classifier (declined Option 2) or the manifest oracle (declined
Option 3).

**Disposition:** the corrected `jpeg.jpeg_ghost`/`jpeg.bag` curves from
`b7_corrected_curve_attempt.patch` are NOT landed — B7 already proved they
regress standalone (JPEG AUC 0.827→0.694, authentic `jpeg|scan` FPR 7%→100%), and
there is no runtime source split here to rescue them. They remain parked in the
patch. No revert needed (never landed). The committed JPEG fusion head is
**untouched** — the `jpeg.jpeg_ghost = −1.27` coefficient stays, because B7's
non-negative refit + curve fix only ships together with a source split that isn't
runtime-available here; the negative coefficient remains the least-bad option, as
B7 concluded. (The B7 patch's sign-invariant tests + non-negative head are part
of that parked change and are not applied.) The additivity run confirms JPEG AUC
is unchanged at 0.8272. If a runtime photo/scan classifier is ever built
(C-tier), this becomes shippable immediately via the B3 key.

## Case 2 — PNG below-chance: gated by B8 and B9, not by calibration pooling

The PNG axis is clean and already plumbed (`is_no_sensor_class`), and it
correlates strongly with the diagnosed confound: born_digital→100% no_sensor,
photo→84% sensor. So unlike Case 1, the source key IS available. The problem is
that there is no calibratable per-source module relationship to key on.

Per-module AUC on the disjoint PNG fit pool (335 docs), by runtime source_class:

| module | pooled | png_no_sensor | png_sensor | notes |
|---|---|---|---|---|
| `png.chunk_metadata` | 0.500 | 0.500 (all-zero) | 0.500 (all-zero) | **never fires on fit pool** |
| `png.noise_residual` | 0.272 | 0.408 | 0.558 | already base-rate-capped by B4 |

The two modules that drive the benchmark's PNG inversion:

1. **`png.chunk_metadata`** (weight 0.8, benchmark AUC 0.398) is **all-zero on
   the fit pool** — meanF = meanA = 0, no nonzero values, in either source class.
   Its benchmark misfire is the B9 provenance artifact (tIME preserved from the
   2019 SROIE original vs a 2022 "Creation Time" stamped by the repackaging
   tool), which by construction cannot appear in the disjoint fit pool. **No
   honest source curve can be fitted for it** — fitting on all-zeros yields the
   identity. Its fix is B9 (desensitize the heuristic / re-check the weight),
   explicitly out of B3 scope.

2. **The arithmetic hard-rule floor** (B8) floors ~55 authentic OCR'd receipt
   scans to risk 0.6. It is a HARD RULE, not a scored module — B3's calibration
   mechanism cannot touch it. Out of scope (B8).

3. `png.noise_residual` (weight 0.4) was already de-inflated to a base-rate curve
   (cap 0.207) by B4, so its calibrated contribution is ~equal on both classes
   and does not drive the inversion. Source-conditioning it would risk undoing
   B4's deliberate copy-move/splice-specialist decision for marginal gain
   (weakly discriminating per source: 0.408 / 0.558) — left untouched.

4. The forged born_digital docs that sit at exactly 0.0 (117 of 161 per the
   diagnosis) have NO firing detector — a DETECTION gap, not a calibration one.
   B3 cannot create signal where none exists.

**Quantification of the B8/B9 residual (locked benchmark, 252F/333A PNG):**

- Pooled PNG AUC **0.3834**; per-source (forged vs same-source authentic):
  born_digital 0.565, scan 0.528, photo 0.485 — at/above chance everywhere. The
  pooled number is a Simpson's paradox of cross-source composition.
- **B8 (arithmetic floor):** floors **61 authentic PNGs to exactly 0.6** (55
  scans + 6 born_digital). Excluding those from the pool lifts PNG AUC
  **0.3834 → 0.444** (+0.061). This is the single largest recoverable chunk, and
  it is a HARD RULE — uncalibratable by B3.
- **Detection gap:** **119 forged PNGs sit at exactly 0.0** (117 born_digital, 2
  scan) — no detector fires at all. No calibration can lift a document with zero
  firing signal; this is C-tier detector work, not B3.
- **B9 (`chunk_metadata`):** elevates the *non-floored* authentic scans (authentic
  scan mean risk 0.252 vs photo 0.020 / screenshot 0.022) via the tIME-vs-
  CreationTime artifact. Not fittable from the fit pool (all-zero there).

So the ~0.12 gap from 0.383 to the ~0.5 target decomposes as: ≈0.06 B8
(arithmetic floor, hard rule), the rest B9 (`chunk_metadata`, fit-pool-absent) +
the born_digital detection gap (missing signal). **Zero of it is a
source-conditioned calibration lever B3 can pull.**

**Disposition:** B3's calibration mechanism has no honest fit-pool lever for the
PNG inversion. The residual is fully attributable to B8 (arithmetic floor, hard
rule) and B9 (`chunk_metadata` provenance artifact, absent from the fit pool).
Both are their own named ROADMAP items. Recommend Case 2 be resolved by B8 + B9,
not by B3.

## Net

B3's durable deliverable is the source-aware calibration ARCHITECTURE (proven
additive, ready for any future source-conditioned curve). Both concrete cases it
was meant to fix turned out to be gated by factors outside a source-conditioned
*calibration* — Case 1 by the absence of a runtime photo/scan signal, Case 2 by a
hard rule (B8) and a fit-pool-absent artifact (B9). Reported as findings with
evidence per the B3 brief's explicit allowance.
