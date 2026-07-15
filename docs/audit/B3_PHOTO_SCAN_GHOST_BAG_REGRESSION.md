# B3 Case-1 unblocked, then re-parked — ghost/bag source curves regress (2026-07-15)

Follow-up to `B3_SOURCE_AWARE_CALIBRATION.md`'s Case 1. The blocker recorded there
("no runtime signal reproduces the photo/scan split") is now resolved by
`pipelines/common/photo_scan_source.py` (radial-vignetting classifier, 96.98%
fit-pool accuracy vs the manifest oracle — see its module docstring). Landing
the source-conditioned `jpeg.jpeg_ghost`/`jpeg.bag` curves on top of it was
tried and **regresses the locked benchmark with the same signature as the two
prior B7 attempts.** Reverted; the classifier itself ships, the curves stay
parked.

## What was tried

1. Regenerated the JPEG fit pool (677 docs) with the real runtime classifier
   (`eval_results/fitpool_jpeg_modules_photoscan.json`), confirming the split
   survives real (imperfect) labels, not just the manifest oracle:
   `jpeg.jpeg_ghost` photo AUC 0.795 / scan AUC 0.075 (oracle: 0.82 / 0.059).
2. Fit source-conditioned curves for `jpeg.jpeg_ghost` and `jpeg.bag` only
   (`fit_module_calibration.py --by-source --modules jpeg.jpeg_ghost
   jpeg.bag`). Photo-class curves came out genuinely discriminating
   (P(low)=0.03, P(high)=0.80 for ghost). Scan-class `jpeg.jpeg_ghost`
   correctly degraded to a **flat base-rate curve** (0.745 at every raw
   value) — exactly the safe, non-discriminating output B3's architecture
   predicts for a population where the raw signal runs the wrong direction.
3. Refit the fusion head (`fit_fusion_head.py --by-source`) on the
   source-curve-calibrated inputs. The refit head **dropped
   `jpeg.jpeg_ghost` entirely** and pushed `jpeg.ela` 2.006 → 4.140 and
   `jpeg.nadq` 0.725 → 3.055 to compensate.

## Result — locked benchmark (`results_photo_scan_source.json`, reverted after this run)

| Metric | Baseline (`results_post_merge_baseline.json`) | This attempt |
|---|---|---|
| JPEG AUC | 0.8253 | **0.7106** |
| JPEG TPR@5%FPR | 0.3117 | 0.0552 |
| authentic `jpeg\|scan` FPR (review band) | 7.1% | **100%** |
| authentic `jpeg\|born_digital` FPR | 9.1% | **97.0%** |
| authentic `jpeg\|photo` FPR | 17.7% | 49.4% |
| PNG AUC | 0.4473 | 0.4839 (untouched by this change; noise, not signal) |

This is the **same failure signature** as
`B7_CORRECTED_CURVE_ATTEMPT_FINDINGS.md`'s reverted attempt (JPEG AUC
0.827→0.694, authentic `jpeg|scan` FPR 7.1%→100%), down to the ELA
coefficient landing at nearly the same value (4.23 there, 4.14 here).

## Root cause (hypothesis, consistent with the B7 finding, not independently re-isolated here)

Removing `jpeg.jpeg_ghost`'s contribution — whether by a negative head
coefficient (B7) or by flattening its scan-class curve to neutral and
dropping it from the head (this attempt) — leaves a hole the non-negative
head fills by leaning harder on `jpeg.ela`. `jpeg.ela` was deliberately left
un-source-conditioned (`B3_SOURCE_AWARE_CALIBRATION.md`'s "ELA sub-decision":
a monotone recalibration of one head input is normally absorbed by the
head's coefficient, so it looked safe to skip). That assumption breaks once
the head's weight distribution shifts this much: `jpeg.ela` is
non-discriminative pooled (fit-pool AUC 0.49) and actively fires on authentic
`jpeg|scan`/`jpeg|born_digital` documents (B3's table: ELA photo AUC 0.84 /
scan AUC 0.019), so a 2x higher ELA coefficient reproduces the exact
authentic-scan FPR blowup ghost's negative coefficient used to prevent.

**Implication for any future attempt:** `jpeg.ela` likely needs its own
source-conditioned curve landed *together with* ghost/bag, not left as a
global curve — the three modules are coupled through the head's
non-negativity constraint, and fixing one while leaving the other global
just relocates the same failure mode. Untested here; flagged for whoever
picks this back up.

## Disposition

- **Reverted** — `src/fdp/synthesis/module_calibration.yaml` and
  `src/fdp/synthesis/fusion_head.yaml` restored to their committed state.
  Preserved as `docs/audit/b3_ghost_bag_source_curves_regression.patch` for
  whoever attempts the ELA-inclusive version.
- **Shipped**: `pipelines/common/photo_scan_source.py` +
  `source_class.py`'s axis swap (`jpeg_editor`/`jpeg_camera` →
  `jpeg_photo`/`jpeg_scan`). This is a pure no-op with `source_curves:` empty
  — `page_source_class` has exactly one consumer
  (`module_calibration.py::apply_module_calibration`'s `source_curves`
  lookup), so a real classifier feeding an empty curve table changes nothing
  at runtime. The corrected, real photo/scan axis is now in place and ready
  for the next attempt to key off; it just doesn't calibrate anything yet.
- The old qtable-based axis (`jpeg_editor`/`jpeg_camera`,
  zero variance on this corpus) is retired in favor of the vignetting axis,
  since nothing else in the codebase keys on the specific source_class string
  value (confirmed by inspection — the only consumer is the calibration
  lookup above).
