# B7 (joint ghost/bag curve + non-negative head refit) — attempt, reverted 2026-07-07

**Status: reverted, not shipped.** This document preserves the diagnosis and
full locked-benchmark evidence from the B7 attempt — the *joint* fix the prior
A5/Item-2 session prescribed (rebuild the degenerate `jpeg.jpeg_ghost` /
`jpeg.bag` calibration curves AND refit the fusion head non-negativity-
constrained, validated as one unit). The attempted diff is preserved verbatim
at `docs/audit/b7_corrected_curve_attempt.patch`. It was **not committed to the
working tree** because it reproduces the same regression the head-only attempts
did — proving the defect is not fixable by the curve+head fix in isolation, and
that the residual discrimination must move to **B3 source-aware calibration**.

## What was done (the joint fix B7 prescribed)

1. **Rebuilt the two degenerate curves** (`module_calibration.yaml`). The prior
   curves were duplicate-`x=0` hair-trigger steps
   (`jpeg.bag: [[0,0]×4,[0,0.789],[1,0.789]]`,
   `jpeg.jpeg_ghost: [[0,0]×3,[0,0.652],[1,0.652]]`) that snapped any raw score
   above exactly 0.0 to the 0.65/0.79 plateau. The fitting script reproduces
   this degeneracy even on the 677-doc v2 fit pool, because these detectors'
   raw output is zero-inflated (32–63% exactly 0; nonzero mass ≤0.06) so
   quantile bins collapse to duplicate `x≈0`. Rebuilt by hand as genuine
   interpolated ramps with a real near-zero abstention region and no
   duplicate-x (ghost → ≤0.05 across its whole populated range; bag → gentle
   rise capped 0.25). **This part is a correct bug fix** — verified: raw 0.008
   now calibrates to ghost 0.005 / bag 0.020 instead of 0.652 / 0.789.
2. **Refit the fusion head** non-negativity-constrained (scipy L-BFGS-B, bounds
   [0,∞) on detector coefficients, free intercept — added as
   `fit_fusion_head.py --non-negative`) on the disjoint fit pool, benchmark_guard
   enforced, against the corrected curves.
3. Added a load-time non-negativity clamp backstop in `weights.py`, extracted
   `fusion.learned_head_soft`, and 4 sign-invariant regression tests
   (`tests/test_fusion_head_sign.py`).

## The decisive diagnosis (this is the finding that closes B7-in-isolation)

The negative `jpeg_ghost` head coefficient was **not only** compensating for the
hair-trigger curve (the prior session's read). On the disjoint 677-doc v2 JPEG
fit pool it was **also carrying a genuine, corpus-specific separation signal**:

- `jpeg.jpeg_ghost` raw output is HIGHER on authentic docs (mean 0.015) than on
  forged (mean 0.003); solo AUC **0.35** (below chance). Ghost fires on benign
  double-compression / re-saves, which in this synthetic corpus are more common
  among the authentics than among the forgeries (the forgery generators do not
  benign-resave). So on this corpus, **"ghost fires" is an AUTHENTICITY tell.**
- The old head exploited this with `ghost = −1.27`: firing *lowered* risk, which
  separated authentic-resave from forgery. Measured fit-pool head AUC:
  **old head + old curves = 0.814**; corrected curves + non-negative head =
  **0.666** (ELA-isotonic variant 0.687). That ~0.15 head-AUC drop is the
  mechanism behind the benchmark regression below.
- **The architecture cannot represent an authenticity-indicating detector.**
  Per-module calibration is monotone NON-decreasing (cannot encode ghost's
  *decreasing* raw→P(forged) relationship) and the head is non-negativity-
  constrained (cannot subtract on firing). Both constraints are correct on
  principle — a firing forgery detector must never lower risk, and the negative
  coefficient is overfit to a corpus artifact that would invert on real laundered
  forgeries — but together they mean the ghost signal is **gone, not relocated**,
  once the curve is fixed. No non-negative head over monotone curves recovers it.

With ghost abstaining, the non-negative head leans on `jpeg.ela` (+4.23). ELA is
non-discriminative on the fit pool (solo AUC 0.49) and fires ~0.867 on BOTH
classes, so a large ELA coefficient flags authentics — the FPR blowup below.
Folding ELA in does not help: a *monotone* recalibration of one head input is
absorbed by the head's refit coefficient (ELA-untouched head +4.23 vs
ELA-isotonic +6.20 → same decision function, mean per-doc diff 1.6%).

## Benchmark evidence (full 1,126-doc locked v2 corpus, stub backend)

| Metric | Baseline (committed) | B7 corrected-curve + non-neg head |
|---|---|---|
| Overall AUC | 0.6013 | 0.5939 |
| JPEG AUC | **0.8272** | **0.6941** |
| JPEG TPR@5%FPR | 0.3149 | 0.0552 |
| `text_edit\|jpeg\|scan` AUC (n=150) | **0.9035** | **0.6915** |
| `copy_move\|jpeg\|photo` AUC | 0.7766 | 0.7237 |
| `inpaint\|jpeg\|photo` AUC | 0.7563 | 0.6715 |
| `splice\|jpeg\|photo` AUC | 0.7830 | 0.7131 |
| `text_edit\|jpeg\|photo` AUC | 0.6982 | 0.6804 |
| authentic `jpeg\|born_digital` → review | 9.1% | **97.0%** |
| authentic `jpeg\|scan` → review | 7.1% | **100%** |
| authentic `jpeg\|photo` → review | 17.7% | **50.0%** |
| PNG AUC (untouched control) | 0.3834 | 0.3834 |

Result files (committed for the record): `results_v2_baseline.json` (before),
`results_b7_candA.json` (this attempt). A fresh before-run at the working commit
reproduced the committed baseline fingerprint exactly (`34b820140e91e325`),
confirming determinism and that the baseline is the true "before."

**The decisive finding:** authentic-JPEG FPR still blows to 50–100% and every
forged JPEG stratum still regresses — *even with the degenerate curves fixed*.
This is the same regression the head-only clamp/refit produced (ITEM2 findings),
so it is not a head-fitting artifact and not a curve artifact: it is the
irreducible cost of removing ghost's (overfit-but-load-bearing) authenticity
signal under a monotone-calibration + non-negative-head architecture.

## Disposition — reverted; B7 hands off to B3

Reverted per user decision (do not ship a known separation loss). The genuine
bug fix (degenerate curve repair) is correct but CANNOT ship in isolation: it
only becomes safe once **B3 source-aware calibration** lands, because a
per-`{module × source_class}` key can represent "ghost-fires-on-benign-scan-resave
→ authentic" as a source-conditioned relationship without a global negative
coefficient. B7 is therefore promoted/merged into B3 rather than shipped.

Preserved as valid inputs for B3: `docs/audit/b7_corrected_curve_attempt.patch`
(curves + non-negative head + clamp + sign tests), `scripts/collect_jpeg_fitpool.py`
(fit-pool module-score collector), `scripts/fit_fusion_head.py --non-negative`
(scipy constrained refit), and `eval_results/fitpool_jpeg_modules.json`
(fit-pool raw module scores). ELA is out of scope (a no-op through the head).
