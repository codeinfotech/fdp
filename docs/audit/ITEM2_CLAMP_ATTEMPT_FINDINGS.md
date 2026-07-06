# Item 2 (A5 jpeg_ghost sign inversion) — clamp/refit attempt, reverted 2026-07-07

**Status: reverted, not shipped.** This document preserves the diagnosis and
benchmark evidence from a same-session attempt to fix the negative
`jpeg_ghost` fusion-head coefficient (ROADMAP A5). The diff that was
attempted is preserved verbatim at `docs/audit/item2_clamp_attempt.patch`
(apply with `git apply docs/audit/item2_clamp_attempt.patch` against the
commit immediately preceding this one, on top of the CARE fix). It was
**not committed to the working tree** because it fails its own acceptance
bar — see below — and required a decision on scope that the user made:
revert, document, and promote to Tier-B rather than ship a regression.

## What was tried

1. **Clamp** (`src/fdp/synthesis/weights.py`): `load_weights()` clamps any
   negative fusion-head coefficient to 0.0 at load time, with a loud warning.
2. **Constrained refit**: a non-negativity-constrained logistic regression
   (scipy L-BFGS-B, bounds `[0, ∞)` on every detector coefficient, free
   intercept) fit on the disjoint 677-document JPEG fit pool
   (`eval_results/locked_benchmark/fit_pool.json`), verified
   `benchmark_guard`-clean.
3. Four new regression tests (`tests/test_fusion_head_sign.py`) pinning: no
   negative coefficient reaches the fused score; ghost firing never lowers
   risk; every head module is monotone non-decreasing; a doctored
   negative-coefficient YAML is clamped at load.
4. A companion edit to `tests/test_fusion_family_dedup.py` (also reverted —
   the original test is restored unmodified) that would have replaced the
   "benign resave clears review" assertion with a weaker monotonicity-only
   assertion, because the clamp broke the original assertion (see below).

## Diagnosis (the part that survives — this is real, verified evidence)

On the legacy 54-doc fit-era file, `jpeg.jpeg_ghost`'s calibrated score is
higher on authentic docs (mean 0.241) than forged (mean 0.024) — solo AUC
0.333. This reproduces, more strongly, on the disjoint 677-doc v2 JPEG fit
pool: **solo AUC 0.347**, confirming it is not small-sample noise from the
original 15–54-doc estimate.

**Root cause, traced to the calibration layer, not the head:**
`module_calibration.yaml`'s curves for `jpeg.jpeg_ghost` and `jpeg.bag` are
degenerate hair-trigger steps —
`jpeg.jpeg_ghost: [[0,0],[0,0],[0,0],[0,0.652],[1,0.652]]` and
`jpeg.bag: [[0,0],[0,0],[0,0],[0,0],[0,0.789],[1,0.789]]`. The duplicate
`x=0` control points collapse the "no signal" region to a single
zero-width point; any raw score above exactly 0.0 — including 0.001,
0.019, the correct near-abstention values these detectors emit on ordinary
benign JPEGs — snaps immediately to the plateau (0.652 / 0.789). Both
detectors therefore "fire" at near-maximum calibrated strength on almost
every JPEG, forged or not. The unconstrained head's negative ghost
coefficient (−1.27) was not modeling real forgery evidence; it was
learning to *cancel* this hair-trigger's near-universal false activation.
This is the same underlying defect class as the already-documented
"ELA-alone hair-trigger" ROADMAP note — ELA's curve is not fully
degenerate but is steep enough (raw 0.281 → calibrated 0.867) to cause a
related, milder version of the same problem.

## Benchmark evidence (full 1,126-doc locked v2 corpus, stub backend)

| Metric | Current (committed, unfixed) | Clamp-only | Constrained refit |
|---|---|---|---|
| Overall AUC | 0.6013 | 0.5748 | 0.5879 |
| JPEG AUC | 0.8272 | 0.7106 | 0.7138 |
| JPEG TPR@5%FPR | 0.3149 | 0.1948 | 0.0812 |
| `text_edit\|jpeg\|scan` AUC (n=150) | **0.9035** | 0.6116 | 0.7007 |
| `copy_move\|jpeg\|photo` AUC | 0.7766 | 0.8237 (↑) | 0.7527 (↓) |
| `inpaint\|jpeg\|photo` AUC | 0.7563 | 0.8094 (↑) | 0.7119 (↓) |
| `splice\|jpeg\|photo` AUC | 0.7830 | 0.8265 (↑) | 0.7528 (↓) |
| `text_edit\|jpeg\|photo` AUC | 0.6982 | 0.7532 (↑) | 0.6871 (↓) |
| authentic `jpeg\|born_digital` → review | 9.1% | **100%** | **100%** |
| authentic `jpeg\|scan` → review | 7.1% | **100%** | **100%** |
| authentic `jpeg\|photo` → review | 17.7% | 51.3% | 51.3% |
| PNG AUC (sanity check — head is JPEG-only) | 0.3834 | 0.3834 (unchanged) | 0.3834 (unchanged) |

Result files: `results_v2_baseline.json` (committed, "current"),
`results_after_a5.json` and `results_candidate_refit.json` (scratch-only,
not committed — regenerate by applying the patch and re-running
`scripts/run_benchmark.py` if needed).

**The decisive finding:** the authentic-JPEG false-positive blowup
(7–18% → 51–100% forced-review) is *identical* between clamp-only and the
constrained refit, despite very different head coefficients. This proves
the FPR explosion is not a head-fitting artifact — it is driven by the
calibration layer regardless of which non-negative head weights are
chosen. No change to `fusion_head.yaml` alone (clamp or refit) can meet
the "no forgery stratum may degrade" acceptance bar Item 2 was scoped
against.

## Disposition

Reverted per user decision. See the rewritten ROADMAP.md A5 entry: this is
promoted to Tier-B, scoped as a **joint fusion-head + module_calibration
refit** against the locked benchmark (not a fusion-head-only fix). The
four sign-invariant regression tests and the constrained-refit script
(`scripts/fit_fusion_head.py`-adjacent tooling, not committed —
regenerate from the patch) are valid inputs for that future work.
