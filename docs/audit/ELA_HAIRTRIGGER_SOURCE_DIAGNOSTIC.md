# ELA hair-trigger — per-source diagnostic (ROADMAP A5/B7 lineage, 2026-07-14)

**Verdict: leave `jpeg.ela` untouched.** The fit pool cannot show per-source
separation for ELA because there is no source diversity in it to separate —
**677/677** JPEG fit-pool documents (forged and authentic alike) classify as
`jpeg_camera`; **zero** are `jpeg_editor`. This is a direct, independent
measurement confirming the Case-1 blocker's premise ("qtables are all
standard_ijg") rather than a new finding — but it settles the question this
diagnostic was scoped to answer: there is no per-source key to fit, because
the runtime JPEG source axis (`pipelines/common/source_class.py`'s
`jpeg_editor`/`jpeg_camera`, keyed off the luma quantization-table encoder
fingerprint) is degenerate on this corpus. Both the synthetic forgery
generator and the benign/authentic renders apparently emit standard-IJG
quantization tables, so this axis carries zero information here.

## What was measured

Re-ran `scripts/collect_jpeg_fitpool.py` against the disjoint fit pool
(`eval_results/locked_benchmark/fit_pool.json`, 677 JPEG docs, 462F/215A) —
the committed `fitpool_jpeg_modules.json` predates the `source_class` field
the script now records, so a fresh run was required (ground rule 3: fit-pool
diagnostics only, never the locked benchmark; this stays disjoint throughout).

Per-source-class ELA solo AUC (forged vs. authentic, same source class):

| source_class | n forged | n authentic | ELA solo AUC |
|---|---|---|---|
| `jpeg_camera` | 462 | 215 | **0.4901** |
| `jpeg_editor` | 0 | 0 | n/a — empty |

The overall (pooled) ELA solo AUC on this fit pool is 0.49 (matches B7's
prior finding exactly), and since 100% of the pool is `jpeg_camera`, that
number *is* the per-source figure — there is no second class to compare it
against. ELA is non-discriminative within the one source class this corpus
actually contains.

## Why this closes the question, not just defers it

The B7/Item-2 lineage's whole thesis was: a detector's raw→P(forged)
relationship can be source-conditioned, and a global curve/head cannot
represent that. That thesis is correct in principle (it's exactly what
explained `jpeg_ghost`'s behavior) — but it requires the runtime source
signal to actually vary across the fit pool to be actionable. It doesn't
here. A `source_curves` entry for `jpeg.ela` under `jpeg_camera` would just
reproduce the existing global curve's problem (or lack thereof) verbatim,
since it would be fit on the *entire* pool; there is no `jpeg_editor`
population to give it a second, different shape. Adding the plumbing would
be indistinguishable from a no-op — worse, it would create a `source_curves`
entry that silently does nothing useful while looking like it addresses the
finding.

**This does not mean the axis is worthless for other modules or other
corpora** — `jpeg_ghost`/`jpeg_bag` (B7's actual subject) remain parked
pending the different, orthogonal blocker in the Case-1 note (a *photo/scan*
classifier, not the *editor/camera* qtable axis) — but for ELA specifically,
on this fit pool, there is nothing further to measure without new corpus
diversity on the editor-qtable axis.

## Disposition

- `jpeg.ela`'s `module_calibration.yaml` curve: **untouched.**
- No `source_curves` entry added for `jpeg.ela` — would be a no-op dressed up
  as a fix (see above).
- `fusion_head.yaml`: **untouched** (in scope of the Case-1 blocker regardless).
- Refreshed `eval_results/fitpool_jpeg_modules.json` (now carries
  `source_class` per document — the field the committed copy predated)
  committed alongside this doc, since it's a fit-pool diagnostic artifact,
  not a calibration/weight file, and future source-aware work needs the
  up-to-date field to avoid re-discovering this same staleness.
- If editor-class JPEGs (non-standard qtables) ever enter the corpus in
  volume — e.g. real claims data, or a synthetic generator that round-trips
  through an actual editor tool rather than a standard encoder — this
  diagnostic should be re-run; the plumbing (`source_class_for`,
  `source_curves` loading) is already there and needs no code change to
  pick up a genuine second population.
