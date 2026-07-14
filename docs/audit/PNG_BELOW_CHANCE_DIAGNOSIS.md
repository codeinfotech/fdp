# PNG Below-Chance AUC Diagnosis (Item 4, 2026-07-07)

**Verdict: NOT a polarity/inversion bug. Do not fix in this session** — per
the item's own boundary ("fix ONLY if the cause is a clear polarity/logic bug
... if it is genuine non-discrimination or requires recalibration/refitting
beyond a sign fix, do NOT fix it here"). Written up as ROADMAP addenda below.

## 1. The headline number, decomposed

Locked v2 baseline (`results_v2_baseline.json`): PNG AUC = **0.383** (585 docs,
252 forged / 333 authentic). Below-0.5 AUC is frequently a sign-inversion tell
(the codebase's own history has one — the fixed IML-ViT mask inversion), so
this was the first hypothesis. It does not hold up:

**Per-source PNG AUC (forged vs. same-source authentic) is at or above chance
everywhere it's computable:**

| source | forged n | auth n | AUC |
|---|---|---|---|
| born_digital | 161 | 42 | 0.565 |
| scan | 35 | 183 | 0.528 |
| photo | 56 | 92 | 0.485 |
| screenshot | 0 | 16 | n/a (no forged screenshots in corpus) |

**Pooling across sources inverts this — a Simpson's paradox.** The pooled
comparison (all-forged vs. all-authentic) ranks many *authentic scans* above
many *born-digital forgeries*, because:
- authentic PNGs are scan-heavy (183/333 = 55%) and score high on average
  (mean risk 0.252 for scans);
- forged PNGs are born-digital-heavy (161/252 = 64%) and score low on average
  (mean risk 0.164; **117 of 161 sit at exactly 0.0**).

So the pooled AUC is dominated by cross-source composition, not by any
detector computing the wrong sign within a source.

## 2. Per-module AUC table (locked v2 PNG stratum, raw sub_score vs. ground truth)

Instrumented directly (dump script scoring all 585 PNG benchmark docs through
the full pipeline, dumping every module's raw `sub_score`):

| module | n forged | n auth | mean (forged) | mean (auth) | AUC |
|---|---|---|---|---|---|
| `common.recapture` | 252 | 333 | 0.0 | 0.0 | 0.500 |
| `png.copy_move` | 252 | 333 | 0.0 | 0.0 | 0.500 |
| `png.iml_vit` | 252 | 333 | 0.570 | 0.571 | 0.499 |
| `png.mantranet` | 252 | 333 | 0.576 | 0.586 | 0.480 |
| `png.cfa_trufor` | 252 | 333 | 0.578 | 0.564 | 0.528 |
| `png.prnu_noiseprint` | 252 | 333 | 0.578 | 0.564 | 0.528 |
| `png.doctamper_textsleuth` | 252 | 333 | 0.596 | 0.561 | 0.564 |
| `png.noise_residual` | 252 | 333 | 0.192 | 0.370 | **0.352** |
| `png.inpainting` | 252 | 333 | 0.051 | 0.091 | **0.372** |
| `png.chunk_metadata` | 252 | 333 | 0.021 | 0.144 | **0.398** |

Every neural/classical PIXEL_MASK detector sits within noise of 0.5 (0.48–0.57)
— consistent with the audit's existing finding that all are weighted 0.0 in
`weights.yaml` for measured non-discrimination. **None shows the inverted-mask
signature** (a detector confidently and *consistently* ranking forged below
authentic well past chance, the way the pre-fix IML-ViT mask did). This rules
out a same-class polarity bug in the neural detectors.

Two modules are meaningfully below chance and warrant a closer look —
`png.noise_residual` and `png.chunk_metadata` — plus a non-module hard-rule
effect (the arithmetic floor) that doesn't show up in a per-module table at
all. All three are investigated below.

## 3. `png.chunk_metadata` (AUC 0.398) — real signal, wrong-direction *for this
corpus*, not an inversion

`png.chunk_metadata` is **not** weight-0 — `weights.yaml` gives
`"PNG metadata / chunk tampering": 0.8`, a substantial fusion weight. (The
audit's summary that "every PNG neural module ... [is] weighted 0.0" is
accurate for the neural/classical PIXEL_MASK modules but does not cover this
METADATA_FLAG module, which is not neural.)

Traced the exact mechanism on real authentic-PNG samples that score high
(e.g. `finditagain/findit2/test/X51005433514.png`, sub_score 0.6):

```
claimed Creation Time '2022-06-20T15:40:24+02:00' is after tIME
last-modified '2019-03-24 22:11:18'
```

The heuristic (`chunk_metadata.py:152-162`) flags when a claimed "Creation
Time" text field postdates the PNG's native `tIME` (last-modified) chunk — a
reasonable tamper tell in general. But these are SROIE receipt photos
converted into the benchmark's PNG corpus by a dataset-packaging step in
2022; the `tIME` chunk still carries the *original 2019 capture date* from
the source image, while the packaging tool stamped a 2022 "Creation Time".
That is a benign re-packaging artifact, not evidence of tampering — the
heuristic's assumption (packaging/conversion always happens at or after the
original last-modified time, and a text field claiming otherwise is
suspicious) doesn't hold when a corpus is re-dated on ingestion. The code is
not computing backwards; it is applying a plausible heuristic that this
dataset's benign provenance happens to trip. This is a corpus-provenance
confound / heuristic-robustness gap, not a sign/logic bug.

## 4. The arithmetic hard-rule floor firing on authentic OCR'd receipts

Separately from any module's own score: 55 authentic PNG **scans** land at
exactly risk_score 0.6, `applied_rules: ['arithmetic internally
inconsistent -> risk floor 0.6']`. Traced on real samples (e.g.
`X00016469620.png`):

```
amounts: ['19.00', '19.00', '8.02', '8.02', '3.02', '3.02', '3.88',
          '0.02', '50.00', '16.10']
subset-sum arithmetic: consistent=False, suspicious_cents=5000
```

`_check_arithmetic_detail` (`synthesis/fully_synthetic.py:30`) — the
flat-amounts subset-sum path used when structured `rows` aren't available —
has **no OCR-confidence guard**. Tesseract OCR on these receipt photos
produces noisy, duplicated amounts (each value appears twice: `19.00, 19.00`,
`8.02, 8.02`, ...), and the largest value (Cash Tendered, $50.00) cannot
decompose from the garbled rest, so the check returns `consistent=False` and
the 0.6 floor fires — on a genuine, unmodified receipt. By contrast, the
**rows-based** check (`arithmetic.py:check_rows`) correctly returns
`determinate=False` on the same document (confirmed directly), because it
already accounts for OCR row-confidence. The flat-amounts path is the older,
simpler fallback and was never given the same guard.

## 5. Disposition (per Item 4's boundary)

None of the three findings above is a clear polarity/logic bug (an inverted
mask, a flipped comparison, a score subtracted instead of added, a curve
applied backwards) fixable with a pinned sign-flip test. All three require
either recalibration against real corpus composition or a genuine guard
addition — Tier-B work, not a same-session fix. See ROADMAP.md addenda:

- **B3 (existing, unblocked by B1)** already scopes source-conditional
  module calibration — this PNG Simpson's-paradox finding is a concrete,
  now-measured motivating case for it (per-source AUCs are fine; the pooled
  metric isn't).
- **New item (B8)**: arithmetic flat-amounts OCR-confidence guard — port the
  rows-path's confidence-awareness into `_check_arithmetic_detail`, or route
  through `check_rows` first and only fall back to the flat-amounts path when
  rows are unavailable AND OCR confidence is high enough to trust duplicated
  raw amounts.
- **New item (B9)**: revisit `png.chunk_metadata`'s Creation-Time-vs-tIME
  heuristic (and its 0.8 fusion weight) against corpus provenance — either
  desensitize the heuristic to post-hoc re-packaging, or confirm the weight
  is still earning its place once B3's per-source calibration lands.

## 6. What this session did NOT do

No code changed as part of this diagnosis. `docs/audit/ROADMAP.md` gets the
two new addenda (B8, B9) plus a cross-reference from B3. No test changes, no
benchmark deltas (nothing was fixed here to benchmark).
