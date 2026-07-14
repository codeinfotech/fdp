# C3 — Stamp/Seal/Signature Verifier — Scope (not started)

**Gap it closes:** GAP #3 / Threat G1 (`GAP_ANALYSIS.md:63`) — "No seal/stamp/
signature verifier. Central to health-claim fraud, zero coverage." Confirmed:
no seal/stamp code or fixtures exist anywhere in the repo today (checked
`src/`, `scripts/`, `docs/audit/` — only incidental string matches in unrelated
modules).

## Approach (classical CV first, not a GPU model)

Two-stage, matching the pattern already used for PNG classical detectors:

1. **Region localization** — find the stamp/seal/signature crop on the page.
   Circular/oval ink stamps: Hough-circle + color-clustering (most hospital
   seals are a single saturated ink color against white/printed background).
   Signatures: existing OCR word-boxes already segment text regions; a
   signature is the non-text ink blob in the signature-line ROI already
   inferred from surrounding form labels.
2. **Verification** — two independent signals, both cheap:
   - **Cross-document reuse of the SAME seal crop** — piggyback on the
     existing perceptual-hash infrastructure (`synthesis/cross_doc.py`,
     §10.1) but hash the seal *crop*, not the whole page. An identical seal
     bitmap appearing on claims from two different providers/dates is a much
     stronger, more specific tell than whole-page reuse.
   - **Local compression/edge anomaly on the crop** — reuse
     `pipelines/jpeg/_classical.py` / `png/_classical.py` helpers (already
     built for BAG/ghost) scoped to just the seal bounding box: a
     copy-pasted seal from a different source image carries a different
     compression/noise history than its host page.

No object-detector training run needed for v1 — this is CV-classical,
fits the existing per-module pattern (`method`, `sub_score`, `confidence`,
`PIXEL_MASK` evidence).

## Data requirements (the actual gap)

- **Have:** none. `generate_b2_corpus.py`'s families are `text_edit`,
  `copy_move`, `splice`, `inpaint` — no seal-specific family exists.
- **Need:** (a) a handful of real claim renders with a visible stamp/seal in
  a known location (extend `b2_claim_renderer.py`'s template with a stamp
  asset); (b) a new forged family — `seal_swap` (paste a different claim's
  seal crop onto this doc) and `seal_clone` (duplicate the same seal crop
  onto a second claim) — both trivial to script since the renderer already
  places elements at known coordinates. No manual bounding-box labeling
  needed if the renderer emits the seal's coordinates into the manifest
  (same pattern `b2_manifest.json` already uses for other fields).

## Acceptance criterion (from ROADMAP.md:124, unchanged)

"A cloned/forged seal flags on a fixture set; currently zero coverage."
Concretely: ≥10 fixtures (5 genuine single-use seals, 5 `seal_swap`/
`seal_clone`) — new module fires (sub_score high, `PIXEL_MASK` evidence) on
the forged 5 and stays low on the genuine 5.

## Sequencing / effort

No dependency on C1's outcome or GPU/checkpoint availability — this is
Aryan-side classical CV, buildable in parallel with the partner's DocTamper
training loop. Per SPRINT.md's ordering it's scoped *after* C1 only for
attention-bandwidth reasons, not a technical blocker. Estimated effort:
2–3 days (renderer extension + region detector + crop-hash registry +
fixtures) — an order of magnitude cheaper than C1/C2/C4's training loops,
since nothing here requires a GPU or a checkpoint.

## Risk / MVP cut

Cross-document seal reuse (piggybacking existing pHash machinery) is the
higher-confidence MVP; true single-image cloned-seal detection (seal
warped/rotated within the same page) needs more synthetic variety to
validate and should be a stretch goal, not the v1 acceptance bar.
