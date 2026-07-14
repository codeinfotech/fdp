# C4 — TruFor/Noiseprint++ Document-Domain Self-Supervised Adaptation — Scope (not started)

**Correction to a stale premise:** an earlier assumption that "TruFor weights
are not on disk (only vendored sources)" is **wrong as of this check** —
verified directly: `src/fdp/models/weights/trufor/TruFor/test_docker/weights/
trufor.pth.tar` (281MB) is present and is the stock CVPR-2023 checkpoint
(SPRINT.md's "Verified ground truth" section confirms this is byte-identical,
no fine-tune yet). **C4 does not start with a checkpoint-acquisition
question — the checkpoint is already here.** It starts at the adaptation-data
question below.

## Why it's currently off

`png.prnu_noiseprint` and `png.cfa_trufor` are both `module_weights: 0.0`
(`synthesis/weights.yaml:88-91`) — measured separation ≈ +0.011 (noise-level,
non-discriminating) on the current PNG corpus. TruFor/Noiseprint++'s actual
mechanism (sensor-noise fingerprint) only has something to detect on
camera/scanner-originated images; a large share of the PNG corpus is
born-digital with no sensor at all (`ARCHITECTURE.md §9.3`'s "no-sensor-class
guard" already exists for exactly this reason).

## Is there real sensor data to adapt on? (checked, not assumed)

Yes, partially — per `B3_SOURCE_AWARE_CALIBRATION.md`'s measured source-class
breakdown on the disjoint fit pool: `born_digital → 100% no_sensor`, but
`photo → 84% sensor`. So the corpus does contain a real camera/scan-sourced
PNG population (SROIE-derived photos) to self-supervise a device noise prior
on. What it does **not** contain: a *foreign-device splice onto a genuine
scan* stratum — i.e., examples where one region of an otherwise-authentic
scan came from a different sensor. This is the actual blocking data gap
(`synthesis/weights.yaml:108`'s own comment already flags it: "pending
B2-generated foreign-device splice data").

## Approach

1. Self-supervised adaptation needs no forgery labels — fine-tune
   Noiseprint++ on clean, same-device claim scans (the `photo`/sensor-class
   slice above) so its learned noise prior matches this corpus's actual
   scanner/camera population instead of TruFor's original training
   distribution.
2. Extend `generate_b2_corpus.py` (or `make_png_forgeries.py`) with a new
   `foreign_device_splice` family: composite a region from a *different*
   sensor-class source image onto a genuine scan — this is the eval set the
   adaptation is measured against, and it doesn't exist yet.
3. Re-run `png.cfa_trufor`/`png.prnu_noiseprint` through the adapted weights
   against this new stratum + the existing benign-scan set, A/B against the
   locked benchmark.

## Acceptance criterion (ROADMAP.md:126, unchanged)

"Splice-stratum AUC improves without raising benign-scan FPR" — measured via
locked-benchmark A/B on the (new) foreign-device-splice PNG stratum plus the
existing `authentic|png|scan`/`authentic|png|photo` strata for the FPR side.

## Dependencies

- B1 (locked benchmark) — done.
- The `foreign_device_splice` synthetic data extension above — does not
  exist, is the actual prerequisite (not checkpoint acquisition).
- Governance rule 2 applies unchanged: ships at nonzero weight only if the
  A/B clears the bar; otherwise `png.cfa_trufor`/`png.prnu_noiseprint` stay
  at weight 0, same as today.

## Sequencing / effort

Sequenced after C1 in `ROADMAP.md`'s ordering (attention-bandwidth, not a
technical dependency). Realistic scope for this sprint: building the
`foreign_device_splice` generator + a first self-supervised adaptation pass
is a multi-day M1-CPU or partner-GPU job (Noiseprint++ fine-tuning is
lighter than DocTamper's, but still a training loop, not classical CV like
C3) — likely a Week-3 stretch item at best given the Jul 25 freeze, not a
Week-1/2 deliverable.
