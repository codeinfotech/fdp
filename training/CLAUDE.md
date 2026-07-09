# training/ — scoped contract (read before touching anything here)

This directory is **partner's** — the DocTamper (and later diffusion-
inpainting specialist) training code that turns FDP's synthetic corpus into
checkpoints. It is deliverable-producing code only: the actual training
sandbox / experiment sprawl stays in partner's own `pdf_forgery` repo and is
never merged into this one. Full sprint context: `../SPRINT.md`.

**The only interface between this directory and the rest of FDP is:**
checkpoints + a `spec.json` sidecar + `val_metrics.json` — shipped as GitHub
Release assets (tag `doctamper-v1`, `doctamper-v2`, ...), never committed to
git. Nothing under `src/fdp/` should be imported by training code except the
handful of read-only kit utilities under `training/kit/` (see below) — the
integration boundary is `src/fdp/models/mps.py`'s `DocTamperAdapter`, which
Aryan owns and updates on his side after a checkpoint lands.

## Non-negotiable rules

### 1. Benchmark disjointness is mandatory, checked before every run
`eval_results/locked_benchmark/manifest.json` is the **locked benchmark** —
the held-out set that referees every model's fusion weight (governance rule
2 in `SPRINT.md`). Training or fine-tuning on any document that hashes into
that manifest invalidates every number this project reports.

Before starting a training run (and before every val pass), run your
training manifest through:

```bash
python training/kit/check_blocklist.py --manifest <your_train_manifest.json>
```

This checks each training document's sha256 against
`training/kit/blocklist.json` (a flat export of the locked-benchmark hashes
— see `training/kit/README.md`). A single hit is a hard error: stop, remove
the offending file, re-check. Do not train "just this once" past a blocklist
hit — the whole point of a hash-level guard is that eyeballing filenames
doesn't catch a renamed duplicate.

This mirrors `scripts/benchmark_guard.py::assert_fit_pool_disjoint()` on
Aryan's side (same mechanism, standalone copy so this directory has no
dependency on `src/fdp/`).

### 2. DCT extraction must mirror `src/fdp/models/_jpeg_dct.py` / `mps.py`'s DocTamperAdapter
Aryan's inference-side DocTamper adapter (`src/fdp/models/mps.py`,
`DocTamperAdapter.infer`) reads DCT coefficients from the **original JPEG
bytes** via a crash-isolated `jpegio` subprocess
(`src/fdp/models/_jpegio_subprocess.py`), never a re-encoded copy — this is
CLAUDE.md invariant #2, and it is not optional. Concretely, at inference
time:

- DCT map: `abs(coef_arrays[0])` clipped to `[0, 20]`, `float32`, same H×W as
  the image (pixel-space, not the 8×8-block-space CAT-Net uses).
- Quantization table: `quant_tables[qtbl_no]` clipped to `[0, 63]`, `int64`,
  8×8.
- RGB: decoded straight from the original bytes (never resaved), then
  `torchvision.transforms.Normalize(mean=(0.485,0.456,0.406),
  std=(0.229,0.224,0.225))` after `ToTensor()`.
- Tiling: the model takes exactly 256×256 tiles. Inference tiles at native
  resolution with 128px stride (50% overlap) and stitches with max-pooling,
  after capping the long edge to 640px (`FDP_DOCTAMPER_MAX_EDGE`). **Your
  training crops should be drawn the same way** — 256×256, from images
  capped/resized consistently with this pipeline — or the checkpoint will
  see a train/inference distribution shift on tile framing alone.

If your training pipeline computes DCT coefficients any other way (a
different jpegio call, a different clip range, a different quantization-
table indexing), the checkpoint will be reading a different signal than what
it sees in production and val numbers computed outside the kit protocol
(below) will not predict production behavior. When in doubt, read
`src/fdp/models/_jpeg_dct.py` and the `DocTamperAdapter.infer` docstring in
`src/fdp/models/mps.py` directly (both are read-only reference for you, not
something to import).

### 3. Val metrics — kit script only
Report val metrics using `training/kit/eval_protocol.md`'s procedure
(built on the same AUC/TPR@FPR10 math as `scripts/diagnose_models.py`, which
Aryan uses to gate every model). This is not a style preference — a
differently-computed AUC (different tie-handling, different threshold sweep,
a different — possibly benchmark-contaminated — val split) is not
comparable to the numbers that decide fusion weight. Val runs on the
**fit-pool split only** (`training/kit/fit_pool_manifest.json` — this kit's
own disjoint-from-benchmark subset), never on the locked benchmark. Aryan
re-runs the locked-benchmark A/B himself on his machine once he has your
checkpoint (governance rule 2 — he is the referee).

### 4. Every checkpoint ships with a complete spec sidecar
No checkpoint is usable without `spec.json` filled in from
`training/kit/checkpoint_spec_template.json`. At minimum: exact
preprocessing (confirm it matches §2 above, or document the delta),
architecture/head changes (e.g. the added document-level BCE head), training
data manifest (what corpus, what seed, what augmentations), training
config/hyperparameters, and your own fit-pool val metrics (per-family,
per-source AUC — not just an aggregate). Ship as:

```
checkpoint.pth          # the trained weights
spec.json                # filled from the template
train_manifest.sha256    # sha256 of every training file (blocklist-checked)
val_metrics.json         # your fit-pool numbers
config.yaml (or .json)   # exact training config/hyperparameters
```

attached to a GitHub Release (tag `doctamper-v1`, `doctamper-v2`, ...).
Aryan will not integrate a checkpoint missing any of these five files.

## What you own vs. what you don't

- **You own:** everything under `training/` (training scripts, configs,
  training-run logs, your own experiment notes).
- **You don't touch:** `src/fdp/`, `synthesis/*.yaml`, `docs/`,
  `eval_results/locked_benchmark/` — Aryan's side. If a change there seems
  necessary (e.g. the adapter's preprocessing looks wrong), flag it in
  `SPRINT.md` or however you two are syncing — don't edit it directly, since
  disjoint ownership is what keeps this a mergeable two-person repo instead
  of a merge-conflict generator.

## Known gotcha carried over from the stock TruFor wrapper

Not your task (DocTamper is), but noted here because it's the kind of
mismatch this whole contract exists to prevent: your "TruFor" integration in
`pdf_forgery` uses `sigmoid(det)` as its score. FDP's adapter (`mps.py`,
`TruForAdapter.infer`) deliberately **ignores** `det` — it's near-uniform on
document images because TruFor's binary classifier head was trained on
natural-scene splicing, not documents. FDP instead uses a
localization-contrast score (p99 − median of the pixel-level forgery map).
If you ever compare your TruFor numbers to FDP's, they are not measuring the
same thing — this is expected, not a bug in either side.
