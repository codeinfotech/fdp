# Training corpus — what it is and how to get more

## The fastest path: use the already-generated fit-pool subset

The locked benchmark (`eval_results/locked_benchmark/manifest.json`) and the
fit pool (`eval_results/locked_benchmark/fit_pool.json`) were both split
(sha256-int parity — even goes to the benchmark, odd to the fit pool) from
the **same** generated corpora:

- `b2_synthetic_claims` — 80 freshly rendered Indian health-claim invoices
  (`scripts/b2_claim_renderer.py`), forged across 4 families (`text_edit`,
  `copy_move`, `splice`, `inpaint`) × both formats, with pixel-exact
  ground-truth masks (`scripts/generate_b2_corpus.py`).
- `synthetic_png_forgeries` — earlier PNG-forgery generation pass
  (`scripts/make_png_forgeries.py`) over CORD receipt images.
- `cord_images` / a CORD-derived benign set (`scripts/make_benign_set.py`)
  for authentic + benign-transformation coverage.

The **fit pool is already disjoint from the locked benchmark by
construction** (that's the whole point of the split) — you do not need to
regenerate anything to get a safe training set. `eval_results/locked_
benchmark/fit_pool.json`'s `entries` list gives you `{path, sha256, label,
family, format, source, mask}` for every fit-pool-safe file, with
`dataset_root` giving the base directory they're relative to (originally
Aryan's `~/datasets` — your paths will differ if you're working from a
packaged archive; see "Packaging" below).

**Ground-truth masks:** `b2_synthetic_claims` and `synthetic_png_forgeries`
both ship pixel masks (`mask` field in each entry, DocTamper-compatible:
white = tampered pixels). Use `scripts/load_doctamper.py`'s
`load_doctamper_annotations()` as a reference for how FDP's own eval code
reads this layout if you need a loader — it handles the `Positive/Negative`
+ `masks/` and the `images/`+`masks/` layouts.

## Packaging (Aryan's side, kit-v1 release)

Since fit-pool images are large binary files, they don't live in git. They
ship as a `kit-v1` GitHub Release asset — an archive of exactly the files
`fit_pool.json` references, laid out under a single root so paths match the
`path` field in the manifest, plus `fit_pool.json` itself as the index. If
you received a `training-kit-v1-corpus.tar.gz` (or similar) from a release,
it already IS the fit-pool subset, pre-filtered, pre-hashed, and safe to
train on directly (a `check_blocklist.py` pass on it should print
`OK: all N training document(s) are disjoint from the locked benchmark.` —
run it anyway before you trust it; don't skip the check just because the
label says "safe").

## If you need more volume than the fit pool gives you

Run the same generators with a **new seed and a new output directory** —
never reuse the seeds/dirs below, which are what produced the locked
benchmark + fit pool and would either collide (same seed/dir → identical
files → could theoretically land back in the locked set if paths overlap)
or, at minimum, waste the disjointness guarantee's clarity:

```bash
# B2 claim corpus (4 forgery families, both formats, pixel-exact masks)
.venv/bin/python scripts/generate_b2_corpus.py \
  --n-base 80 --seed <PICK A FRESH SEED, NOT 2026> \
  --out-dir ~/datasets/training_kit_extra_v1

# PNG forgeries over an authentic image source
.venv/bin/python scripts/make_png_forgeries.py \
  --src-dir <your authentic PNG source> \
  --out-dir ~/datasets/training_kit_extra_png_v1 \
  --n-per-type 30 --seed <PICK A FRESH SEED, NOT 42>

# Benign-transformation set (FP-rate training/val negatives — re-saves,
# WhatsApp-style recompression, screenshots; every output is label=authentic
# by construction)
.venv/bin/python scripts/make_benign_set.py \
  --input-dir <authentic source dir> \
  --output-dir ~/datasets/training_kit_benign_v1
```

**Then, mandatory, before touching any of it for training:**

```bash
python training/kit/check_blocklist.py --dir ~/datasets/training_kit_extra_v1
python training/kit/check_blocklist.py --dir ~/datasets/training_kit_extra_png_v1
python training/kit/check_blocklist.py --dir ~/datasets/training_kit_benign_v1
```

A fresh seed makes a hash collision astronomically unlikely, not
impossible — verify, don't assume (`training/CLAUDE.md` rule 1). If any of
these fail, do not train on the output; regenerate with yet another seed and
recheck.

## Diffusion inpainting is explicitly out of scope for corpus generation

`generate_b2_corpus.py --diffusion-inpaint` exists only to fail loudly — no
`diffusers` install or SD-inpaint checkpoint is available on Aryan's
machine, and downloading one for CPU-only inference on a sandboxed dev box
is the same class of action CLAUDE.md's model-boundary rule forbids for
ForensicHub. If the diffusion-inpainting specialist (week-2 stretch item in
`SPRINT.md`) becomes real, its training data needs a different source — flag
it back to Aryan rather than working around this flag.
