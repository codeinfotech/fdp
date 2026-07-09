# Training kit — start here

Everything a training run needs from the FDP side, without needing to run
the FDP API/pipeline stack itself. Read `../CLAUDE.md` first (the contract);
this is the reference material it points to.

| File | What it's for |
|---|---|
| `blocklist.json` | Flat sha256 export of the LOCKED benchmark (1081 unique hashes, from `eval_results/locked_benchmark/manifest.json`). Never train or val on anything that hashes into this. |
| `check_blocklist.py` | Standalone (no `fdp` package dependency) script that checks a directory or manifest against `blocklist.json`. Run before every training/val pass. |
| `corpus_generation.md` | Where the training corpus comes from: the already-generated, already-disjoint fit-pool subset (fastest path), or how to safely generate more. |
| `eval_protocol.md` | How to compute AUC / TPR@FPR10 the same way `scripts/diagnose_models.py` does, so your val numbers are comparable to Aryan's gate. |
| `checkpoint_spec_template.json` | Fill this out completely as `spec.json` for every checkpoint you ship — preprocessing must match `src/fdp/models/mps.py`'s `DocTamperAdapter` exactly (or document the delta). |

## The five files every checkpoint ships with

Per `../CLAUDE.md` rule 4, attached to a GitHub Release (tag `doctamper-v1`,
`doctamper-v2`, ...), never committed to git:

```
checkpoint.pth          # trained weights
spec.json                # filled from checkpoint_spec_template.json
train_manifest.sha256    # sha256 of every training file (blocklist-checked)
val_metrics.json         # fit-pool val numbers, shape per eval_protocol.md §4
config.yaml              # exact training config/hyperparameters
```

## Quick start

```bash
# 1. Get a training corpus (fastest: the already-vetted fit-pool subset —
#    see corpus_generation.md for how it's packaged/delivered).

# 2. Verify disjointness from the locked benchmark before touching anything:
python training/kit/check_blocklist.py --dir <your training corpus dir>

# 3. Train (your own pipeline — see ../CLAUDE.md rule 2 for the DCT/
#    preprocessing parity requirement).

# 4. Val on a held-out fit-pool-safe split, report per eval_protocol.md.

# 5. Ship checkpoint.pth + spec.json + train_manifest.sha256 +
#    val_metrics.json + config.yaml as a GitHub Release.
```
