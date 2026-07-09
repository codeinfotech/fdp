# Val metrics protocol — how to report numbers Aryan can compare to his

Aryan gates every model's fusion weight off `scripts/diagnose_models.py`'s
per-module AUC (fit pool) followed by his own locked-benchmark A/B (his
machine, his referee call — see `SPRINT.md` governance rule 2). For your
val numbers to mean anything to that gate, compute them the same way.

## 1. Never val on the locked benchmark

Run every val (and train) manifest through `check_blocklist.py` first:

```bash
python training/kit/check_blocklist.py --dir /path/to/your/val_split
```

Zero exit code required before you trust any number that follows.

## 2. The metrics, computed identically to `scripts/diagnose_models.py`

Two numbers per model, per stratum (family × format × source — see
`eval_results/locked_benchmark/fit_pool.json`'s `strata` keys for the
taxonomy):

**AUC** — Mann-Whitney U / rank-sum formulation, not a ROC-curve
approximation (ties count as half-wins):

```python
def compute_auc(scores_forged: list[float], scores_auth: list[float]) -> float:
    total = len(scores_forged) * len(scores_auth)
    wins = sum(1 for f in scores_forged for a in scores_auth if f > a)
    ties = sum(1 for f in scores_forged for a in scores_auth if f == a)
    return (wins + 0.5 * ties) / total
```

**TPR@FPR10** (sanity check, not the headline number — Aryan's real gate is
the locked-benchmark recall@5%FPR, which he computes separately):

```python
def tpr_at_fpr(scores_forged, scores_auth, target_fpr=0.10):
    thresholds = sorted(set(scores_auth + scores_forged), reverse=True)
    best_tpr = 0.0
    for t in thresholds:
        fpr = sum(1 for s in scores_auth if s >= t) / len(scores_auth)
        tpr = sum(1 for s in scores_forged if s >= t) / len(scores_forged)
        if fpr <= target_fpr:
            best_tpr = tpr
            break
    return best_tpr
```

(Both lifted verbatim from `scripts/diagnose_models.py` — copy them, don't
reimplement, so tie-handling and threshold sweep direction can't drift.)

## 3. `sub_score` is the score — not `det`, not the raw logit

Whatever your checkpoint's forward pass emits, the score that AUC is
computed over is the FDP adapter's `NeuralOutput.sub_score` — the same value
`ModuleResult.sub_score` carries into fusion. For DocTamper this is the
softmax-over-class-1 probability from the segmentation head, aggregated to a
document-level score by the FDP tiling/max-pool procedure (see
`training/CLAUDE.md` rule 2 and `src/fdp/models/mps.py`'s
`DocTamperAdapter._run_tile` / `infer`). If your training loop adds a
document-level BCE head (per `SPRINT.md`'s week-1 partner item), report AUC
for **both** the raw seg-head aggregate and the new BCE head's output — Aryan
needs to know which one the adapter should read.

## 4. What to report per checkpoint

In `val_metrics.json` (part of the five-file checkpoint spec — see
`training/CLAUDE.md` rule 4):

```json
{
  "overall": {"auc": 0.0, "tpr_at_fpr10": 0.0, "n_forged": 0, "n_authentic": 0},
  "by_family": {
    "text_edit": {"auc": 0.0, "n_forged": 0},
    "copy_move": {"auc": 0.0, "n_forged": 0},
    "splice": {"auc": 0.0, "n_forged": 0},
    "inpaint": {"auc": 0.0, "n_forged": 0}
  },
  "by_format": {
    "jpeg": {"auc": 0.0},
    "png": {"auc": 0.0}
  },
  "by_source": {
    "born_digital": {"auc": 0.0},
    "scan": {"auc": 0.0},
    "screenshot": {"auc": 0.0},
    "photo": {"auc": 0.0}
  },
  "score_head": "seg_softmax | doc_bce_head",
  "val_split_manifest": "sha256 of the manifest file used, for provenance",
  "blocklist_checked": true
}
```

An aggregate-only number is not enough — Aryan's fusion weight decisions are
per-stratum (`SPRINT.md`'s "119-doc dead stratum" is specifically
`text_edit|png|born_digital`-shaped; a checkpoint that only helps `photo`
JPEGs doesn't move that number and he needs to see the split to know that).

## 5. Live smoke test against the real adapter (once a checkpoint is ready)

This isn't yours to run (needs the FDP repo's Python env + torch/jpegio
stack Aryan has set up), but it's the check that actually matters — your
val numbers predict this, they aren't a substitute for it:

```bash
FDP_MODEL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=1 \
  python scripts/diagnose_models.py --models "DocTamper/DTD" \
  --authentic-dir <fit-pool authentic dir> \
  --forged-dir <fit-pool forged dir>
```

Aryan runs this himself once your checkpoint + spec.json land (see
`models/WEIGHTS.md` for how a checkpoint drops into
`src/fdp/models/weights/doctamper/`).
