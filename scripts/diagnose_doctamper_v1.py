#!/usr/bin/env python
"""Fit-pool diagnostic for the doctamper-v1 checkpoint (ROADMAP doctamper-v1
integration, part 2).

Runs FDP's (now parity-fixed, see PR #19) DocTamperAdapter with the training
partner's doctamper-v1 checkpoint over a bounded sample of the `text_edit`
family (the exact tamper type his checkpoint was validated on:
`text_edit|png|born_digital`, val AUC 0.884) plus `authentic` negatives, split
by format. Fit-pool only (`eval_results/locked_benchmark/fit_pool.json`) --
disjointness from the locked benchmark verified via
`benchmark_guard.assert_fit_pool_disjoint()`, the same governance rule 1 this
repo holds the training partner to, mirroring the pattern already used by
`scripts/train_c2_inpaint_classifier.py`.

Sample is capped and picks the SMALLEST files first per (family, format) --
same convention as `scripts/diagnose_models.py` -- because with the adapter's
long-edge cap now removed (matching doctamper-v1's disclosed "no cap"
contract), a handful of the fit pool's real photographed receipts are
4000px+ and would take minutes each on this CPU-only M1; capping N and
biasing toward smaller files keeps this a fit-pool *diagnostic*, not an
hours-long run. The full locked-benchmark A/B (governance rule 2, the actual
gate for any fusion weight) is separate, larger, uncapped follow-on work.

Usage:
  FDP_MODEL_BACKEND=mps .venv/bin/python scripts/diagnose_doctamper_v1.py \
      [--n-per-class 15] [--checkpoint doctamper_v1_best.pth] \
      [--output eval_results/doctamper_v1_fitpool_diagnostic.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FIT_POOL = REPO / "eval_results" / "locked_benchmark" / "fit_pool.json"

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

os.environ.setdefault("FDP_MODEL_BACKEND", "mps")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def _load_entries(fmt: str, n_per_class: int) -> tuple[list[dict], list[dict], Path]:
    pool = json.loads(FIT_POOL.read_text())
    root = Path(pool["dataset_root"]).expanduser()
    all_entries = pool["entries"]

    from benchmark_guard import assert_fit_pool_disjoint  # noqa: E402
    assert_fit_pool_disjoint(all_entries, context="diagnose_doctamper_v1")

    forged = [e for e in all_entries if e["family"] == "text_edit" and e["format"] == fmt]
    authentic = [e for e in all_entries if e["family"] == "authentic" and e["format"] == fmt]

    def _smallest_first(entries: list[dict]) -> list[dict]:
        def _size(e: dict) -> int:
            p = root / e["path"]
            try:
                return p.stat().st_size
            except OSError:
                return 1 << 62  # sort missing files last

        return sorted(entries, key=_size)

    forged = _smallest_first(forged)[:n_per_class]
    authentic = _smallest_first(authentic)[:n_per_class]
    return forged, authentic, root


def _auc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, l in zip(scores, labels) if l == 1]
    neg = [s for s, l in zip(scores, labels) if l == 0]
    if not pos or not neg:
        return float("nan")
    both = sorted((v, lbl) for v, lbl in zip(scores, labels))
    ranks: dict[int, float] = {}
    i = 0
    while i < len(both):
        j = i
        while j < len(both) and both[j][0] == both[i][0]:
            j += 1
        avg_rank = (i + j + 1) / 2
        for k in range(i, j):
            ranks[k] = avg_rank
        i = j
    rank_sum_pos = sum(ranks[k] for k, (_, lbl) in enumerate(both) if lbl == 1)
    n_pos, n_neg = len(pos), len(neg)
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2
    return u / (n_pos * n_neg)


def _tpr_at_fpr(scores: list[float], labels: list[int], target_fpr: float = 0.10) -> float:
    neg_scores = sorted((s for s, l in zip(scores, labels) if l == 0), reverse=True)
    if not neg_scores:
        return float("nan")
    idx = max(0, min(len(neg_scores) - 1, round(target_fpr * len(neg_scores)) - 1))
    threshold = neg_scores[idx] if idx >= 0 else 1.0
    pos_scores = [s for s, l in zip(scores, labels) if l == 1]
    if not pos_scores:
        return float("nan")
    return sum(1 for s in pos_scores if s >= threshold) / len(pos_scores)


def _run_format(fmt: str, n_per_class: int, root: Path,
                 forged: list[dict], authentic: list[dict]) -> dict:
    import numpy as np
    from PIL import Image

    from fdp.models.base import ImageInput, InferContext
    from fdp.models.mps import DocTamperAdapter

    adapter = DocTamperAdapter()
    weights_dir = REPO / "src" / "fdp" / "models" / "weights"
    print(f"[{fmt}] loading doctamper-v1 checkpoint...", flush=True)
    net = adapter.load("cpu", weights_dir)

    scores: list[float] = []
    labels: list[int] = []
    confidences: list[float] = []
    latencies: list[float] = []
    errors: list[str] = []

    entries = [(e, 1) for e in forged] + [(e, 0) for e in authentic]
    for i, (entry, label) in enumerate(entries):
        path = root / entry["path"]
        try:
            img = Image.open(path).convert("RGB")
            arr = np.asarray(img).astype(np.float32) / 255.0
            original_bytes = path.read_bytes() if fmt == "jpeg" else path.read_bytes()
            image_input = ImageInput(normalized=arr, original_bytes=original_bytes)
            ctx = InferContext(
                job_id=f"diag-{i}", model_name="DocTamper/DTD", pipeline=fmt,
                is_compression_history_model=(fmt == "jpeg"),
            )
            t0 = time.time()
            out = adapter.infer(net, image_input, ctx, "cpu")
            dt = time.time() - t0
            scores.append(out.sub_score)
            confidences.append(out.confidence)
            latencies.append(dt)
            labels.append(label)
            print(f"  [{i+1}/{len(entries)}] {entry['path']} label={label} "
                  f"score={out.sub_score:.4f} conf={out.confidence:.4f} ({dt:.1f}s)",
                  flush=True)
        except Exception as e:  # noqa: BLE001 -- diagnostic must not crash on one bad file
            errors.append(f"{entry['path']}: {type(e).__name__}: {e}")
            print(f"  [{i+1}/{len(entries)}] {entry['path']} ERROR: {e}", flush=True)

    n_forged = sum(labels)
    n_authentic = len(labels) - n_forged
    result = {
        "format": fmt,
        "n_forged": n_forged,
        "n_authentic": n_authentic,
        "n_errors": len(errors),
        "errors": errors,
        "auc": _auc(scores, labels) if scores else None,
        "tpr_at_fpr10": _tpr_at_fpr(scores, labels) if scores else None,
        "mean_score_forged": (sum(s for s, l in zip(scores, labels) if l == 1) / n_forged
                               if n_forged else None),
        "mean_score_authentic": (sum(s for s, l in zip(scores, labels) if l == 0) / n_authentic
                                  if n_authentic else None),
        "mean_confidence": sum(confidences) / len(confidences) if confidences else None,
        "latency_p50_s": sorted(latencies)[len(latencies) // 2] if latencies else None,
        "per_doc": [
            {"path": e["path"], "label": l, "score": s, "confidence": c, "latency_s": t}
            for (e, l), s, c, t in zip(entries[:len(scores)], scores, confidences, latencies)
        ],
    }
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-per-class", type=int, default=15)
    ap.add_argument("--checkpoint", default="doctamper_v1_best.pth")
    ap.add_argument("--formats", nargs="+", default=["jpeg", "png"])
    ap.add_argument("--output", type=Path,
                     default=REPO / "eval_results" / "doctamper_v1_fitpool_diagnostic.json")
    args = ap.parse_args()

    os.environ["FDP_DOCTAMPER_CHECKPOINT"] = args.checkpoint

    results = []
    for fmt in args.formats:
        forged, authentic, root = _load_entries(fmt, args.n_per_class)
        print(f"[{fmt}] sample: {len(forged)} forged (text_edit), "
              f"{len(authentic)} authentic", flush=True)
        if not forged or not authentic:
            print(f"[{fmt}] SKIP -- insufficient fit-pool entries", flush=True)
            continue
        results.append(_run_format(fmt, args.n_per_class, root, forged, authentic))

    print("\n" + "=" * 70)
    print(f"{'FORMAT':<8} {'AUC':>6} {'TPR@10%FPR':>11} {'F_mean':>8} {'A_mean':>8} "
          f"{'p50_s':>7} {'errs':>5}")
    print("-" * 70)
    for r in results:
        auc = r["auc"]
        tpr = r["tpr_at_fpr10"]
        print(f"{r['format']:<8} {auc if auc is None else f'{auc:.3f}':>6} "
              f"{tpr if tpr is None else f'{tpr:.3f}':>11} "
              f"{r['mean_score_forged'] or 0:>8.4f} {r['mean_score_authentic'] or 0:>8.4f} "
              f"{r['latency_p50_s'] or 0:>7.1f} {r['n_errors']:>5}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "checkpoint": args.checkpoint,
        "n_per_class": args.n_per_class,
        "stratum": "text_edit vs authentic (doctamper-v1's own validated family)",
        "results": results,
    }, indent=2))
    print(f"\nSaved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
