#!/usr/bin/env python3
"""
Fit the conservative calibration curve from held-out REAL eval results.

The shipped calibration_curve in synthesis/weights.yaml is hand-set. Best-in-class
practice (and the DocForge-Bench remedy) is to FIT it on real held-out documents
so the delivered score tracks empirical forgery probability rather than a
benchmark-inflated model score. This tool reads one or more eval JSONs, pairs each
document's PRE-calibration aggregate (`raw_soft`, exposed in the envelope) with its
ground-truth label, and fits a monotone (isotonic, pool-adjacent-violators) curve
of P(forged | raw). Output is ready to paste into weights.yaml.

If `raw_soft` is absent (older eval runs), it falls back to `risk_score` with a
warning — that fits a re-calibration of the delivered score, not the raw domain.

Usage:
  python scripts/fit_calibration.py --eval-json eval_results/*.json [--bins 6]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path


def _pava(xs: list[float], ys: list[float]) -> list[float]:
    """Pool-adjacent-violators → the monotone non-decreasing fit of ys."""
    y = list(ys)
    w = [1.0] * len(y)
    i = 0
    while i < len(y) - 1:
        if y[i] > y[i + 1]:
            # pool i and i+1
            new = (y[i] * w[i] + y[i + 1] * w[i + 1]) / (w[i] + w[i + 1])
            y[i] = new
            w[i] += w[i + 1]
            del y[i + 1]; del w[i + 1]
            if i > 0:
                i -= 1
        else:
            i += 1
    # expand pooled blocks back out is unnecessary for control points; return y
    return y


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-json", nargs="+", required=True,
                    help="eval result JSON file(s); globs allowed")
    ap.add_argument("--bins", type=int, default=6)
    args = ap.parse_args()

    paths: list[str] = []
    for pat in args.eval_json:
        paths.extend(glob.glob(pat))
    # HARD RULE: documents in the locked benchmark are never fit on.
    from benchmark_guard import assert_fit_pool_disjoint

    pairs: list[tuple[float, int]] = []
    used_raw = True
    for p in paths:
        data = json.loads(Path(p).read_text())
        assert_fit_pool_disjoint(data.get("per_document", []),
                                 context=f"fit_calibration({p})")
        for doc in data.get("per_document", []):
            label = 1 if doc.get("is_forged") else 0
            score = doc.get("raw_soft")
            if score is None:
                score = doc.get("risk_score")
                used_raw = False
            if score is not None:
                pairs.append((float(score), label))

    if not pairs:
        raise SystemExit("no (score, label) pairs found in eval JSON(s)")
    if not used_raw:
        print("WARNING: raw_soft absent — fitting on risk_score (re-calibration, "
              "not the raw domain). Re-run evals after exposing raw_soft for a true fit.")

    pairs.sort(key=lambda t: t[0])
    n = len(pairs)
    edges = [pairs[min(int(k * n / args.bins), n - 1)][0] for k in range(args.bins)]
    # Empirical P(forged) per bin.
    bin_x: list[float] = []
    bin_y: list[float] = []
    for b in range(args.bins):
        lo = int(b * n / args.bins)
        hi = int((b + 1) * n / args.bins)
        chunk = pairs[lo:hi]
        if not chunk:
            continue
        bin_x.append(sum(s for s, _ in chunk) / len(chunk))
        bin_y.append(sum(l for _, l in chunk) / len(chunk))

    mono = _pava(bin_x, bin_y)
    # Pin endpoints and keep conservative (never exactly 1.0).
    points = [[0.0, 0.0]]
    for x, y in zip(bin_x, mono[: len(bin_x)]):
        points.append([round(x, 3), round(min(y, 0.95), 3)])
    points.append([1.0, round(min(max(mono[-1] if mono else 0.92, 0.9), 0.95), 3)])

    print(f"\nfit on {n} documents from {len(paths)} eval file(s)"
          f" ({'raw_soft' if used_raw else 'risk_score'} domain)\n")
    print("calibration_curve:")
    for x, y in points:
        print(f"  - [{x:.2f}, {y:.2f}]")


if __name__ == "__main__":
    main()
