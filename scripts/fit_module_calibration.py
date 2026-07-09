#!/usr/bin/env python3
"""
Fit per-module calibration curves from eval result JSON(s).

The DocForge-Bench calibration gap: a module like jpeg.doctamper may fire 0.90
on forged AND authentic documents — meaning its sub_score carries no useful
information about forgery probability when taken at face value. Isotonic (PAVA)
regression maps sub_score → P(forged | sub_score), using the actual labels from
your eval data. A module that fires identically on both classes collapses toward
the base rate. A module that discriminates sharpens into a proper probability.

Output is YAML ready to copy into `src/fdp/synthesis/module_calibration.yaml`
or referenced via `--output`. Feed it to the pipeline via
`FusionConfig.module_calibration_path` (see synthesis/weights.py).

Usage:
  # Fit on calibration split, print to stdout:
  python scripts/fit_module_calibration.py --eval-json eval_results/eval_calib_*.json

  # Write YAML and print stats:
  python scripts/fit_module_calibration.py \\
      --eval-json eval_results/eval_calib_*.json \\
      --output src/fdp/synthesis/module_calibration.yaml \\
      --bins 8

The output YAML has one key per module with a list of [raw_score, calibrated] pairs.
The synthesis pipeline applies piecewise-linear interpolation (same as calibration.py).
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path


def _pava(ys: list[float], ws: list[float] | None = None) -> list[float]:
    """Pool-adjacent-violators → monotone non-decreasing fit of ys, weighted."""
    y = list(ys)
    w = list(ws) if ws else [1.0] * len(y)
    i = 0
    while i < len(y) - 1:
        if y[i] > y[i + 1]:
            new_y = (y[i] * w[i] + y[i + 1] * w[i + 1]) / (w[i] + w[i + 1])
            y[i] = new_y
            w[i] += w[i + 1]
            del y[i + 1], w[i + 1]
            if i > 0:
                i -= 1
        else:
            i += 1
    return y


def _fit_points(pairs: list[tuple[float, int]], bins: int) -> tuple[list[list[float]], float, float]:
    """Isotonic (quantile-binned PAVA) fit → (control points, P_low, P_high)."""
    n = len(pairs)
    n_forged = sum(l for _, l in pairs)
    base_rate = n_forged / n if n > 0 else 0.5
    pairs = sorted(pairs, key=lambda t: t[0])

    bin_x: list[float] = []
    bin_y: list[float] = []
    bin_w: list[float] = []
    for b in range(bins):
        lo = int(b * n / bins)
        hi = int((b + 1) * n / bins)
        chunk = pairs[lo:hi]
        if not chunk:
            continue
        bin_x.append(sum(s for s, _ in chunk) / len(chunk))
        bin_y.append(sum(l for _, l in chunk) / len(chunk))
        bin_w.append(len(chunk))

    mono = _pava(bin_y, bin_w)
    points: list[list[float]] = [[0.0, 0.0]]
    for x, y in zip(bin_x, mono[: len(bin_x)]):
        points.append([round(x, 3), round(min(y, 0.95), 3)])
    points.append([1.0, round(min(max(mono[-1] if mono else base_rate, base_rate), 0.95), 3)])
    return points, (mono[0] if mono else base_rate), (mono[-1] if mono else base_rate)


def _load_pairs(
    eval_jsons: list[str], by_source: bool = False
) -> tuple[dict, int, int]:
    """Collect (sub_score, label) pairs per module (or per (source_class, module)).

    Returns (pairs, total_docs, n_files). When by_source, the top-level dict is
    keyed by source_class → {module: [(score, label), ...]} (docs whose
    source_class is null are skipped — they can only inform the global fit).
    """
    paths: list[str] = []
    for pat in eval_jsons:
        paths.extend(glob.glob(pat))
    if not paths:
        raise SystemExit(f"No JSON files matched: {eval_jsons}")

    # HARD RULE: documents in the locked benchmark are never fit on.
    from benchmark_guard import assert_fit_pool_disjoint

    pairs: dict = defaultdict(lambda: defaultdict(list)) if by_source else defaultdict(list)
    total_docs = 0
    for p in paths:
        data = json.loads(Path(p).read_text())
        assert_fit_pool_disjoint(data.get("per_document", []),
                                 context=f"fit_module_calibration({p})")
        for doc in data.get("per_document", []):
            total_docs += 1
            label = 1 if doc.get("is_forged") else 0
            src = doc.get("source_class")
            for mod in doc.get("modules") or []:
                name = mod.get("module", "")
                score = mod.get("sub_score")
                if not name or score is None:
                    continue
                if by_source:
                    if src is None:
                        continue
                    pairs[src][name].append((float(score), label))
                else:
                    pairs[name].append((float(score), label))
    return pairs, total_docs, len(paths)


def fit_module_calibration(
    eval_jsons: list[str],
    bins: int = 8,
    min_samples: int = 5,
) -> dict[str, list[list[float]]]:
    """Return {module_key: [[raw, calibrated], ...]} control points."""
    module_pairs, total_docs, n_files = _load_pairs(eval_jsons)

    print(f"Loaded {total_docs} documents from {n_files} eval file(s)")
    print(f"Found {len(module_pairs)} module keys\n")

    curves: dict[str, list[list[float]]] = {}

    for mod_name, pairs in sorted(module_pairs.items()):
        n = len(pairs)
        n_forged = sum(l for _, l in pairs)
        n_auth = n - n_forged
        if n < min_samples:
            print(f"  {mod_name:<40} skip: only {n} samples (< {min_samples})")
            continue

        points, low_p, high_p = _fit_points(pairs, bins)
        curves[mod_name] = points

        base_rate = n_forged / n if n > 0 else 0.5
        delta = high_p - low_p
        disc = "discriminating" if delta > 0.1 else ("weak" if delta > 0.03 else "NONE — collapses to base rate")
        print(
            f"  {mod_name:<40}  n={n:>5}  F={n_forged:>4}  A={n_auth:>4}  "
            f"base={base_rate:.2f}  P(low)={low_p:.3f}  P(high)={high_p:.3f}  [{disc}]"
        )

    return curves


def fit_source_calibration(
    eval_jsons: list[str],
    modules: set[str] | None = None,
    bins: int = 8,
    min_samples: int = 5,
) -> dict[str, dict[str, list[list[float]]]]:
    """Return {source_class: {module: [[raw, calibrated], ...]}} (ROADMAP B3).

    Only `modules` (if given) are fit per-source — everything else keeps its
    global curve, so a source block is a targeted override, not a wholesale
    re-fit. A (source_class, module) group below min_samples is skipped (that
    pair falls back to the global curve at lookup).
    """
    by_source, total_docs, n_files = _load_pairs(eval_jsons, by_source=True)

    print(f"Loaded {total_docs} documents from {n_files} eval file(s)")
    print(f"Source classes: {sorted(by_source)}\n")

    out: dict[str, dict[str, list[list[float]]]] = {}
    for src in sorted(by_source):
        for mod_name, pairs in sorted(by_source[src].items()):
            if modules is not None and mod_name not in modules:
                continue
            n = len(pairs)
            n_forged = sum(l for _, l in pairs)
            n_auth = n - n_forged
            if n < min_samples:
                print(f"  {src:<16} {mod_name:<28} skip: only {n} samples")
                continue
            points, low_p, high_p = _fit_points(pairs, bins)
            out.setdefault(src, {})[mod_name] = points
            base_rate = n_forged / n if n > 0 else 0.5
            delta = high_p - low_p
            disc = "discriminating" if delta > 0.1 else ("weak" if delta > 0.03 else "base-rate")
            print(
                f"  {src:<16} {mod_name:<28}  n={n:>4}  F={n_forged:>3}  A={n_auth:>3}  "
                f"base={base_rate:.2f}  P(low)={low_p:.3f}  P(high)={high_p:.3f}  [{disc}]"
            )
    return out


def _to_yaml(curves: dict[str, list[list[float]]]) -> str:
    lines = [
        "# Per-module isotonic calibration curves (auto-generated by fit_module_calibration.py).",
        "# Each entry: [raw_sub_score, P(forged | raw_sub_score)].",
        "# Generated by isotonic regression on your eval data — do not hand-edit.",
        "# Re-generate after any significant data distribution change.",
        "module_curves:",
    ]
    for mod, pts in sorted(curves.items()):
        lines.append(f"  {mod}:")
        for x, y in pts:
            lines.append(f"    - [{x:.3f}, {y:.3f}]")
    return "\n".join(lines) + "\n"


def _source_to_yaml(source_curves: dict[str, dict[str, list[list[float]]]]) -> str:
    """Emit a `source_curves:` block (ROADMAP B3) for module_calibration.yaml."""
    lines = [
        "# Source-conditioned calibration (ROADMAP B3), generated by",
        "# fit_module_calibration.py --by-source. Keyed source_class → module → curve;",
        "# looked up BEFORE module_curves, falls back to it when a pair is absent.",
        "source_curves:",
    ]
    for src in sorted(source_curves):
        lines.append(f"  {src}:")
        for mod, pts in sorted(source_curves[src].items()):
            lines.append(f"    {mod}:")
            for x, y in pts:
                lines.append(f"      - [{x:.3f}, {y:.3f}]")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-json", nargs="+", required=True)
    ap.add_argument("--bins", type=int, default=8,
                    help="Quantile bins per module (default 8)")
    ap.add_argument("--min-samples", type=int, default=5,
                    help="Skip modules with fewer samples (default 5)")
    ap.add_argument("--by-source", action="store_true",
                    help="ROADMAP B3: fit per-(source_class, module) and emit a "
                         "source_curves: block instead of module_curves:")
    ap.add_argument("--modules", nargs="*", default=None,
                    help="With --by-source: only fit these modules per-source "
                         "(others keep their global curve).")
    ap.add_argument("--output", type=Path, default=None,
                    help="Write YAML here (default: stdout only)")
    args = ap.parse_args()

    if args.by_source:
        source_curves = fit_source_calibration(
            args.eval_json,
            modules=set(args.modules) if args.modules else None,
            bins=args.bins, min_samples=args.min_samples,
        )
        yaml_text = _source_to_yaml(source_curves)
    else:
        curves = fit_module_calibration(args.eval_json, bins=args.bins,
                                        min_samples=args.min_samples)
        yaml_text = _to_yaml(curves)
    print("\n" + yaml_text)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(yaml_text)
        print(f"Written to {args.output}")


if __name__ == "__main__":
    main()
