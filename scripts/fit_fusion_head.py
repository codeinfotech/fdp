#!/usr/bin/env python3
"""
Fit a learned logistic fusion head from eval result JSON(s).

USER-AUTHORIZED HYBRID: this is a deliberate deviation from the spec's §10.4
"calibrated rule-based fusion" default, approved because per-module calibration
alone does not capture inter-module interactions. The hard rules (signature
ceiling, NPI / arithmetic / co-location floors) are KEPT and applied AFTER the
soft head — the head only replaces the confidence-weighted aggregation step.

The head is a logistic regression over PER-MODULE CALIBRATED sub_scores:
    P(forged) = sigmoid(b₀ + Σ bᵢ · calibrated_score_i)

It is regularised (L2, scikit-learn's LogisticRegression) to prevent
over-fitting on the small calibration set. Coefficients are printed for
auditability — a linear model, not a black box.

Output: synthesis/fusion_head.yaml
    coefficients:              # module → coefficient (inspectable)
      jpeg.doctamper: 3.21
      jpeg.catnet: 0.87
      ...
    intercept: -1.45

The pipeline loads this at startup (weights.py) and enables `use_learned_head`
automatically when the file is present. Delete the file to revert to rule-based.

Usage:
  # Apply module calibration first, then fit the head:
  python scripts/fit_fusion_head.py \\
      --eval-json eval_results/eval_calib_*.json \\
      --module-cal src/fdp/synthesis/module_calibration.yaml \\
      --output src/fdp/synthesis/fusion_head.yaml

  # Dry-run (print only, no write):
  python scripts/fit_fusion_head.py \\
      --eval-json eval_results/eval_calib_*.json

Requires scikit-learn (already in the anaconda env as a transitive dep of
torch/torchvision). Falls back to a simple gradient-descent implementation
if scikit-learn is unavailable.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import yaml


def _interp(x: float, points: list) -> float:
    """Piecewise-linear interpolation through sorted [raw, calibrated] points."""
    if not points:
        return x
    pts = sorted((float(p[0]), float(p[1])) for p in points)
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            if x1 == x0:
                return y1
            t = (x - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return pts[-1][1]


def load_eval_data(
    eval_jsons: list[str],
    module_cal: dict[str, list] | None,
    source_curves: dict[str, dict[str, list]] | None = None,
) -> tuple[list[dict[str, float]], list[int], list[str]]:
    """Load and calibrate per-document module scores.

    Returns (X_dicts, y, all_modules) where X_dicts is a list of per-doc
    {module: calibrated_score} dicts and y is a list of int labels (1=forged).

    `source_curves` (ROADMAP B3, {source_class: {module: curve}}) is applied
    with the SAME precedence as synthesis.module_calibration.apply_module_
    calibration: a doc's `source_class` field selects a source-conditioned
    curve when one exists for (source_class, module); otherwise the global
    `module_cal` curve applies; otherwise the raw score passes through. The
    head must be fit on exactly what synthesis will feed it at inference
    time -- fitting on the global-only curve while synthesis applies a source
    curve at runtime is the B7 root cause (the head compensates for a
    curve output it will never actually see again).
    """
    paths: list[str] = []
    for pat in eval_jsons:
        paths.extend(glob.glob(pat))
    if not paths:
        raise SystemExit(f"No JSON files matched: {eval_jsons}")

    # HARD RULE: documents in the locked benchmark are never fit on.
    from benchmark_guard import assert_fit_pool_disjoint

    all_modules: set[str] = set()
    rows: list[tuple[dict[str, float], int]] = []
    for p in paths:
        data = json.loads(Path(p).read_text())
        assert_fit_pool_disjoint(data.get("per_document", []),
                                 context=f"fit_fusion_head({p})")
        for doc in data.get("per_document", []):
            label = 1 if doc.get("is_forged") else 0
            src = doc.get("source_class")
            scores: dict[str, float] = {}
            for mod in doc.get("modules") or []:
                name = mod.get("module", "")
                raw = float(mod.get("sub_score") or 0.0)
                curve = None
                if source_curves and src is not None:
                    curve = source_curves.get(src, {}).get(name)
                if curve is None:
                    curve = (module_cal or {}).get(name)
                cal = _interp(raw, curve) if curve else raw
                scores[name] = cal
                all_modules.add(name)
            rows.append((scores, label))

    sorted_mods = sorted(all_modules)
    X = [{m: r[0].get(m, 0.0) for m in sorted_mods} for r in rows]
    y = [r[1] for r in rows]
    return X, y, sorted_mods


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _fit_logistic_sgd(
    X: list[dict[str, float]],
    y: list[int],
    modules: list[str],
    C: float = 1.0,
    n_iter: int = 1000,
    lr: float = 0.1,
) -> tuple[dict[str, float], float]:
    """Simple L2-regularised logistic regression via SGD fallback."""
    w = {m: 0.0 for m in modules}
    b = 0.0
    lam = 1.0 / (C * len(X)) if X else 1.0
    for _ in range(n_iter):
        for xi, yi in zip(X, y):
            p = _sigmoid(b + sum(w[m] * xi.get(m, 0.0) for m in modules))
            err = p - yi
            b -= lr * err
            for m in modules:
                w[m] -= lr * (err * xi.get(m, 0.0) + lam * w[m])
    return w, b


def _fit_logistic_nonneg(
    X: list[dict[str, float]],
    y: list[int],
    modules: list[str],
    C: float = 1.0,
) -> tuple[dict[str, float], float]:
    """L2-regularised logistic regression with a NON-NEGATIVITY constraint on
    every detector coefficient (ROADMAP A5/B7): a firing detector is
    one-directional evidence of forgery and must never LOWER fused risk, so a
    negative coefficient (the ghost −1.27 compensation case) is forbidden by
    construction rather than clamped after the fact. The intercept is free.

    scipy L-BFGS-B with bounds [0, ∞) on coefficients, (-∞, ∞) on the intercept.
    Regularisation strength mirrors sklearn's C (λ = 1/(C·N)); the intercept is
    not penalised, matching sklearn's default.
    """
    import numpy as np
    from scipy.optimize import minimize

    Xarr = np.array([[xi.get(m, 0.0) for m in modules] for xi in X], dtype=float)
    yarr = np.array(y, dtype=float)
    n, k = Xarr.shape
    lam = 1.0 / (C * n) if n else 1.0

    def neg_log_lik(theta: np.ndarray) -> tuple[float, np.ndarray]:
        b = theta[0]
        w = theta[1:]
        z = b + Xarr @ w
        # stable log(1+exp(z))
        log1pexp = np.logaddexp(0.0, z)
        nll = float(np.sum(log1pexp - yarr * z))
        nll += 0.5 * lam * float(np.sum(w * w))  # L2 on coeffs only
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - yarr
        grad_b = float(np.sum(err))
        grad_w = Xarr.T @ err + lam * w
        return nll, np.concatenate([[grad_b], grad_w])

    theta0 = np.zeros(k + 1)
    bounds = [(None, None)] + [(0.0, None)] * k  # intercept free, coeffs ≥ 0
    res = minimize(neg_log_lik, theta0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 5000, "ftol": 1e-12, "gtol": 1e-8})
    intercept = float(res.x[0])
    coeffs = {m: float(res.x[1 + i]) for i, m in enumerate(modules)}
    print("  (fitted with scipy L-BFGS-B, non-negativity-constrained coefficients)")
    return coeffs, intercept


def fit_fusion_head(
    X: list[dict[str, float]],
    y: list[int],
    modules: list[str],
    C: float = 1.0,
    non_negative: bool = False,
) -> tuple[dict[str, float], float]:
    """Fit logistic regression.

    non_negative=True (ROADMAP B7) constrains every detector coefficient to
    [0, ∞) via scipy L-BFGS-B. Otherwise use scikit-learn if available, else
    the SGD fallback (both unconstrained).
    """
    if non_negative:
        return _fit_logistic_nonneg(X, y, modules, C=C)
    try:
        from sklearn.linear_model import LogisticRegression
        import numpy as np
        Xarr = np.array([[xi.get(m, 0.0) for m in modules] for xi in X])
        yarr = np.array(y)
        clf = LogisticRegression(C=C, max_iter=1000, solver="lbfgs")
        clf.fit(Xarr, yarr)
        coeffs = {m: float(clf.coef_[0][i]) for i, m in enumerate(modules)}
        intercept = float(clf.intercept_[0])
        print("  (fitted with scikit-learn LogisticRegression)")
    except ImportError:
        print("  (scikit-learn not found — using SGD fallback)")
        coeffs, intercept = _fit_logistic_sgd(X, y, modules, C=C)
    return coeffs, intercept


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-json", nargs="+", required=True)
    ap.add_argument("--module-cal", type=Path, default=None,
                    help="module_calibration.yaml (apply before fitting the head)")
    ap.add_argument("--by-source", action="store_true",
                    help="ROADMAP B3: also apply module_cal's source_curves: "
                         "block (per-doc source_class, same precedence as "
                         "synthesis) -- required whenever module_cal has any "
                         "source_curves entries, or the head is fit on scores "
                         "it will never see at inference time")
    ap.add_argument("--C", type=float, default=1.0,
                    help="Inverse L2 regularisation strength (default 1.0; "
                         "lower → stronger regularisation)")
    ap.add_argument("--non-negative", action="store_true",
                    help="Constrain every detector coefficient to [0, inf) "
                         "(ROADMAP A5/B7: a firing detector must never lower risk)")
    ap.add_argument("--output", type=Path,
                    default=Path("src/fdp/synthesis/fusion_head.yaml"))
    ap.add_argument("--dry-run", action="store_true",
                    help="Print coefficients but do not write YAML")
    args = ap.parse_args()

    # Load module calibration if provided.
    module_cal: dict[str, list] | None = None
    source_curves: dict[str, dict[str, list]] | None = None
    if args.module_cal and args.module_cal.exists():
        with open(args.module_cal) as f:
            raw = yaml.safe_load(f) or {}
        module_cal = raw.get("module_curves")
        print(f"Loaded module calibration for {len(module_cal or {})} modules")
        if args.by_source:
            source_curves = raw.get("source_curves") or {}
            n_src_curves = sum(len(v) for v in source_curves.values())
            print(f"Loaded {n_src_curves} source-conditioned curves across "
                  f"{len(source_curves)} source classes")

    X, y, modules = load_eval_data(args.eval_json, module_cal, source_curves)
    n_forged = sum(y)
    n_auth = len(y) - n_forged
    print(f"Loaded {len(y)} documents ({n_forged} forged, {n_auth} authentic), "
          f"{len(modules)} modules")

    if n_forged == 0 or n_auth == 0:
        raise SystemExit("Need both forged and authentic examples to fit a head.")

    coeffs, intercept = fit_fusion_head(X, y, modules, C=args.C,
                                        non_negative=args.non_negative)

    # Print for auditability (the human-readable chain-of-custody story).
    print(f"\nFusion head (intercept={intercept:.4f}):")
    for m in sorted(modules, key=lambda k: -abs(coeffs.get(k, 0.0))):
        c = coeffs.get(m, 0.0)
        if abs(c) > 0.001:
            print(f"  {m:<45}  {c:+.4f}")

    # Quick train-set accuracy (sanity check, not held-out).
    correct = 0
    for xi, yi in zip(X, y):
        p = _sigmoid(intercept + sum(coeffs.get(m, 0.0) * xi.get(m, 0.0) for m in modules))
        correct += int((p > 0.5) == bool(yi))
    print(f"\nTrain-set accuracy: {correct}/{len(y)} ({correct/len(y):.1%})")

    if args.dry_run:
        print("\n--dry-run: no file written")
        return

    out: dict = {
        "# NOTE": "Generated by fit_fusion_head.py. Delete to revert to rule-based fusion.",
        "# DEVIATION": "User-authorized hybrid (keeps all hard rules); see synthesis/__init__.py.",
        "coefficients": {m: round(c, 6) for m, c in coeffs.items() if abs(c) > 0.001},
        "intercept": round(intercept, 6),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.dump(out, default_flow_style=False, sort_keys=True))
    print(f"\nWritten to {args.output}")


if __name__ == "__main__":
    main()
