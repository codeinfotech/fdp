#!/usr/bin/env python3
"""
Phase 1 diagnostic: per-model AUC / device / latency on forged vs authentic.

Bypasses the API — loads each MPS adapter directly and runs inference on a
sample set, printing a table of {AUC, TPR@FPR10, mean-score(F/A), device, latency}.

Usage:
    python scripts/diagnose_models.py \
        --authentic-dir ~/datasets/cord_images \
        --forged-dir ~/datasets/doctamper_extracted/DocTamper\ FCD/images \
        --n-authentic 20 --n-forged 20 \
        --output eval_results/model_diagnostics.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Add src to sys.path so fdp can be imported without pip install
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

os.environ.setdefault("FDP_MODEL_BACKEND", "mps")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
from PIL import Image

# These five are the mps-capable models
MODEL_NAMES = [
    "CAT-Net",
    "TruFor/Noiseprint++",
    "ManTraNet",
    "IML-ViT",
    "DocTamper/DTD",
]

# Map logical name → format (for building ImageInput)
JPEG_ONLY = {"CAT-Net", "DocTamper/DTD"}


def load_images(directory: Path, n: int, exts=(".jpg", ".jpeg", ".png")) -> list[Path]:
    candidates = []
    for ext in exts:
        candidates.extend(sorted(directory.glob(f"*{ext}")))
    # Pick n smallest by file size to keep inference fast during diagnostics
    candidates.sort(key=lambda p: p.stat().st_size)
    return candidates[:n]


def build_image_input(path: Path, model_name: str):
    """Build an ImageInput from a file path."""
    from fdp.models.base import ImageInput

    raw = path.read_bytes()
    ext = path.suffix.lower().lstrip(".")
    fmt = "jpeg" if ext in ("jpg", "jpeg") else ext

    # Build normalized array (RGB float32 [0,1], always)
    try:
        pil = Image.open(path).convert("RGB")
        arr = np.array(pil, dtype=np.float32) / 255.0
    except Exception as e:
        print(f"  [WARN] PIL open {path.name}: {e}", flush=True)
        return None

    # compression-history models receive normalized=None (they read original_bytes)
    compression_history = model_name in {"CAT-Net", "DocTamper/DTD"}
    return ImageInput(
        original_bytes=raw,
        normalized=None if compression_history else arr,
        true_format=fmt,
    )


def build_infer_context(model_name: str, path: Path):
    from fdp.models.base import InferContext
    compression_history = model_name in {"CAT-Net", "DocTamper/DTD"}
    fmt = "jpeg" if path.suffix.lower().lstrip(".") in ("jpg", "jpeg") else "png"
    pipeline = "jpeg" if fmt == "jpeg" else "png"
    return InferContext(
        job_id="diag",
        model_name=model_name,
        page_index=0,
        pipeline=pipeline,
        is_compression_history_model=compression_history,
    )


def compute_auc(scores_forged: list[float], scores_auth: list[float]) -> float:
    """Mann-Whitney AUC: P(score_forged > score_auth)."""
    if not scores_forged or not scores_auth:
        return float("nan")
    total = len(scores_forged) * len(scores_auth)
    wins = sum(1 for f in scores_forged for a in scores_auth if f > a)
    ties = sum(1 for f in scores_forged for a in scores_auth if f == a)
    return (wins + 0.5 * ties) / total


def tpr_at_fpr(scores_forged, scores_auth, target_fpr=0.10):
    """TPR at the threshold that gives FPR <= target_fpr (uses authentic set)."""
    if not scores_forged or not scores_auth:
        return float("nan")
    thresholds = sorted(set(scores_auth + scores_forged), reverse=True)
    best_tpr = 0.0
    for t in thresholds:
        fpr = sum(1 for s in scores_auth if s >= t) / len(scores_auth)
        tpr = sum(1 for s in scores_forged if s >= t) / len(scores_forged)
        if fpr <= target_fpr:
            best_tpr = tpr
            break
    return best_tpr


def run_model_diagnostic(model_name: str, authentic: list[Path],
                         forged: list[Path]) -> dict:
    from fdp.models.registry import get_model

    print(f"\n{'='*60}", flush=True)
    print(f"  Model: {model_name}", flush=True)

    # Load model
    t_load = time.monotonic()
    try:
        model = get_model(model_name)
        model.warmup()
        load_ms = (time.monotonic() - t_load) * 1000
        # Determine device used
        device = "unknown"
        if hasattr(model, "_device") and model._device:
            device = model._device
        print(f"  Loaded in {load_ms:.0f}ms on device={device}", flush=True)
    except Exception as exc:
        print(f"  LOAD FAILED: {exc}", flush=True)
        return {
            "model": model_name, "status": "load_failed",
            "error": str(exc),
        }

    scores_auth = []
    scores_forged = []
    latencies_ms = []
    errors = 0

    def infer_path(path: Path, label: str) -> float | None:
        img = build_image_input(path, model_name)
        if img is None:
            return None
        ctx = build_infer_context(model_name, path)
        try:
            t0 = time.monotonic()
            out = model.infer(img, ctx)
            lat = (time.monotonic() - t0) * 1000
            latencies_ms.append(lat)
            score = out.sub_score
            print(f"  {label} {path.name}: score={score:.3f} conf={out.confidence:.3f} "
                  f"({lat:.0f}ms)", flush=True)
            return score
        except Exception as exc:
            print(f"  {label} {path.name}: ERROR {exc}", flush=True)
            return None

    print(f"  --- Authentic ---", flush=True)
    for p in authentic:
        s = infer_path(p, "AUTH")
        if s is not None:
            scores_auth.append(s)
        else:
            errors += 1

    print(f"  --- Forged ---", flush=True)
    for p in forged:
        s = infer_path(p, "FORG")
        if s is not None:
            scores_forged.append(s)
        else:
            errors += 1

    auc = compute_auc(scores_forged, scores_auth)
    tpr10 = tpr_at_fpr(scores_forged, scores_auth, target_fpr=0.10)
    mean_f = float(np.mean(scores_forged)) if scores_forged else float("nan")
    mean_a = float(np.mean(scores_auth)) if scores_auth else float("nan")
    p50_lat = float(np.median(latencies_ms)) if latencies_ms else float("nan")
    p95_lat = float(np.percentile(latencies_ms, 95)) if latencies_ms else float("nan")

    verdict = "SALVAGEABLE" if auc >= 0.60 else ("NEEDS-FIX" if auc >= 0.50 else "DROP/FIX")

    print(f"\n  AUC={auc:.3f}  TPR@FPR10={tpr10:.3f}  "
          f"mean_score F={mean_f:.3f} A={mean_a:.3f}  "
          f"latency p50={p50_lat:.0f}ms p95={p95_lat:.0f}ms  verdict={verdict}",
          flush=True)

    return {
        "model": model_name,
        "status": "ok",
        "device": device,
        "load_ms": round(load_ms, 1),
        "auc": round(auc, 4),
        "tpr_at_fpr10": round(tpr10, 4),
        "mean_score_forged": round(mean_f, 4),
        "mean_score_authentic": round(mean_a, 4),
        "separation": round(mean_f - mean_a, 4),
        "latency_p50_ms": round(p50_lat, 1),
        "latency_p95_ms": round(p95_lat, 1),
        "n_forged_ok": len(scores_forged),
        "n_authentic_ok": len(scores_auth),
        "errors": errors,
        "verdict": verdict,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--authentic-dir", default="~/datasets/cord_images")
    p.add_argument("--forged-dir",
                   default="~/datasets/doctamper_extracted/DocTamper FCD/images")
    p.add_argument("--n-authentic", type=int, default=20)
    p.add_argument("--n-forged", type=int, default=20)
    p.add_argument("--models", nargs="+", default=MODEL_NAMES,
                   help="Subset of models to test (default: all 5)")
    p.add_argument("--output", default="eval_results/model_diagnostics.json")
    args = p.parse_args()

    authentic_dir = Path(args.authentic_dir).expanduser()
    forged_dir = Path(args.forged_dir).expanduser()

    authentic = load_images(authentic_dir, args.n_authentic)
    forged = load_images(forged_dir, args.n_forged)

    print(f"Authentic ({len(authentic)}): {[f.name for f in authentic]}")
    print(f"Forged    ({len(forged)}): {[f.name for f in forged]}")

    results = []
    for model_name in args.models:
        r = run_model_diagnostic(model_name, authentic, forged)
        results.append(r)

    print("\n\n" + "="*70)
    print(f"{'MODEL':<25} {'AUC':>6} {'TPR@10%FPR':>11} {'SEP':>6} {'p50ms':>7} {'DEVICE':<8} VERDICT")
    print("-"*70)
    for r in results:
        if r["status"] != "ok":
            print(f"{r['model']:<25}  FAILED: {r.get('error','')[:35]}")
            continue
        print(f"{r['model']:<25} {r['auc']:>6.3f} {r['tpr_at_fpr10']:>11.3f} "
              f"{r['separation']:>6.3f} {r['latency_p50_ms']:>7.0f} "
              f"{r['device']:<8} {r['verdict']}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"results": results}, indent=2))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
