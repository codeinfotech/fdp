#!/usr/bin/env python3
"""Offline replay of the PNG fusion path to test calibration candidates fast.

Reuses the REAL soft_aggregate/calibrate/band_for from the codebase. Validates
by first reproducing the stored bands with the calibration that was active when
the eval ran (empty PNG curves), then scores candidate PNG curves. PNG-only docs
bypass the JPEG-trained head (head_match=False), so raw_doc_soft = soft_aggregate.
No PNG hard-rule floors fire on these authentic/synthetic-copymove docs.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, "src")
from fdp.synthesis.fusion import soft_aggregate
from fdp.synthesis.calibration import calibrate, band_for
from fdp.synthesis.weights import load_weights
from fdp.synthesis.module_calibration import apply_module_calibration

# module -> forgery_method (only needed when module NOT in module_weights)
METHOD = {
    "png.doctamper_textsleuth": "Tampered text in document PNG",
    "png.chunk_metadata": "PNG metadata / chunk tampering",
    "png.mantranet": "Copy-move",
    "png.inpainting": "AI inpainting / generative fill",
    "common.recapture": "Print-and-rescan laundering",
}

cfg = load_weights()
CURVE = cfg.calibration_curve
TAU_LO, TAU_HI = 0.30, 0.65


def enrich(modules):
    out = []
    for m in modules:
        mm = dict(m)
        mm.setdefault("forgery_method", METHOD.get(m.get("module", ""), ""))
        out.append(mm)
    return out


def score_doc(modules, png_curves):
    mods = enrich(modules)
    cal = apply_module_calibration(mods, png_curves) if png_curves else mods
    raw_soft, _ = soft_aggregate(cal, cfg)
    risk = calibrate(raw_soft, CURVE)
    band = band_for(risk, TAU_LO, TAU_HI)
    return raw_soft, risk, band


def evaluate(docs, png_curves, label):
    F = [d for d in docs if d.get("is_forged")]
    A = [d for d in docs if not d.get("is_forged")]
    def flagged(d):
        _, _, b = score_doc(d["modules"], png_curves)
        return b in ("review", "likely_forged")
    rec = sum(1 for d in F if flagged(d)) / len(F) if F else 0
    fpr = sum(1 for d in A if flagged(d)) / len(A) if A else 0
    a_risks = sorted(round(score_doc(d["modules"], png_curves)[1], 2) for d in A)
    print(f"{label:<34} recall={rec:5.0%}  FPR={fpr:5.0%}  auth_risk={a_risks}")
    return rec, fpr


def main():
    png = json.load(open("eval_results/eval_mixed_png_20x20.json"))["per_document"]
    import yaml
    combined = yaml.safe_load(open("/tmp/combined_cal.yaml"))["module_curves"]
    png_fit = {k: v for k, v in combined.items() if k.startswith("png.")}

    print("=== VALIDATION: replay with NO png curves must match stored (rec100/FPR100) ===")
    evaluate(png, None, "no-calibration (stored baseline)")

    print("\n=== CANDIDATE A: raw combined-fit png curves ===")
    evaluate(png, png_fit, "combined-fit (overfit)")

    # CANDIDATE B: collapse high-firing non-discriminators to 0.5, keep noise_residual.
    import collections
    fg = collections.defaultdict(list); au = collections.defaultdict(list)
    for d in png:
        tgt = fg if d.get("is_forged") else au
        for m in d["modules"]:
            if m.get("sub_score") is not None:
                tgt[m["module"]].append(float(m["sub_score"]))
    png_b = {}
    for mod in set(list(fg) + list(au)):
        fm = sum(fg[mod]) / len(fg[mod]) if fg[mod] else 0
        am = sum(au[mod]) / len(au[mod]) if au[mod] else 0
        sep = fm - am
        if mod == "png.noise_residual":
            png_b[mod] = png_fit[mod]          # keep discriminator
        elif abs(sep) < 0.05 and am >= 0.4:    # high-firing non-discriminator -> neutralize
            png_b[mod] = [[0.0, 0.0], [round(am, 3), 0.5], [1.0, 0.5]]
        # else: silent -> identity (no curve, contributes raw ~0)
    print("\n=== CANDIDATE B: neutralize high-firing non-discriminators ===")
    for k, v in sorted(png_b.items()):
        print(f"  {k}: {v}")
    print()
    evaluate(png, png_b, "candidate-B")

    # Save candidate B png curves for merge
    json.dump(png_b, open("/tmp/png_curves_B.json", "w"), indent=2)


if __name__ == "__main__":
    main()
