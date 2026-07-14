#!/usr/bin/env python3
"""
Authority report — measurement gates authority.

Best-in-class practice: a detector earns its scoring weight by MEASURED
performance (including a low false-positive rate on the benign set), not by
assertion. This tool joins each module's measured FPR/TPR (from an eval JSON's
module_metrics — run the eval with a benign/authentic negative set first) against
its weight in synthesis/weights.yaml, and flags any module that is weighted
heavily yet false-positives often: a candidate to demote to supporting-only until
it clears the bar.

Usage:
  python scripts/authority_report.py --eval-json eval_results/<run>.json \
      [--weights src/fdp/synthesis/weights.yaml] [--max-fp 0.10]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Module → forgery_method (the weights.yaml key), so a module's measured FPR can
# be read against the weight that governs its influence in fusion.
_MODULE_METHOD = {
    "jpeg.ela": "Direct pixel edit + re-save",
    "jpeg.adq": "Splicing", "jpeg.nadq": "Splicing", "jpeg.bag": "Splicing",
    "jpeg.jpeg_ghost": "Direct pixel edit + re-save",
    "jpeg.catnet": "Direct pixel edit + re-save",
    "jpeg.doctamper": "Tampered text in document JPEG",
    "jpeg.mantranet": "Copy-move",
    "jpeg.trufor": "Recompression laundering",
    "jpeg.exif_metadata": "EXIF metadata forgery",
    "png.noise_residual": "Splicing", "png.prnu_noiseprint": "Splicing",
    "png.copy_move": "Copy-move", "png.iml_vit": "Copy-move",
    "png.inpainting": "Object removal + background cloning",
    "png.cfa_trufor": "CFA / Bayer pattern disruption",
    "png.doctamper_textsleuth": "Tampered text in document PNG",
    "png.chunk_metadata": "PNG metadata / chunk tampering",
}


def _load_weights(path: Path) -> dict:
    try:
        import yaml
        return yaml.safe_load(path.read_text()).get("method_weights", {})
    except Exception as exc:  # noqa: BLE001
        print(f"(could not read weights: {exc})")
        return {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-json", type=Path, required=True)
    ap.add_argument("--weights", type=Path,
                    default=Path("src/fdp/synthesis/weights.yaml"))
    ap.add_argument("--max-fp", type=float, default=0.10,
                    help="benign false-positive rate above which a weighted module is flagged")
    args = ap.parse_args()

    data = json.loads(args.eval_json.read_text())
    module_metrics = data.get("module_metrics", {})
    weights = _load_weights(args.weights)
    default_w = 0.8

    if not any(m.get("fpr") is not None for m in module_metrics.values()):
        print("WARNING: no FPR in module_metrics — run the eval WITH an authentic/"
              "benign negative set (e.g. scripts/make_benign_set.py) so FPR is defined.\n")

    print(f"{'module':28s} {'method':34s} {'weight':>6s} {'TPR':>6s} {'FPR':>6s}  verdict")
    print("-" * 92)
    flagged = []
    for module, m in sorted(module_metrics.items()):
        method = _MODULE_METHOD.get(module, "?")
        weight = weights.get(method, default_w)
        tpr = m.get("tpr")
        fpr = m.get("fpr")
        verdict = "ok"
        if fpr is not None and fpr > args.max_fp and weight >= 1.0:
            verdict = "DEMOTE (high FP, high weight)"
            flagged.append(module)
        elif fpr is not None and fpr > args.max_fp:
            verdict = "watch (high FP)"
        tpr_s = f"{tpr:.2f}" if tpr is not None else "  -"
        fpr_s = f"{fpr:.2f}" if fpr is not None else "  -"
        print(f"{module:28s} {method:34s} {weight:6.2f} {tpr_s:>6s} {fpr_s:>6s}  {verdict}")

    print("\n" + (f"{len(flagged)} module(s) flagged for demotion: {flagged}"
                  if flagged else "no modules exceed the authority bar"))


if __name__ == "__main__":
    main()
