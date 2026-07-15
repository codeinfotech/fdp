#!/usr/bin/env python
"""Evaluate the trained C2 checkpoint against the LOCKED benchmark (ROADMAP C2
acceptance: "real (non-stub) AIGC signal on inpainted docs").

Deliberately lightweight: this scores documents with ONLY the C2 classifier
directly (not through the full 6-model triage->pipeline->synthesis stack),
because a full `run_benchmark.py --backend mps` pass would load and run five
other real neural nets per document on CPU (MPS is unavailable on this
machine -- macOS < 14) and take hours. This script answers the narrower,
faster question that actually gates governance rule 2 for THIS checkpoint:
does it separate forged-inpaint from authentic on data it never trained or
validated on. The full-pipeline A/B (with weights.yaml wired) is a separate,
later step once/if this checkpoint clears this bar.

This is the FIRST and ONLY time this checkpoint touches the locked benchmark
-- pure evaluation, no gradient step, no model selection decision made from
these numbers (model selection/early-stopping already happened against the
fit-pool val split in the training script).

Usage:
  .venv/bin/python scripts/eval_c2_inpaint_classifier.py \
      [--checkpoint src/fdp/models/weights/c2_inpaint/checkpoint.pth]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "eval_results" / "locked_benchmark" / "manifest.json"
DEFAULT_CHECKPOINT = REPO / "src" / "fdp" / "models" / "weights" / "c2_inpaint" / "checkpoint.pth"

sys.path.insert(0, str(REPO / "src"))


def _auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    both = sorted((v, 1) for v in pos) + sorted((v, 0) for v in neg)
    both.sort(key=lambda t: t[0])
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
    return round(u / (n_pos * n_neg), 4)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    import cv2
    import torch

    from fdp.models.c2_net import build_model, preprocess_rgb

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_model()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"loaded checkpoint: epoch={ckpt.get('epoch')} "
          f"fit-pool val_auc={ckpt.get('val_auc'):.4f}")

    manifest = json.loads(MANIFEST.read_text())
    root = Path(manifest["dataset_root"]).expanduser()
    entries = [e for e in manifest["entries"]
               if e["family"] in ("inpaint", "authentic") and e["format"] in ("jpeg", "png")]
    print(f"scoring {len(entries)} locked-benchmark documents "
          f"(inpaint + authentic, jpeg/png only)...")

    by_stratum: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    all_scores: dict[str, list[float]] = defaultdict(list)  # label -> scores
    per_doc: list[dict] = []

    with torch.no_grad():
        for e in entries:
            p = root / e["path"]
            if not p.exists():
                continue
            img_bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img_bgr is None:
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            tensor = preprocess_rgb(img_rgb).unsqueeze(0)
            score = float(torch.sigmoid(model(tensor)).item())
            by_stratum[(e["family"], e["format"], e["source"])].append(score)
            all_scores[e["label"]].append(score)
            per_doc.append({"path": e["path"], "label": e["label"],
                             "family": e["family"], "format": e["format"],
                             "source": e["source"], "score": round(score, 4)})

    pos = all_scores.get("forged", [])
    neg = all_scores.get("authentic", [])
    overall_auc = _auc(pos, neg)
    print(f"\noverall inpaint-vs-authentic AUC (locked benchmark, "
          f"{len(pos)}F/{len(neg)}A): {overall_auc}")

    per_format: dict[str, float | None] = {}
    for fmt in ("jpeg", "png"):
        fpos = [d["score"] for d in per_doc if d["family"] == "inpaint" and d["format"] == fmt]
        fneg = [d["score"] for d in per_doc if d["family"] == "authentic" and d["format"] == fmt]
        per_format[fmt] = _auc(fpos, fneg)
        print(f"  {fmt}: AUC={per_format[fmt]} ({len(fpos)}F/{len(fneg)}A)")

    print("\nby stratum (mean score):")
    for key, scores in sorted(by_stratum.items()):
        print(f"  {key[0]:10s} {key[1]:5s} {key[2]:14s} "
              f"n={len(scores):3d} mean={sum(scores)/len(scores):.3f}")

    result = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_fit_pool_val_auc": ckpt.get("val_auc"),
        "locked_benchmark_overall_auc": overall_auc,
        "locked_benchmark_per_format_auc": per_format,
        "n_forged": len(pos), "n_authentic": len(neg),
        "per_document": per_doc,
    }
    out = args.output or (REPO / "eval_results" / "locked_benchmark" / "results_c2_inpaint_classifier.json")
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
