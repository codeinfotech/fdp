#!/usr/bin/env python
"""Collect RAW png.noise_residual scores over the FIT POOL (ROADMAP B4).

Runs the module exactly as the PNG pipeline does (including the sensor-guard
confidence scale) on fit-pool PNG documents, and writes a standard eval JSON
(`per_document` with `sha256`) that fit_module_calibration.py can consume —
the benchmark guard verifies at fit time that every document is fit-pool side.

B4 semantics: noise_residual is calibrated as a COPY-MOVE / SPLICE specialist
(training plan §4 option (a) — the module's physics: a spliced/cloned patch
carries a foreign noise floor; text-edit and inpaint disturb global noise far
less and belong to other detectors). So positives here are the copy_move and
splice families ONLY; text_edit/inpaint positives are excluded from the fit.

Usage:
  .venv/bin/python scripts/collect_noise_residual_fitpool.py \
      [--output eval_results/fitpool_noise_residual.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FIT_POOL = REPO / "eval_results" / "locked_benchmark" / "fit_pool.json"

SPECIALIST_FAMILIES = {"copy_move", "splice"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path,
                    default=REPO / "eval_results" / "fitpool_noise_residual.json")
    args = ap.parse_args()

    sys.path.insert(0, str(REPO / "src"))
    from fdp.pipelines.common.context import PipelineContext
    from fdp.pipelines.png import noise_residual
    from fdp.pipelines.png.sensor_guard import (
        NO_SENSOR_CONFIDENCE_SCALE,
        is_no_sensor_class,
    )

    pool = json.loads(FIT_POOL.read_text())
    root = Path(pool["dataset_root"]).expanduser()
    docs = [
        e for e in pool["entries"]
        if e["format"] == "png"
        and (e["label"] == "authentic" or e["family"] in SPECIALIST_FAMILIES)
    ]
    excluded = [e for e in pool["entries"]
                if e["format"] == "png" and e["label"] == "forged"
                and e["family"] not in SPECIALIST_FAMILIES]

    per_document: list[dict] = []
    t0 = time.time()
    for e in docs:
        p = root / e["path"]
        if not p.exists():
            continue
        data = p.read_bytes()
        ctx = PipelineContext(job_id="fit", page_index=0, source_kind="native_image")
        scale = NO_SENSOR_CONFIDENCE_SCALE if is_no_sensor_class(data) else 1.0
        r = noise_residual.run(data, ctx, scale)
        per_document.append({
            "filename": Path(e["path"]).name,
            "sha256": e["sha256"],
            "is_forged": e["label"] == "forged",
            "family": e["family"],
            "modules": [{
                "module": r.module,
                "sub_score": r.sub_score,
                "confidence": r.confidence,
                "error": r.error,
            }],
        })

    n_pos = sum(1 for d in per_document if d["is_forged"])
    out = {
        "note": ("B4 fit data: png.noise_residual raw scores, FIT POOL only. "
                 "Positives = copy_move+splice specialist families; "
                 f"{len(excluded)} text_edit/inpaint positives excluded by design."),
        "n_forged": n_pos,
        "n_authentic": len(per_document) - n_pos,
        "per_document": per_document,
    }
    args.output.write_text(json.dumps(out, indent=1) + "\n")

    pos = sorted(d["modules"][0]["sub_score"] for d in per_document if d["is_forged"])
    neg = sorted(d["modules"][0]["sub_score"] for d in per_document if not d["is_forged"])
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0  # noqa: E731
    print(f"{len(per_document)} docs ({n_pos}F/{len(per_document)-n_pos}A) "
          f"in {time.time()-t0:.0f}s -> {args.output}")
    print(f"raw score: forged mean={mean(pos):.3f}  authentic mean={mean(neg):.3f}  "
          f"sep={mean(pos)-mean(neg):+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
