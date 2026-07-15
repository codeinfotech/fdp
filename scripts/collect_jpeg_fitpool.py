#!/usr/bin/env python
"""Collect RAW JPEG module sub_scores over the FIT POOL (ROADMAP B7).

Runs the full JPEG pipeline (run_jpeg_cpu + run_jpeg_neural, stub backend so it
is deterministic and weight-free) on every JPEG document in the disjoint fit
pool, and writes a standard eval JSON (`per_document` with `sha256`, `is_forged`
and per-module RAW sub_scores) that fit_module_calibration.py and
fit_fusion_head.py can consume. The benchmark guard verifies at fit time that
every document is fit-pool side (never a locked-benchmark doc).

The raw (pre-calibration) sub_scores are exactly what the module modules emit;
per-module calibration and the fusion head are applied downstream in synthesis,
so this file is the correct input to *fit* those two layers.

Usage:
  .venv/bin/python scripts/collect_jpeg_fitpool.py \
      [--output eval_results/fitpool_jpeg_modules.json]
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path,
                    default=REPO / "eval_results" / "fitpool_jpeg_modules.json")
    args = ap.parse_args()

    # Deterministic, weight-free scoring — same backend as run_benchmark default.
    os.environ.setdefault("FDP_MODEL_BACKEND", "stub")
    sys.path.insert(0, str(REPO / "src"))
    from fdp.pipelines.common.context import PipelineContext
    from fdp.pipelines.jpeg import run_jpeg_cpu, run_jpeg_neural

    pool = json.loads(FIT_POOL.read_text())
    root = Path(pool["dataset_root"]).expanduser()
    docs = [e for e in pool["entries"] if e["format"] == "jpeg"]

    per_document: list[dict] = []
    t0 = time.time()
    for i, e in enumerate(docs):
        p = root / e["path"]
        if not p.exists():
            continue
        data = p.read_bytes()
        ctx = PipelineContext(job_id="fit", page_index=0, source_kind="native_image")
        mods: list = []
        try:
            mods.extend(run_jpeg_cpu(data, ctx))
        except Exception as exc:  # pragma: no cover — isolate, keep going
            print(f"  cpu fail {e['path']}: {type(exc).__name__}: {exc}", file=sys.stderr)
        try:
            neural, _, _ = run_jpeg_neural(data, ctx)
            mods.extend(neural)
        except Exception as exc:  # pragma: no cover
            print(f"  neural fail {e['path']}: {type(exc).__name__}: {exc}", file=sys.stderr)
        from fdp.pipelines.common.source_class import source_class_for
        per_document.append({
            "filename": Path(e["path"]).name,
            "sha256": e["sha256"],
            "is_forged": e["label"] == "forged",
            "family": e["family"],
            "source": e["source"],
            # Runtime source class (ROADMAP B3) — the SAME helper synthesis uses,
            # so per-source curves are fit on exactly the partition they serve.
            "source_class": source_class_for(data, "jpeg"),
            "modules": [{
                "module": m.module,
                "sub_score": m.sub_score,
                "confidence": m.confidence,
                "error": m.error,
            } for m in mods],
        })
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(docs)} ({time.time() - t0:.0f}s)", file=sys.stderr)

    n_pos = sum(1 for d in per_document if d["is_forged"])
    out = {
        "note": ("B7 fit data: RAW JPEG module sub_scores, FIT POOL only (stub "
                 "backend, deterministic). Input to fit_module_calibration.py "
                 "and fit_fusion_head.py for the ghost/bag joint refit."),
        "n_forged": n_pos,
        "n_authentic": len(per_document) - n_pos,
        "per_document": per_document,
    }
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(per_document)} docs ({n_pos}F/{len(per_document) - n_pos}A) "
          f"in {time.time() - t0:.0f}s -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
