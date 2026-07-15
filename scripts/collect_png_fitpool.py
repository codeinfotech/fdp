#!/usr/bin/env python
"""Collect RAW PNG module sub_scores over the FIT POOL (ROADMAP B3, Case 2).

Runs the full PNG pipeline (run_png_cpu + run_png_neural, stub backend so it is
deterministic and weight-free) on every PNG document in the disjoint fit pool and
writes a standard eval JSON (`per_document` with `sha256`, `is_forged`, the
runtime `source_class`, and per-module RAW sub_scores) that
fit_module_calibration.py --by-source can consume for source-conditioned PNG
calibration. The benchmark guard verifies at fit time that every document is
fit-pool side (never a locked-benchmark doc).

This is the PNG analog of collect_jpeg_fitpool.py. It dumps ALL PNG modules (not
just noise_residual, which collect_noise_residual_fitpool.py handles as a
copy-move/splice SPECIALIST for B4) so the source-aware fit can target the
nonzero-weight PNG modules the below-chance diagnosis named — chunk_metadata
(weight 0.8) above all — per {png_sensor, png_no_sensor}.

Usage:
  .venv/bin/python scripts/collect_png_fitpool.py \
      [--output eval_results/fitpool_png_modules.json]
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
                    default=REPO / "eval_results" / "fitpool_png_modules.json")
    ap.add_argument("--cpu-only", action="store_true",
                    help="Skip the (weight-0) neural PNG stub modules; collect only "
                         "the CPU modules — chunk_metadata (w0.8) and noise_residual "
                         "(w0.4) are the ONLY nonzero-weight PNG modules, so this "
                         "captures everything B3 source-calibration can act on, "
                         "faster and lighter.")
    args = ap.parse_args()

    os.environ.setdefault("FDP_MODEL_BACKEND", "stub")
    sys.path.insert(0, str(REPO / "src"))
    from fdp.pipelines.common.context import PipelineContext
    from fdp.pipelines.common.source_class import source_class_for
    from fdp.pipelines.png import run_png_cpu, run_png_neural

    pool = json.loads(FIT_POOL.read_text())
    root = Path(pool["dataset_root"]).expanduser()
    docs = [e for e in pool["entries"] if e["format"] == "png"]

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
            mods.extend(run_png_cpu(data, ctx))
        except Exception as exc:  # pragma: no cover — isolate, keep going
            print(f"  cpu fail {e['path']}: {type(exc).__name__}: {exc}", file=sys.stderr)
        if not args.cpu_only:
            try:
                neural, _, _ = run_png_neural(data, ctx)
                mods.extend(neural)
            except Exception as exc:  # pragma: no cover
                print(f"  neural fail {e['path']}: {type(exc).__name__}: {exc}", file=sys.stderr)
        per_document.append({
            "filename": Path(e["path"]).name,
            "sha256": e["sha256"],
            "is_forged": e["label"] == "forged",
            "family": e["family"],
            "source": e["source"],
            "source_class": source_class_for(data, "png"),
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
        "note": ("B3 Case 2 fit data: RAW PNG module sub_scores + runtime "
                 "source_class, FIT POOL only (stub backend, deterministic). "
                 "Input to fit_module_calibration.py --by-source."),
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
