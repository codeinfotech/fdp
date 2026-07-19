#!/usr/bin/env python
"""Collect RAW PNG module sub_scores over the FIT POOL (ROADMAP B3, Case 2).

Runs the full PNG pipeline (run_png_cpu + run_png_neural) on every PNG document
in the disjoint fit pool and writes a standard eval JSON (`per_document` with
`sha256`, `is_forged`, the runtime `source_class`, and per-module RAW
sub_scores) that fit_module_calibration.py --by-source can consume for
source-conditioned PNG calibration. The benchmark guard verifies at fit time
that every document is fit-pool side (never a locked-benchmark doc).

This is the PNG analog of collect_jpeg_fitpool.py. It dumps ALL PNG modules (not
just noise_residual, which collect_noise_residual_fitpool.py handles as a
copy-move/splice SPECIALIST for B4) so the source-aware fit can target the
nonzero-weight PNG modules the below-chance diagnosis named — chunk_metadata
(weight 0.8) above all — per {png_sensor, png_no_sensor}.

Backend defaults to "stub" (deterministic, weight-free — the original
behavior). Pass --backend mps to score with real checkpoints instead, e.g. to
calibrate a real DocTamper/C2 checkpoint once it clears its go/no-go
diagnostic (ROADMAP's doctamper-v1 part 2 flagged this as the prerequisite:
"the collector scripts need a real-backend mode added first"). Real-backend
CPU inference over ~400+ fit-pool PNGs is slow, so this supports --resume:
partial output already on disk is loaded and documents already scored (by
sha256, matching backend) are skipped, and progress is flushed to --output
every --flush-every documents so a killed run loses at most one batch.

Usage:
  .venv/bin/python scripts/collect_png_fitpool.py \
      [--output eval_results/fitpool_png_modules.json]
  .venv/bin/python scripts/collect_png_fitpool.py --backend mps --resume \
      [--flush-every 20]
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


def _load_resume_state(output: Path, backend: str) -> tuple[list[dict], set[str]]:
    """Load a partial output file for --resume, only if it matches this backend."""
    if not output.exists():
        return [], set()
    try:
        existing = json.loads(output.read_text())
    except (json.JSONDecodeError, OSError):
        return [], set()
    if existing.get("backend", "stub") != backend:
        print(f"  --resume: existing {output} was collected with backend="
              f"{existing.get('backend', 'stub')!r}, not {backend!r} — ignoring",
              file=sys.stderr)
        return [], set()
    per_document = existing.get("per_document", [])
    done = {d["sha256"] for d in per_document}
    print(f"  --resume: {len(done)} docs already scored in {output}", file=sys.stderr)
    return per_document, done


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path,
                    default=REPO / "eval_results" / "fitpool_png_modules.json")
    ap.add_argument("--cpu-only", action="store_true",
                    help="Skip the (weight-0 under stub) neural PNG modules; collect "
                         "only the CPU modules — chunk_metadata (w0.8) and "
                         "noise_residual (w0.4) are the ONLY nonzero-weight PNG "
                         "modules under stub, so this captures everything B3 "
                         "source-calibration can act on, faster and lighter. Not "
                         "recommended with --backend mps, since that's the whole "
                         "point of scoring real neural modules.")
    ap.add_argument("--backend", default="stub", choices=["stub", "mps", "forensichub"],
                    help="FDP_MODEL_BACKEND to score with (default: stub, "
                         "deterministic/weight-free).")
    ap.add_argument("--resume", action="store_true",
                    help="Skip documents already present in --output (matched by "
                         "sha256), for resuming a real-backend run after a kill.")
    ap.add_argument("--flush-every", type=int, default=20,
                    help="Write --output after every N newly-scored documents "
                         "(default: 20). Lower for slower real-backend runs.")
    args = ap.parse_args()

    os.environ["FDP_MODEL_BACKEND"] = args.backend
    # Fit-pool numbers feed calibration fitting — a demo-mode FDP_SKIP_MODULES
    # or a lowered FDP_CPU_MODULE_TIMEOUT_S leaking in from the calling shell
    # would silently change which detectors contribute (see run_benchmark.py's
    # matching guard, added 2026-07-17 for the same reason).
    os.environ.pop("FDP_SKIP_MODULES", None)
    os.environ.pop("FDP_CPU_MODULE_TIMEOUT_S", None)
    sys.path.insert(0, str(REPO / "src"))
    from fdp.pipelines.common.context import PipelineContext
    from fdp.pipelines.common.source_class import source_class_for
    from fdp.pipelines.png import run_png_cpu, run_png_neural

    pool = json.loads(FIT_POOL.read_text())
    root = Path(pool["dataset_root"]).expanduser()
    docs = [e for e in pool["entries"] if e["format"] == "png"]

    per_document, done = (_load_resume_state(args.output, args.backend)
                           if args.resume else ([], set()))

    def _flush() -> None:
        n_pos = sum(1 for d in per_document if d["is_forged"])
        out = {
            "note": ("B3 Case 2 fit data: RAW PNG module sub_scores + runtime "
                     "source_class, FIT POOL only. Input to "
                     "fit_module_calibration.py --by-source."),
            "backend": args.backend,
            "n_forged": n_pos,
            "n_authentic": len(per_document) - n_pos,
            "per_document": per_document,
        }
        args.output.write_text(json.dumps(out, indent=1) + "\n")

    t0 = time.time()
    n_new = 0
    for i, e in enumerate(docs):
        if e["sha256"] in done:
            continue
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
        n_new += 1
        if n_new % max(1, args.flush_every) == 0:
            _flush()
            print(f"  {len(per_document)}/{len(docs)} ({time.time() - t0:.0f}s, "
                  f"{n_new} new this run)", file=sys.stderr)

    _flush()
    n_pos = sum(1 for d in per_document if d["is_forged"])
    print(f"{len(per_document)} docs ({n_pos}F/{len(per_document) - n_pos}A) "
          f"in {time.time() - t0:.0f}s ({n_new} new this run) -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
