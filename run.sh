#!/usr/bin/env bash
# Launch the FDP API on ONE port that handles all three formats (PDF + JPEG + PNG).
#
# Why this script exists: the app needs a single Python env with BOTH the image
# stack (torch/torchvision/jpegio) AND pikepdf. That env is the project's
# unified `.venv` (repo root, CPython 3.13.5) — see docs/audit/ENVIRONMENT.md.
# The anaconda env predates that unification and is no longer used here.
# /opt/homebrew/bin is appended to PATH so the modules find the `exiftool` and
# `pdfsig` CLIs at call time (EXIF + PDF-signature checks) — they degrade
# gracefully if absent.
#
# Usage:  ./run.sh            (real models on Apple Silicon CPU/MPS, port 8077)
#         PORT=9000 ./run.sh  (override port)
set -euo pipefail

cd "$(dirname "$0")"

PORT="${PORT:-8077}"
PYTHON="$(dirname "$0")/.venv/bin/python3"

# Free the port if a previous instance is still bound.
if lsof -ti:"$PORT" >/dev/null 2>&1; then
  echo "port $PORT busy — stopping the old instance"
  lsof -ti:"$PORT" | xargs kill -9 2>/dev/null || true
  sleep 1
fi

export FDP_MODEL_BACKEND="${FDP_MODEL_BACKEND:-mps}"   # real weights; stub for no-GPU demo
export FDP_CELERY_EAGER=true        # run pipeline inline (no separate worker)
export FDP_STORE_BACKEND=memory     # no postgres needed
export FDP_BLOB_BACKEND=local       # no S3/MinIO needed
export FDP_WARMUP_ON_BOOT=true      # load the 5 light models at startup (~60s)
export FDP_MODEL_TIMEOUT_S=120      # per-module (neural) timeout
export FDP_CPU_MODULE_TIMEOUT_S=120 # per-module (classical) timeout, added 2026-07-17 —
                                    # classical modules had NO ceiling before this; see
                                    # docs/audit/ENVIRONMENT.md / the regions_from_mask fix.
export FDP_TRUFOR_MAX_EDGE=512      # 512px balances quality vs speed on MPS (~20s vs 60s@768)
export FDP_CATNET_MAX_EDGE=640      # cap CAT-Net input long edge; HRNet runs at 1/4 res
                                    # so 4K → 756×1008 HRNet tensor = OOM/timeout territory.
export FDP_DOCTAMPER_MAX_EDGE=1024  # DocTamper's tile grid is uncapped by default (matches
                                    # its checkpoint's disclosed contract) — a 300-dpi scan
                                    # runs 60+ tile-forwards/page on CPU otherwise; cap for
                                    # demo latency. Governance/eval runs should override to
                                    # unset (empty string) to match the disclosed contract.
export FDP_SKIP_MODULES=jpeg.mantranet,png.mantranet,jpeg.jpeg_ghost,jpeg.bag
                                    # mantranet: AUC 0.22, CPU-only, 40s/img wasted.
                                    # jpeg_ghost: solo AUC 0.347 (below chance standalone).
                                    # bag: the single most expensive classical module
                                    # (~15-18s/page even after the regions_from_mask fix).
                                    # Demo-speed knob only — governance/benchmark runs
                                    # ignore this var entirely (run_benchmark.py and the
                                    # fitpool collectors explicitly clear it; see their
                                    # 2026-07-17 isolation guards).
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONPATH=src
export PATH="$PATH:/opt/homebrew/bin"

echo "FDP starting on http://127.0.0.1:$PORT  (backend=$FDP_MODEL_BACKEND)"
echo "warming models — first request accepted in ~60s…"
exec "$PYTHON" -m uvicorn fdp.api.app:app --port "$PORT" --log-level warning
