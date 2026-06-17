# ForensicHub Weight Download Guide

This file documents how to obtain weights for `FDP_MODEL_BACKEND=forensichub`.
**Do not download weights in the sandbox / development environment** — stub mode
is sufficient for all acceptance testing (see ARCHITECTURE.md §0).

---

## Repository

ForensicHub: <https://github.com/scu-zjz/ForensicHub>  
Paper: arXiv:2505.11003 (NeurIPS 2025)

## Prerequisites

```bash
pip install "forensichub @ git+https://github.com/scu-zjz/ForensicHub"
```

GPU with ≥ 16 GB VRAM recommended for the MLLM models (ForgerySleuth, FakeShield).

## Weight download (per model)

Follow the ForensicHub README for each logical model name. Weights are hosted on
HuggingFace and downloaded automatically by ForensicHub on first use, or can be
pre-fetched with:

```bash
python -c "from forensichub import download_weights; download_weights('<model_name>')"
```

Replace `<model_name>` with one of the nine logical names:

| Logical name    | ForensicHub config key | Weight source        |
|-----------------|------------------------|----------------------|
| CAT-Net         | `catnet`               | ForensicHub HF repo  |
| TruFor          | `trufor`               | ForensicHub HF repo  |
| ManTraNet       | `mantranet`            | ForensicHub HF repo  |
| IML-ViT         | `iml_vit`              | ForensicHub HF repo  |
| DocTamper       | `doctamper`            | ForensicHub HF repo  |
| SDiFL           | `sdifl`                | ForensicHub HF repo  |
| ForgerySleuth   | `forgerysleuth`        | ForensicHub HF repo  |
| FakeShield      | `fakeshield`           | ForensicHub HF repo  |
| TextSleuth      | `textsleuth`           | ForensicHub HF repo  |

## Per-model config files

Each logical name maps to a ForensicHub config key (table above) and a YAML file
at `src/fdp/models/configs/<key>.yaml`. These carry the **ForensicHub-side** load
config only (weights repo, MLLM flag, preprocessing notes). The protocol attrs
(`accepts` / `requires_gpu` / `reads_compression_history`) stay in
`registry.py::_MODEL_CONFIGS` — the single source — so the two never drift.

`ForensicHubModel.warmup()` loads and validates this YAML (a missing or malformed
config raises before any GPU work), then loads the weights. Schema:

```yaml
forensichub_key: catnet          # must equal the filename stem
logical_name: "CAT-Net"          # must equal the registry logical name
weights:
  source: huggingface
  repo: scu-zjz/ForensicHub
preprocessing:
  expects_original_bytes: true   # compression-history models (CAT-Net, DocTamper)
runtime:
  mllm: true                     # heavier MLLM models only (ForgerySleuth, etc.)
notes: >
  free-text description
```

## Switching from stub to ForensicHub

```bash
export FDP_MODEL_BACKEND=forensichub
```

The `forensichub.py` wrapper's `warmup()` method loads each model once at GPU
worker boot. No pipeline code changes are needed — the registry swaps the adapter
transparently.

**Boot warmup:** the GPU worker warms all models at startup when
`FDP_WARMUP_ON_BOOT=true` (set on the `worker-gpu` service in
`docker-compose.yml`). A per-model warmup failure is logged and skipped — it does
not crash the worker; an unwarmed model then raises in `infer()`, which the §11
per-module error path catches and degrades gracefully. In stub mode warmup is a
no-op, so the flag is harmless.

## Apple Silicon (M1/M2/M3) — `FDP_MODEL_BACKEND=mps`

A lean direct-PyTorch backend (`src/fdp/models/mps.py`) runs the **six light
CNN/ViT detectors** (CAT-Net, TruFor/Noiseprint++, ManTraNet, IML-ViT,
DocTamper/DTD, SDiFL) on Apple Silicon. The three 7B-class MLLM rationale models
(ForgerySleuth, FakeShield, TextSleuth) do **not** fit a 16 GB unified-memory
budget, so on this backend the registry serves them via the **stub**
(`registry.py::_MODEL_CONFIGS[...]["mps_capable"]`).

### Setup

```bash
pip install -e '.[mps]'         # torch, torchvision, timm, einops, scipy
```

Run the worker/API **host-native** — Docker on macOS has **no Metal passthrough**,
so containers cannot use the GPU:

```bash
FDP_MODEL_BACKEND=mps FDP_CELERY_EAGER=true FDP_STORE_BACKEND=memory \
FDP_BLOB_BACKEND=local PYTORCH_ENABLE_MPS_FALLBACK=1 \
.venv/bin/uvicorn fdp.api.app:app --port 8000
```

### Device selection & the macOS-14 requirement (IMPORTANT)

`mps.resolve_device()` returns `"mps"` when `torch.backends.mps.is_available()`,
else `"cpu"` — the backend always works, GPU or not.

**Current torch builds require macOS 14.0+ for the MPS (GPU) backend.** On
macOS 13.x (Ventura) `is_available()` is `False` and inference runs on the M1
**CPU cores** (functional, slower — fine for document-sized images). To get GPU
acceleration, either:
- **upgrade to macOS 14+ (Sonoma/Sequoia)** — simplest; the installed torch's MPS
  then works on the same M1; or
- use a Python 3.11/3.12 venv with an older torch (≤ 2.3) whose MPS supported
  macOS 12.3+ (only if such wheels are available to you — newer indexes drop them,
  and there are no 3.13 wheels for old torch).

### Weights

Checkpoints live under `FDP_WEIGHTS_DIR` (default `src/fdp/models/weights/`,
git-ignored). Each adapter loads `<weights_dir>/<key>/...`. Sources are per-repo
(no single bundle):

| key (adapter)   | upstream repo            | weights / notes                                  |
|-----------------|--------------------------|--------------------------------------------------|
| `catnet`        | mjkwon2021/CAT-Net       | clone repo to `<weights_dir>/catnet/CAT-Net` (or set `FDP_CATNET_REPO`); checkpoint `CAT_full_v2.pth` (Google Drive); needs `jpegio` for the DCT stream |
| `trufor`        | grip-unina/TruFor        | run the repo's weight-download script            |
| `mantranet`     | (PyTorch port)           | port-specific checkpoint                          |
| `iml_vit`       | SunnyHaze/IML-ViT        | weights on HuggingFace Hub                        |
| `doctamper`     | qcf-568/DocTamper        | checkpoint + needs `jpegio`                       |
| `sdifl`         | SDiFL release            | per-release checkpoint                            |

A model whose adapter is not yet implemented, or whose weights/repo are absent,
raises a clean `RuntimeError` in `warmup()` → caught by the §11 per-module error
path → that model is skipped and the job continues (invariant #7).

## Triton scale-out (documented path, not implemented in v1)

For production scale-out, serve each model via NVIDIA Triton Inference Server
and replace `ForensicHubModel.infer()` with an HTTP call to the Triton endpoint.
This avoids cross-process latency for v1 where all models run in-process.
