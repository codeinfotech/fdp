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

A lean direct-PyTorch backend (`src/fdp/models/mps.py`) runs **five real
CNN/ViT detectors plus the C2 interim inpainting classifier** (ROADMAP C2,
2026-07-15 — an FDP-trained lean CNN in the SDiFL logical-model slot, NOT the
stock SD3-based SDiFL, which still does not fit 16 GB — see below) on Apple
Silicon. The three 7B-class MLLM rationale models (ForgerySleuth, FakeShield,
TextSleuth) do not fit a 16 GB unified-memory budget — the registry serves
them via the stub.

**MPS availability note:** torch 2.2.2 reports `MPS available: True` on macOS
13.6.7 (Ventura). The GPU path works. Older docs saying "macOS 14 required" were
incorrect for this torch version — `resolve_device()` returns `"mps"` on 13.x.

### Setup

```bash
pip install -e '.[mps]'         # torch, torchvision, timm, einops, scipy
```

Run the worker/API **host-native** — Docker on macOS has no Metal passthrough:

```bash
FDP_MODEL_BACKEND=mps FDP_CELERY_EAGER=true FDP_STORE_BACKEND=memory \
FDP_BLOB_BACKEND=local PYTORCH_ENABLE_MPS_FALLBACK=1 \
.venv/bin/uvicorn fdp.api.app:app --port 8000
```

### Weights — step-by-step per model

Checkpoints live under `FDP_WEIGHTS_DIR` (default `src/fdp/models/weights/`,
git-ignored). A model whose weights/repo are absent raises a clean `RuntimeError`
in `warmup()` → §11 per-module error path → that model is skipped, job continues.

---

#### CAT-Net (`catnet`)
**Upstream:** `mjkwon2021/CAT-Net` — IJCV 2022, ~873 MB  
**Status: WORKING** — adapter verified end-to-end on MPS (480×640 pixel mask).

The Google Drive folder is access-restricted to automated tools (gdown, curl,
requests all fail with "Only the owner and editors can download this file"), so
the checkpoint must be fetched **manually via a browser** signed in to a Google
account that has access. No HuggingFace or GitHub Release mirror exists.

**Manual download (browser only):**
1. Open in browser (must be logged in to a Google account that has access):
   `https://drive.google.com/uc?id=1anexqI_JlkO41wx7MgkRLf34VnpIzPw`
   — or the full folder: `https://drive.google.com/drive/folders/1hBEfnFtGG6q_srBHVEmbF3fTq0IhP8jq`
2. If that fails, use Baidu Netdisk (requires Chinese account):
   `https://pan.baidu.com/s/1hecZC0IZXdgh5WRbRoAytQ`  extract code: `ycft`
3. If still blocked, email mjkwon2021@gmail.com with name/institution/purpose.
4. Place the downloaded file at:
   `src/fdp/models/weights/catnet/CAT_full_v2.pth.tar`

**Preprocessing note (handled by the adapter):** CAT-Net's input is
`x = cat(RGB, DCTvol)` — RGB normalized to [-1, 1] (3ch) concatenated with a
21-channel DCT magnitude volume (one-hot over luma coefficient values 0..20),
plus a separate 8×8 luma quantization table. `forward(x, qtable)` splits `x`
back into `x[:, :3]` / `x[:, 3:]`. This is reimplemented in
`models/_jpeg_dct.py::catnet_input_from_jpeg` (reading the original JPEG bytes
via jpegio — invariant #2), because the upstream dataset module imports
`torch_dct` and uses the removed `np.float` alias. The HRNet output (1/4 res)
is bilinearly upsampled to the image size and cropped off the 8-grid pad.

```bash
cd src/fdp/models/weights
mkdir -p catnet && cd catnet
git clone https://github.com/mjkwon2021/CAT-Net   # repo is already cloned if following these steps
# Download CAT_full_v2.pth.tar via browser (see above) and place here:
# weights/catnet/CAT_full_v2.pth.tar
pip install jpegio    # required for DCT bitstream reading
```

Override clone path: `export FDP_CATNET_REPO=/path/to/CAT-Net`

---

#### ManTraNet (`mantranet`)
**Upstream:** `RonyAbecidan/ManTraNet-pytorch` — CVPR 2019, ~1.1 MB (tiny!)

```bash
cd src/fdp/models/weights
mkdir -p mantranet && cd mantranet
git clone https://github.com/RonyAbecidan/ManTraNet-pytorch
# ManTraNet.pth is bundled inside the cloned repo — no separate download needed
```

Verify: `python -c "import sys; sys.path.insert(0,'ManTraNet-pytorch'); from ManTraNet import ManTraNet; print('OK')`

Override clone path: `export FDP_MANTRANET_REPO=/path/to/ManTraNet-pytorch`

---

#### TruFor / Noiseprint++ (`trufor`)
**Upstream:** `grip-unina/TruFor` — CVPR 2023, ~275 MB

```bash
cd src/fdp/models/weights
mkdir -p trufor && cd trufor
git clone https://github.com/grip-unina/TruFor
cd TruFor
pip install -r requirements.txt
# Run once with a dummy image — the repo auto-downloads weights into its weights/ folder:
python trufor_test.py --img /path/to/any/image.jpg
```

Override clone path: `export FDP_TRUFOR_REPO=/path/to/TruFor`

**Note:** The adapter tries `get_model` then `load_model` from `test_trufor.py`.
If the repo uses a different helper name, update `TruForAdapter.load()` in `mps.py`.

---

#### IML-ViT (`iml_vit`)
**Upstream:** `SunnyHaze/IML-ViT` — arXiv:2307.14863, ~340 MB

```bash
cd src/fdp/models/weights
mkdir -p iml_vit && cd iml_vit
git clone https://github.com/SunnyHaze/IML-ViT
pip install -r IML-ViT/requirements.txt
# Download iml-vit_checkpoint.pth from the Google Drive / HuggingFace link in the README
# Place it at: weights/iml_vit/iml-vit_checkpoint.pth
```

Input is zero-padded to 1024×1024 (never resized — resizing corrupts forensic signal).

Override clone path: `export FDP_IMLVIT_REPO=/path/to/IML-ViT`

---

#### DocTamper / DTD (`doctamper`)
**Upstream:** `qcf-568/DocTamper` — CVPR 2023, ~130 MB backbone + 257 MB checkpoint

```bash
cd src/fdp/models/weights
mkdir -p doctamper && cd doctamper
git clone https://github.com/qcf-568/DocTamper
cd DocTamper/models/pths
# Required checkpoints (download from the repo's Google Drive / Releases links):
#   dtd_doctamper.pth   (~257 MB) — main trained checkpoint
#   swin_imagenet.pt    (~187 MB) — Swin-T backbone pretrained on ImageNet
#   vph_imagenet.pt     (~4.8 MB) — VPH backbone pretrained on ImageNet
pip install jpegio segmentation_models_pytorch timm
```

**Compatibility notes** (handled automatically by the adapter):
- The backbone weights (`swin_imagenet.pt`, `vph_imagenet.pt`) were pickled with
  old PyTorch/timm. The adapter backfills missing `GELU.approximate` and
  `DropPath.scale_by_keep` attributes, and provides a standalone SMP-compatible
  `Conv2dReLU` replacement.
- Inference resizes input to **256×256** (Swin block `input_resolution=(32,32)`)
  and nearest-resamples the DCT array to match.
- For JPEG, inference decodes from `original_bytes` (never re-saved) to
  preserve 8×8 DCT block structure — invariant #2.

Override clone path: `export FDP_DOCTAMPER_REPO=/path/to/DocTamper`

---

#### SDiFL (`sdifl`) — served by the C2 interim classifier, not the stock model
The stock SDiFL is built on Stable Diffusion V3 (~2.5 B parameters, ~10 GB at
fp16) and still does **not** fit a 16 GB unified-memory budget — it is never
run in this environment, full stop.

What runs instead, in this logical-model slot, is **the C2 interim
diffusion-inpainting classifier** (ROADMAP C2, `docs/audit/ROADMAP.md`'s
"Forced-review volume" entry / C2 decision note) — a small (~1.1M param)
FDP-trained CNN (`models/c2_net.py`), not a third-party checkpoint, so there
is nothing to download here. Train it:

```bash
.venv/bin/python scripts/train_c2_inpaint_classifier.py
# writes src/fdp/models/weights/c2_inpaint/checkpoint.pth + a .spec.json sidecar
```

**Known limitation:** trained on B2's classical `cv2.INPAINT_TELEA` inpaint
family, not real diffusion output (Photoshop Generative Fill / Gemini /
Stable Diffusion) — an interim proxy per the C2 decision, not the final
signal. A follow-on real-diffusion training-data request to the training
partner (generated on their unconstrained 4060, shipped as a GitHub Release
asset, never a diffusion model hosted on the M1) is the planned path to
close this gap; re-run the training script unchanged once that data lands.

Evaluate against the locked benchmark (lightweight — scores documents with
only this classifier, not the full 6-model pipeline, since a full
`--backend mps` pass on CPU would take hours; see the script's docstring):

```bash
.venv/bin/python scripts/eval_c2_inpaint_classifier.py
```

`mps_capable=True` in the registry as of 2026-07-15 (was `False` — that flag
now describes this classifier's capability, not the stock SDiFL's).

---

#### MLLM rationale models (ForgerySleuth, FakeShield, TextSleuth)
7B-class models, ~14 GB each. Always stub on this backend. No action needed.

---

### Smoke test after setup

```bash
FDP_MODEL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=src python - <<'EOF'
from fdp.models.registry import get_model
for name in ["ManTraNet", "TruFor/Noiseprint++", "IML-ViT", "DocTamper/DTD", "CAT-Net"]:
    try:
        m = get_model(name)
        m.warmup()
        print(f"  OK  {name}  device={m._device}")
    except RuntimeError as e:
        print(f"  --  {name}  (weights missing: {e})")
EOF
```

Expected output (with all weights in place — all five verified on MPS, plus
the C2 interim classifier trained per its section above):
```
  OK  ManTraNet          device=mps
  OK  TruFor/Noiseprint++ device=mps
  OK  IML-ViT             device=mps
  OK  DocTamper/DTD       device=mps
  OK  CAT-Net             device=mps
  OK  SDiFL               device=mps   (C2 interim classifier, not stock SDiFL)
```
(A model whose weights are still absent prints `--` and the job continues.)

A model whose adapter is not yet implemented, or whose weights/repo are absent,
raises a clean `RuntimeError` in `warmup()` → caught by the §11 per-module error
path → that model is skipped and the job continues (invariant #7).

## T4 GPU (g4dn.2xlarge) — `FDP_MODEL_BACKEND=forensichub_4bit`  {#T4-4bit}

**Target:** NVIDIA T4, 16 GB VRAM (CUDA). Available on AWS g4dn.2xlarge.

**VRAM budget** (time-shared, not all loaded simultaneously):

| Model | FP16 | NF4 (4-bit) | Fits 16 GB? |
|---|---|---|---|
| ManTraNet / CAT-Net / TruFor / IML-ViT / DocTamper | < 2 GB each | — | Yes (FP32/FP16) |
| SDiFL (SD3-based, ~2.5 B params) | ~10 GB | — | Yes (one at a time) |
| ForgerySleuth / FakeShield / TextSleuth (7B class) | ~14 GB each | ~5–7 GB | Yes at 4-bit |

**Setup:**

```bash
pip install "forensichub @ git+https://github.com/scu-zjz/ForensicHub"
pip install 'bitsandbytes>=0.43'   # 4-bit quant; CUDA host only
export FDP_MODEL_BACKEND=forensichub_4bit
```

**Routing:** `registry.py` routes light CNN/ViT models (`mps_capable=True`) to the
regular `ForensicHubModel` (no quantization needed); MLLM rationale models
(`mps_capable=False`) to `ForensicHub4BitModel`, which calls
`_quantize_4bit()` after loading weights.

**Status:** weight-free seam is present. The `_quantize_4bit()` body in
`forensichub.py` raises a `RuntimeError` (TODO) until real weights are loaded on
the T4. When activating on the T4:

1. Set `registry_name` in the MLLM YAML configs (forgerysleuth.yaml etc.) after
   verifying against the ForensicHub MODELS registry (`python -c "from ForensicHub.registry import MODELS; print(list(MODELS))"`)
2. Set `_CHECKPOINT_PATHS["forgerysleuth"]` etc. in `forensichub.py`
3. Implement the `Linear4bit` replacement loop in `ForensicHub4BitModel._quantize_4bit()`
4. Validate end-to-end on the T4: POST a JPEG → poll → MASK_RATIONALE in the envelope

---

## Triton scale-out (documented path, not implemented in v1)

For production scale-out, serve each model via NVIDIA Triton Inference Server
and replace `ForensicHubModel.infer()` with an HTTP call to the Triton endpoint.
This avoids cross-process latency for v1 where all models run in-process.
