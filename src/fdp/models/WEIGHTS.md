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

## Switching from stub to ForensicHub

```bash
export FDP_MODEL_BACKEND=forensichub
```

The `forensichub.py` wrapper's `warmup()` method loads each model once at GPU
worker boot. No pipeline code changes are needed — the registry swaps the adapter
transparently.

## Triton scale-out (documented path, not implemented in v1)

For production scale-out, serve each model via NVIDIA Triton Inference Server
and replace `ForensicHubModel.infer()` with an HTTP call to the Triton endpoint.
This avoids cross-process latency for v1 where all models run in-process.
