"""
C2 interim diffusion-inpainting classifier — lean CNN architecture (ROADMAP
C2, user-authorized decision 2026-07-14).

Single source of truth for the network shape, imported by both the training
script (`scripts/train_c2_inpaint_classifier.py`) and the inference adapter
(`models/mps.py`'s `C2InpaintAdapter`) so train and inference can never drift
apart. A deliberately small (~1.1M param) from-scratch CNN, not a pretrained
ImageNet backbone: the training set is tiny (~430 fit-pool images, 87
positive) and stays disjoint from the locked benchmark by construction (see
the training script), so a heavy pretrained net would overfit long before it
learned anything document-specific. This is an interim proxy trained on
classical (`cv2.INPAINT_TELEA`) inpainting, not real diffusion output — see
the training script's docstring for the known-limitation disclosure.

torch is imported lazily (module-level import would make it a hard dependency
of the whole models package, breaking the torch-free stub install).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

INPUT_SIZE = 224  # square RGB input, matches _preprocess() in both callers


def build_model() -> "nn.Module":
    import torch.nn as nn

    def _block(c_in: int, c_out: int) -> "nn.Module":
        return nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    return nn.Sequential(
        _block(3, 16),      # 224 -> 112
        _block(16, 32),     # 112 -> 56
        _block(32, 64),     # 56 -> 28
        _block(64, 128),    # 28 -> 14
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Dropout(0.4),
        nn.Linear(128, 32),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(32, 1),
    )


def preprocess_rgb(img_rgb: "np.ndarray") -> "torch.Tensor":  # noqa: F821
    """HxWx3 uint8 RGB -> normalized CHW float32 tensor at INPUT_SIZE.

    Shared by training (via the dataset loader) and inference (the mps
    adapter) so the exact same resize/normalize path is used both places --
    a training/inference preprocessing mismatch would silently degrade the
    checkpoint (the same class of bug CLAUDE.md invariant #2 exists to
    prevent for compression-history models).
    """
    import cv2
    import numpy as np
    import torch

    resized = cv2.resize(img_rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    arr = resized.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    chw = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(chw.copy())
