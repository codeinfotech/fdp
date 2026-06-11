"""
Model registry (ARCHITECTURE.md §7).

Maps the nine logical model names to a concrete backend selected by the
FDP_MODEL_BACKEND environment variable (default: "stub").

Switching backends changes zero pipeline code — only which adapter the
registry returns.
"""

from __future__ import annotations

import os
from typing import Final

from fdp.models.base import ForensicModel

# ---------------------------------------------------------------------------
# Logical model names (the nine detectors named in the Reference)
# ---------------------------------------------------------------------------

MODEL_NAMES: Final[list[str]] = [
    "CAT-Net",
    "TruFor/Noiseprint++",
    "ManTraNet",
    "IML-ViT",
    "DocTamper/DTD",
    "SDiFL",
    "ForgerySleuth",
    "FakeShield",
    "TextSleuth",
]

# ---------------------------------------------------------------------------
# Per-model static configuration
# ---------------------------------------------------------------------------
# reads_compression_history = True means the model reads JPEG DCT coefficients
# directly from the bitstream. The pipeline MUST pass original_bytes to these
# models and MUST NOT normalize (re-encode) before calling infer().
# See ARCHITECTURE.md §7 and CLAUDE.md hard invariant #2.

_MODEL_CONFIGS: dict[str, dict] = {
    "CAT-Net": {
        "accepts": frozenset({"jpeg"}),
        "requires_gpu": True,
        "reads_compression_history": True,   # reads DCT coefficients from JPEG bitstream
    },
    "TruFor/Noiseprint++": {
        "accepts": frozenset({"jpeg", "png"}),
        "requires_gpu": True,
        "reads_compression_history": False,
    },
    "ManTraNet": {
        "accepts": frozenset({"jpeg", "png"}),
        "requires_gpu": True,
        "reads_compression_history": False,
    },
    "IML-ViT": {
        "accepts": frozenset({"jpeg", "png"}),
        "requires_gpu": True,
        "reads_compression_history": False,
    },
    "DocTamper/DTD": {
        "accepts": frozenset({"jpeg", "png"}),
        "requires_gpu": True,
        "reads_compression_history": True,   # reads 8x8 block grid on JPEG
    },
    "SDiFL": {
        "accepts": frozenset({"jpeg", "png"}),
        "requires_gpu": True,
        "reads_compression_history": False,
    },
    "ForgerySleuth": {
        "accepts": frozenset({"jpeg", "png"}),
        "requires_gpu": True,
        "reads_compression_history": False,
    },
    "FakeShield": {
        "accepts": frozenset({"jpeg", "png"}),
        "requires_gpu": True,
        "reads_compression_history": False,
    },
    "TextSleuth": {
        "accepts": frozenset({"jpeg", "png"}),
        "requires_gpu": True,
        "reads_compression_history": False,
    },
}


def get_model(logical_name: str) -> ForensicModel:
    """Return a ForensicModel instance for the given logical name.

    Backend is selected from FDP_MODEL_BACKEND (default: "stub").
    Raises KeyError for unknown names, ValueError for unknown backends.
    """
    if logical_name not in _MODEL_CONFIGS:
        raise KeyError(
            f"Unknown model: {logical_name!r}. Known names: {MODEL_NAMES}"
        )

    cfg = _MODEL_CONFIGS[logical_name]
    backend = os.environ.get("FDP_MODEL_BACKEND", "stub").lower().strip()

    if backend == "stub":
        from fdp.models.stub import StubForensicModel

        return StubForensicModel(
            name=logical_name,
            accepts=cfg["accepts"],
            requires_gpu=cfg["requires_gpu"],
            reads_compression_history=cfg["reads_compression_history"],
        )

    if backend == "forensichub":
        from fdp.models.forensichub import ForensicHubModel

        return ForensicHubModel(
            name=logical_name,
            accepts=cfg["accepts"],
            requires_gpu=cfg["requires_gpu"],
            reads_compression_history=cfg["reads_compression_history"],
        )

    raise ValueError(
        f"Unknown FDP_MODEL_BACKEND={backend!r}. Valid values: 'stub', 'forensichub'."
    )
