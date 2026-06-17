"""
ForensicHubModel — real-weights wrapper over scu-zjz/ForensicHub (ARCHITECTURE.md §7).

Weights are NOT downloaded in this environment. See models/WEIGHTS.md for the
weight-download procedure. This module satisfies the ForensicModel protocol and
its warmup() resolves+validates the per-model YAML config (real, testable work),
but it raises RuntimeError before the actual weight load — and infer() raises —
until the ForensicHub package and weights are present.

To activate: set FDP_MODEL_BACKEND=forensichub and follow models/WEIGHTS.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from fdp.models.base import ForensicModel, ImageInput, InferContext, NeuralOutput

_CONFIG_DIR = Path(__file__).parent / "configs"


def load_forensichub_config(forensichub_key: str) -> dict[str, Any]:
    """Load and validate models/configs/<forensichub_key>.yaml.

    Real, weight-free work that warmup() can exercise and tests can assert on:
    a missing or malformed config is a deploy error worth catching before any
    GPU work. Returns the parsed config dict.
    """
    path = _CONFIG_DIR / f"{forensichub_key}.yaml"
    if not path.is_file():
        raise FileNotFoundError(
            f"ForensicHub config not found: {path}. Every model in registry."
            "_MODEL_CONFIGS needs a configs/<forensichub_key>.yaml (see WEIGHTS.md)."
        )
    try:
        cfg = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ValueError(f"Malformed ForensicHub config {path}: {exc}") from exc
    if not isinstance(cfg, dict) or not cfg.get("forensichub_key"):
        raise ValueError(
            f"ForensicHub config {path} must be a mapping with a non-empty "
            "'forensichub_key'."
        )
    if cfg["forensichub_key"] != forensichub_key:
        raise ValueError(
            f"ForensicHub config {path} declares forensichub_key="
            f"{cfg['forensichub_key']!r}, expected {forensichub_key!r}."
        )
    return cfg


class ForensicHubModel:
    """Config-driven wrapper over ForensicHub for one logical model name.

    One YAML per model (models/configs/<forensichub_key>.yaml) maps the logical
    name to a ForensicHub config. The model is loaded warm inside the GPU worker
    at boot via warmup(); infer() is called per-image on the same worker.
    """

    def __init__(
        self,
        name: str,
        accepts: frozenset[str],
        requires_gpu: bool,
        reads_compression_history: bool,
        forensichub_key: str,
    ) -> None:
        self.name = name
        self.accepts = accepts
        self.requires_gpu = requires_gpu
        self.reads_compression_history = reads_compression_history
        self.forensichub_key = forensichub_key
        self._config: dict[str, Any] | None = None
        self._model: object | None = None  # ForensicHub model handle, set by warmup()

    def warmup(self) -> None:
        """Resolve config, then load the ForensicHub model for this logical name.

        Steps, in order, so failures are specific and testable:
          1. Load + validate the per-model YAML config (weight-free).
          2. Import the ForensicHub package (clean RuntimeError if absent).
          3. Load weights — NOT YET IMPLEMENTED; raises with a WEIGHTS.md pointer.
        See models/WEIGHTS.md for setup instructions.
        """
        self._config = load_forensichub_config(self.forensichub_key)

        try:
            import forensichub  # type: ignore[import]  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                f"ForensicHub package not installed. "
                f"Run: pip install 'forensichub @ git+https://github.com/scu-zjz/ForensicHub' "
                f"then follow models/WEIGHTS.md to download weights for {self.name!r}."
            ) from exc

        # TODO (Phase 6): load self._model from self._config via ForensicHub.
        raise RuntimeError(
            f"ForensicHub weight loading not yet implemented for {self.name!r} "
            f"(config key {self.forensichub_key!r}). See models/WEIGHTS.md."
        )

    def infer(self, image: ImageInput, ctx: InferContext) -> NeuralOutput:
        if self._model is None:
            raise RuntimeError(
                f"warmup() must be called before infer() on ForensicHubModel({self.name!r})."
            )
        # TODO (Phase 6): call self._model with image and return a real NeuralOutput.
        raise NotImplementedError


def _assert_protocol_compat() -> None:
    """Compile-time check that ForensicHubModel satisfies ForensicModel protocol."""
    _: ForensicModel = ForensicHubModel(  # type: ignore[assignment]
        name="check",
        accepts=frozenset({"jpeg"}),
        requires_gpu=True,
        reads_compression_history=False,
        forensichub_key="catnet",
    )
