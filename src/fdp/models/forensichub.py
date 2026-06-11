"""
ForensicHubModel — real-weights wrapper over scu-zjz/ForensicHub (ARCHITECTURE.md §7).

Weights are NOT downloaded in this environment. See models/WEIGHTS.md for the
weight-download procedure. This module is a documented stub that satisfies the
ForensicModel protocol interface; it raises RuntimeError on warmup/infer until
weights are present and the ForensicHub package is installed.

To activate: set FDP_MODEL_BACKEND=forensichub and follow models/WEIGHTS.md.
"""

from __future__ import annotations

from fdp.models.base import ForensicModel, ImageInput, InferContext, NeuralOutput


class ForensicHubModel:
    """Config-driven wrapper over ForensicHub for one logical model name.

    One YAML per model (models/configs/<name>.yaml) maps the logical name to a
    ForensicHub config. The model is loaded warm inside the GPU worker at boot
    via warmup(); infer() is called per-image on the same worker.
    """

    def __init__(
        self,
        name: str,
        accepts: frozenset[str],
        requires_gpu: bool,
        reads_compression_history: bool,
    ) -> None:
        self.name = name
        self.accepts = accepts
        self.requires_gpu = requires_gpu
        self.reads_compression_history = reads_compression_history
        self._model: object | None = None  # ForensicHub model handle, set by warmup()

    def warmup(self) -> None:
        """Load the ForensicHub model for this logical name.

        Raises RuntimeError if the ForensicHub package or weights are absent.
        See models/WEIGHTS.md for setup instructions.
        """
        try:
            import forensichub  # type: ignore[import]  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                f"ForensicHub package not installed. "
                f"Run: pip install 'forensichub @ git+https://github.com/scu-zjz/ForensicHub' "
                f"then follow models/WEIGHTS.md to download weights for {self.name!r}."
            ) from exc

        # TODO (Phase 4): load self._model from the YAML config for self.name.
        raise RuntimeError(
            f"ForensicHub weight loading not yet implemented for {self.name!r}. "
            "See models/WEIGHTS.md."
        )

    def infer(self, image: ImageInput, ctx: InferContext) -> NeuralOutput:
        if self._model is None:
            raise RuntimeError(
                f"warmup() must be called before infer() on ForensicHubModel({self.name!r})."
            )
        # TODO (Phase 4): call self._model with image and return a real NeuralOutput.
        raise NotImplementedError


def _assert_protocol_compat() -> None:
    """Compile-time check that ForensicHubModel satisfies ForensicModel protocol."""
    _: ForensicModel = ForensicHubModel(  # type: ignore[assignment]
        name="check",
        accepts=frozenset({"jpeg"}),
        requires_gpu=True,
        reads_compression_history=False,
    )
