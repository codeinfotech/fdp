"""
Model adapter boundary (ARCHITECTURE.md §7).

ForensicModel is the single interface every neural detector implements.
Two concrete backends exist: StubForensicModel (no weights, deterministic)
and ForensicHubModel (real weights, GPU). Selection is config-driven via
FDP_MODEL_BACKEND — zero pipeline code changes when switching.
"""

from __future__ import annotations

import hashlib
from typing import Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, Field


class NeuralOutput(BaseModel):
    sub_score: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    pixel_mask: np.ndarray | None = None  # HxW float32 in [0, 1], or None
    rationale: str | None = None          # MLLM layers only
    # True when the model could NOT actually run on the active backend and a
    # stub was substituted as a capability fallback (e.g. SDiFL / 7B MLLMs on
    # the mps backend — they do not fit a 16 GB budget). The sub_score is then a
    # placeholder, NOT analysis: consumers must not read it as a real result.
    unavailable: bool = False

    model_config = {"arbitrary_types_allowed": True}


class ImageInput:
    """Carries original file bytes alongside an optional pre-normalized tensor.

    INVARIANT (§7 hard rule — never violate):
      original_bytes is NEVER re-encoded before being handed to compression-history
      models (CAT-Net, DocTamper-on-JPEG). Re-saving destroys the double-quantization
      signal. pipelines/common/image_normalize.py produces a *separate* normalized
      tensor; it never touches original_bytes.
    """

    __slots__ = ("original_bytes", "normalized", "true_format")

    def __init__(
        self,
        original_bytes: bytes,
        normalized: np.ndarray | None = None,
        true_format: str = "unknown",
    ) -> None:
        self.original_bytes = original_bytes
        self.normalized = normalized   # RGB float32 HxWx3, set by image_normalize.py
        self.true_format = true_format

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.original_bytes).hexdigest()


class InferContext:
    """Metadata passed alongside an ImageInput to every model call."""

    __slots__ = (
        "job_id",
        "model_name",
        "page_index",
        "pipeline",
        "is_compression_history_model",
    )

    def __init__(
        self,
        job_id: str,
        model_name: str,
        page_index: int | None = None,
        pipeline: str = "unknown",
        is_compression_history_model: bool = False,
    ) -> None:
        self.job_id = job_id
        self.model_name = model_name
        self.page_index = page_index
        self.pipeline = pipeline
        # True when this model reads compression history from original_bytes.
        # The pipeline sets this flag; image_normalize.py must not be called
        # before infer() when this is True.
        self.is_compression_history_model = is_compression_history_model


@runtime_checkable
class ForensicModel(Protocol):
    """Protocol every neural detector backend must satisfy."""

    name: str
    accepts: frozenset[str]          # formats this model may process, e.g. {"jpeg", "png"}
    requires_gpu: bool
    reads_compression_history: bool  # True → must receive original_bytes, never re-encoded

    def warmup(self) -> None:
        """Load weights / warm up the model. Called once at worker boot."""
        ...

    def infer(self, image: ImageInput, ctx: InferContext) -> NeuralOutput:
        """Run inference on image and return a NeuralOutput."""
        ...
