"""
Model registry (ARCHITECTURE.md §7).

Maps the nine logical model names to a concrete backend selected by the
FDP_MODEL_BACKEND environment variable (default: "stub").

Switching backends changes zero pipeline code — only which adapter the
registry returns.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Final

from fdp.config import settings
from fdp.models.base import ForensicModel

_log = logging.getLogger(__name__)
_mllm_stub_warned: set[str] = set()

# Cache model instances per (logical_name, backend). get_model() rebuilt a fresh
# instance every call, and real backends cache loaded weights only on the
# instance (MpsForensicModel._handle) — so without this, EVERY inference reloads
# weights from disk, which made heavy nets (ManTraNet, TruFor) blow the per-module
# timeout. Reusing the instance loads weights once and keeps them warm. Keyed by
# backend too so an env switch (mostly in tests) yields a correctly-rebuilt model.
# Guarded by a lock: the eager path infers inside a ThreadPoolExecutor (neural.py).
_instance_cache: dict[tuple[str, str], ForensicModel] = {}
_instance_cache_lock = threading.Lock()


def _warn_mllm_stubbed(logical_name: str) -> None:
    """Log once per model that the mps backend is serving it via the stub."""
    if logical_name not in _mllm_stub_warned:
        _mllm_stub_warned.add(logical_name)
        _log.info(
            "mps backend: %s is a 7B-class MLLM and does not fit the 16 GB "
            "budget — serving its rationale via the stub.", logical_name,
        )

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
#
# forensichub_key is the ForensicHub config key for the real-weights backend.
# It is the single source for the logical→key mapping (mirrored in WEIGHTS.md);
# ForensicHubModel.warmup() loads models/configs/<forensichub_key>.yaml. Slugs
# avoid the "/" in logical names like "TruFor/Noiseprint++" being a filename.
#
# mps_capable = True means the model is light enough (CNN/ViT, ≤ ~2 GB) to run
# for real on Apple Silicon under FDP_MODEL_BACKEND=mps. The three 7B-class MLLM
# rationale models are mps_capable=False: they do not fit a 16 GB unified-memory
# budget, so on the mps backend they transparently fall back to the stub. See
# models/mps.py and models/WEIGHTS.md.

_MODEL_CONFIGS: dict[str, dict] = {
    "CAT-Net": {
        "accepts": frozenset({"jpeg"}),
        "requires_gpu": True,
        "reads_compression_history": True,   # reads DCT coefficients from JPEG bitstream
        "forensichub_key": "catnet",
        "mps_capable": True,
    },
    "TruFor/Noiseprint++": {
        "accepts": frozenset({"jpeg", "png"}),
        "requires_gpu": True,
        "reads_compression_history": False,
        "forensichub_key": "trufor",
        "mps_capable": True,
    },
    "ManTraNet": {
        "accepts": frozenset({"jpeg", "png"}),
        "requires_gpu": True,
        "reads_compression_history": False,
        "forensichub_key": "mantranet",
        "mps_capable": True,
    },
    "IML-ViT": {
        "accepts": frozenset({"jpeg", "png"}),
        "requires_gpu": True,
        "reads_compression_history": False,
        "forensichub_key": "iml_vit",
        "mps_capable": True,
    },
    "DocTamper/DTD": {
        "accepts": frozenset({"jpeg", "png"}),
        "requires_gpu": True,
        "reads_compression_history": True,   # reads 8x8 block grid on JPEG
        "forensichub_key": "doctamper",
        "mps_capable": True,
    },
    "SDiFL": {
        "accepts": frozenset({"jpeg", "png"}),
        "requires_gpu": True,
        "reads_compression_history": False,
        "forensichub_key": "sdifl",
        # ROADMAP C2 (2026-07-15): mps_capable now True. The stock SDiFL is
        # SD3-based (~2.5B params, ~10GB) and does NOT fit 16GB — that model is
        # still never run here. What runs instead on the mps backend is the C2
        # interim classifier (models/c2_net.py + mps.py's C2InpaintAdapter), an
        # FDP-trained lean CNN in the SDiFL logical-model slot, not the stock
        # SDiFL checkpoint. See ROADMAP.md's C2 entry for the known-limitation
        # disclosure (trained on classical inpainting, not real diffusion).
        "mps_capable": True,
    },
    "ForgerySleuth": {
        "accepts": frozenset({"jpeg", "png"}),
        "requires_gpu": True,
        "reads_compression_history": False,
        "forensichub_key": "forgerysleuth",
        "mps_capable": False,   # 7B-class MLLM — too large for 16 GB; stays stub
    },
    "FakeShield": {
        "accepts": frozenset({"jpeg", "png"}),
        "requires_gpu": True,
        "reads_compression_history": False,
        "forensichub_key": "fakeshield",
        "mps_capable": False,   # 7B-class MLLM — too large for 16 GB; stays stub
    },
    "TextSleuth": {
        "accepts": frozenset({"jpeg", "png"}),
        "requires_gpu": True,
        "reads_compression_history": False,
        "forensichub_key": "textsleuth",
        "mps_capable": False,   # 7B-class MLLM — too large for 16 GB; stays stub
    },
}


def _active_backend() -> str:
    """Resolve the active model backend (§7).

    A live FDP_MODEL_BACKEND env var wins (docker-compose env + runtime test
    switching); otherwise fall back to settings.model_backend, which also picks
    up a value set only in a .env file. Single source for the backend decision —
    the registry no longer reads os.environ in isolation from settings.
    """
    return (os.environ.get("FDP_MODEL_BACKEND") or settings.model_backend).lower().strip()


def get_model(logical_name: str) -> ForensicModel:
    """Return a ForensicModel for the given logical name (cached per backend).

    Backend is selected from FDP_MODEL_BACKEND (default: "stub"). The instance is
    cached so loaded weights stay warm across calls (see _instance_cache).
    Raises KeyError for unknown names, ValueError for unknown backends.
    """
    key = (logical_name, _active_backend())
    cached = _instance_cache.get(key)
    if cached is not None:
        return cached
    with _instance_cache_lock:
        cached = _instance_cache.get(key)
        if cached is None:
            cached = _build_model(logical_name)
            _instance_cache[key] = cached
        return cached


def warmup_all() -> tuple[int, int]:
    """Warm every logical model on the active backend; return (warmed, failed).

    Per-model failures are logged and swallowed — warming must never crash boot
    (a model left unwarmed simply lazy-loads on first infer). Used by the API
    startup hook (app.py) and available to the worker boot hook."""
    warmed = failed = 0
    for name in MODEL_NAMES:
        try:
            get_model(name).warmup()
            warmed += 1
        except Exception as exc:  # noqa: BLE001 — boot survives any warmup error
            failed += 1
            _log.warning("model warmup failed: %s (%s)", name, exc)
    return warmed, failed


def _clear_model_cache() -> None:
    """Drop all cached instances — for tests that switch backend/config."""
    with _instance_cache_lock:
        _instance_cache.clear()


def _build_model(logical_name: str) -> ForensicModel:
    """Construct a fresh ForensicModel for the active backend (uncached)."""
    if logical_name not in _MODEL_CONFIGS:
        raise KeyError(
            f"Unknown model: {logical_name!r}. Known names: {MODEL_NAMES}"
        )

    cfg = _MODEL_CONFIGS[logical_name]
    backend = _active_backend()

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
            forensichub_key=cfg["forensichub_key"],
        )

    if backend == "mps":
        # Apple-Silicon real-weights backend (§7 / Phase 6). The 7B-class MLLM
        # rationale models do not fit a 16 GB budget, so they fall back to the
        # stub here — one env switch, the size reality encoded in mps_capable.
        if not cfg["mps_capable"]:
            from fdp.models.stub import StubForensicModel

            _warn_mllm_stubbed(logical_name)
            # unavailable_fallback=True: the stub stands in for a model that does
            # not fit 16 GB (SDiFL, the 7B MLLMs). Its score is a placeholder, so
            # synthesis must not read it as real analysis (e.g. an AI-generated
            # image must not be called "clear" off a fake SDiFL score).
            return StubForensicModel(
                name=logical_name,
                accepts=cfg["accepts"],
                requires_gpu=cfg["requires_gpu"],
                reads_compression_history=cfg["reads_compression_history"],
                unavailable_fallback=True,
            )

        from fdp.models.mps import MpsForensicModel

        return MpsForensicModel(
            name=logical_name,
            accepts=cfg["accepts"],
            requires_gpu=cfg["requires_gpu"],
            reads_compression_history=cfg["reads_compression_history"],
            forensichub_key=cfg["forensichub_key"],
        )

    if backend == "forensichub_4bit":
        # T4 (g4dn.2xlarge, 16 GB VRAM) backend — Phase 2 (ARCHITECTURE.md §7).
        # MLLM rationale models (ForgerySleuth, FakeShield, TextSleuth) at FP16
        # are ~14 GB each and don't fit. At 4-bit NF4 (bitsandbytes >= 0.43) they
        # fit at ~5–7 GB, time-sharing with SDiFL (~10 GB) within 16 GB.
        # Light CNN/ViT models (mps_capable=True) run at FP32/FP16 unchanged —
        # quantization would hurt precision with no memory benefit at their size.
        if cfg["mps_capable"]:
            # Light model: delegate to regular ForensicHubModel (no quantization).
            from fdp.models.forensichub import ForensicHubModel
            return ForensicHubModel(
                name=logical_name,
                accepts=cfg["accepts"],
                requires_gpu=cfg["requires_gpu"],
                reads_compression_history=cfg["reads_compression_history"],
                forensichub_key=cfg["forensichub_key"],
            )
        # MLLM / large model: 4-bit NF4 quantized wrapper.
        # warmup() raises RuntimeError if bitsandbytes is absent or the
        # quantization body isn't implemented yet — Invariant #7 handles both.
        from fdp.models.forensichub import ForensicHub4BitModel
        return ForensicHub4BitModel(
            name=logical_name,
            accepts=cfg["accepts"],
            requires_gpu=cfg["requires_gpu"],
            reads_compression_history=cfg["reads_compression_history"],
            forensichub_key=cfg["forensichub_key"],
        )

    raise ValueError(
        f"Unknown FDP_MODEL_BACKEND={backend!r}. Valid values: 'stub', "
        f"'forensichub', 'forensichub_4bit', 'mps'."
    )
