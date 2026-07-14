"""
Real-weights transition contract (ARCHITECTURE.md §7, CLAUDE.md §0/§7).

The forensichub backend cannot run here (no GPU, no weights), but the SEAM it
plugs into must be airtight before weights ever land. These tests assert — with
no GPU and no weights — that the alternate backend is:

  1. selectable and protocol-compliant for every logical model name,
  2. failing CLEANLY (a documented RuntimeError, not a stray AttributeError),
  3. backed by a present, non-vacuous per-model YAML config, and
  4. exposing the SAME protocol attrs as the stub (the contract both honor).

infer() is deliberately left raising until real weights exist — that is the
honest state, and (2) pins it.
"""
from __future__ import annotations

import pytest

from fdp.models import ImageInput, InferContext
from fdp.models.base import ForensicModel
from fdp.models.forensichub import ForensicHubModel, load_forensichub_config
from fdp.models.registry import _MODEL_CONFIGS, MODEL_NAMES, get_model

# The frozen logical→key mapping (mirrors models/WEIGHTS.md). A renamed or
# missing config breaks the join and must fail a test, not slip into a release.
EXPECTED_KEYS = {
    "catnet", "trufor", "mantranet", "iml_vit", "doctamper",
    "sdifl", "forgerysleuth", "fakeshield", "textsleuth",
}


@pytest.fixture
def forensichub_backend(monkeypatch):
    """Select the forensichub backend for the duration of one test."""
    monkeypatch.setenv("FDP_MODEL_BACKEND", "forensichub")


# --------------------------------------------------------------------------- #
# 1. Selectable + protocol-compliant, with attrs sourced from the registry
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_forensichub_selectable_and_protocol_compliant(name, forensichub_backend):
    model = get_model(name)
    assert isinstance(model, ForensicHubModel)
    assert isinstance(model, ForensicModel)  # runtime_checkable structural check

    cfg = _MODEL_CONFIGS[name]
    assert model.name == name
    assert model.accepts == cfg["accepts"]
    assert model.requires_gpu == cfg["requires_gpu"]
    assert model.reads_compression_history == cfg["reads_compression_history"]
    assert model.forensichub_key == cfg["forensichub_key"]


# --------------------------------------------------------------------------- #
# 2. Fails CLEANLY without weights (the honest placeholder state)
# --------------------------------------------------------------------------- #
def test_warmup_raises_documented_runtime_error(forensichub_backend):
    model = get_model("CAT-Net")
    with pytest.raises(RuntimeError) as exc:
        model.warmup()
    # Config resolution succeeds; the raise is the package/weights gap, and it
    # always points the operator at the setup doc.
    assert "WEIGHTS.md" in str(exc.value)


def test_infer_before_warmup_raises_runtime_error(forensichub_backend):
    model = get_model("ManTraNet")
    image = ImageInput(original_bytes=b"\xff\xd8\xff\x00", true_format="jpeg")
    ctx = InferContext(job_id="t", model_name="ManTraNet", pipeline="jpeg")
    with pytest.raises(RuntimeError, match="warmup\\(\\) must be called"):
        model.infer(image, ctx)


# --------------------------------------------------------------------------- #
# 3. Every model has a present, non-vacuous config; keys match the doc
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_resolves_to_a_valid_config(name):
    key = _MODEL_CONFIGS[name]["forensichub_key"]
    cfg = load_forensichub_config(key)              # raises if missing/malformed
    assert cfg["forensichub_key"] == key
    assert cfg.get("logical_name") == name          # config ↔ registry agree


def test_registry_keys_match_weights_doc():
    keys = {c["forensichub_key"] for c in _MODEL_CONFIGS.values()}
    assert keys == EXPECTED_KEYS
    assert len(keys) == len(MODEL_NAMES)            # one distinct key per model


def test_missing_config_raises_not_silently_passes():
    # Guard against the loader degrading to a no-op: an unknown key MUST raise.
    with pytest.raises(FileNotFoundError):
        load_forensichub_config("no_such_model")


# --------------------------------------------------------------------------- #
# 4. Stub ↔ forensichub parity on the protocol attrs
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_stub_and_forensichub_expose_identical_attrs(name, monkeypatch):
    monkeypatch.setenv("FDP_MODEL_BACKEND", "stub")
    stub = get_model(name)
    monkeypatch.setenv("FDP_MODEL_BACKEND", "forensichub")
    hub = get_model(name)

    assert stub.name == hub.name
    assert stub.accepts == hub.accepts
    assert stub.requires_gpu == hub.requires_gpu
    assert stub.reads_compression_history == hub.reads_compression_history
