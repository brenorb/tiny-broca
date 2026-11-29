"""A v2 phase-sensitive checkpoint must not run through the legacy oscillator."""
import pytest
import torch
from tiny_broca.infer import load_model


def test_v2_checkpoint_refuses_legacy_runtime(tmp_path):
    path = tmp_path / "model.pt"
    torch.save({"format_version": 4, "required_local_runtime": {
        "oscillator_phase_precision": "float64", "model_sha256": "0" * 64}}, path)
    with pytest.raises(ValueError, match="bundled v2 float64 runtime"):
        load_model(path)
