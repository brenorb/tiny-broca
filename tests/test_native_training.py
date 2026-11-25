"""Native target identity, corruption/resume and supervised loss contracts."""
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest
import torch

from helpers import write_annotations
from test_neural_tts import tiny_native
from tiny_broca import native_data
from tiny_broca.journal import file_hash
from tiny_broca.native_data import NativeDataset, annotation_config, collate_native
from tiny_broca.neural_vocoder import NativeMelFeatures
from tiny_broca.train_native import objective


def native_fixture(tmp_path, monkeypatch):
    model = tiny_native()
    for split in ("train", "validation"):
        write_annotations(tmp_path, annotation_config(model.config), split)
    with np.load(Path(__file__).parent / "fixtures/native-mel100.npz") as z:
        weights = {"feature_extractor.mel_spec.mel_scale.fb":torch.from_numpy(z["filters"]),
                   "feature_extractor.mel_spec.spectrogram.window":torch.from_numpy(z["window"])}
    path = tmp_path / "fixture-analysis.pt"
    torch.save(weights, path)
    # A synthetic analysis-only fixture, never a substitute for production's
    # pinned full upstream checkpoint.
    monkeypatch.setattr(native_data, "UPSTREAM_SHA256", file_hash(path))
    target = tmp_path / "native"; target.mkdir()
    args = SimpleNamespace(annotations=tmp_path / "annotations", feature_checkpoint=path,
                           output=target, splits=["train", "validation"], resume=False)
    native_data.cache(args)
    return model, args, weights


def test_native_cache_recovers_torn_tail_and_detects_source_or_target_corruption(tmp_path, monkeypatch):
    model, args, weights = native_fixture(tmp_path, monkeypatch)
    dataset = NativeDataset(args.annotations / "train.jsonl", model.config, args.output)
    item = dataset[0]
    extractor = NativeMelFeatures(weights["feature_extractor.mel_spec.mel_scale.fb"],
                                  weights["feature_extractor.mel_spec.spectrogram.window"])
    torch.testing.assert_close(item["native_mel"], extractor(item["wave"][None])[0, :, :-1].T, atol=0, rtol=0)
    journal = args.output / "train.jsonl"
    committed = journal.read_bytes()
    with journal.open("ab") as stream:
        stream.write(b'{"id":"interrupted')
    args.resume = True
    native_data.cache(args)
    assert journal.read_bytes() == committed
    assert json.loads((args.output / "targets.json").read_text())["counts"] == {"train":4,"validation":4}
    # A target with the right ID must still match its committed file hash.
    data = NativeDataset(args.annotations / "train.jsonl", model.config, args.output)
    target = args.output / data.index[data.rows[0]["id"]]["path"]
    original = target.read_bytes(); target.write_bytes(original + b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        data[0]
    target.write_bytes(original)
    source = data.base.root / data.rows[0]["path"]
    with source.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="source waveform file changed"):
        data[0]
    with pytest.raises(ValueError, match="cache/source changed"):
        native_data.cache(args)


def test_native_objective_ignores_legacy_mel_and_padded_target_and_keeps_decoder_frozen(tmp_path, monkeypatch):
    model, args, _ = native_fixture(tmp_path, monkeypatch)
    model.vocoder.requires_grad_(False)
    dataset = NativeDataset(args.annotations / "train.jsonl", model.config, args.output)
    batch = collate_native([dataset[0], dataset[3]])
    loss, metrics = objective(model, batch, 1.)
    changed = {**batch, "mel":torch.full_like(batch["mel"], 99999), "native_mel":batch["native_mel"].clone()}
    changed["native_mel"][0, int(batch["frame_lengths"][0]):] = 99999
    other, terms = objective(model, changed, 1.)
    torch.testing.assert_close(loss, other, atol=0, rtol=0)
    for key in metrics:
        torch.testing.assert_close(metrics[key], terms[key], atol=0, rtol=0)
    loss.backward()
    assert model.native_mel.weight.grad is not None and torch.isfinite(model.native_mel.weight.grad).all()
    assert model.tokens.weight.grad is not None and torch.isfinite(model.tokens.weight.grad).all()
    assert all(p.grad is None for p in model.vocoder.parameters())
    before = torch.get_rng_state().clone()
    objective(model, batch, 0.)
    assert torch.equal(before, torch.get_rng_state())  # validation cannot perturb dropout after resume
