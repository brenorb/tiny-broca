"""Cache native100 mel directly from prepared waveforms; no mel80 conversion.

Legacy annotations supply only tokens, durations and recorded prosody. Their
acoustic schema remains unchanged. This separate cache pins the official
analysis filterbank/window, records input hashes and supports exact resumption.
No transcription, text-content scoring or perceptual approval happens here.
"""
import argparse
from dataclasses import fields
import fcntl
import json
import os
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from .config import Config
from .data import AnnotatedDataset, collate
from .journal import append, atomic_json, file_hash, recover
from .neural_tts import FILTERBANK_SHA256, NativeConfig
from .neural_vocoder import NativeMelFeatures

CACHE_FORMAT = "tiny-broca-native-targets-v1"
UPSTREAM_SHA256 = "97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a"
UPSTREAM_REVISION = "0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21"


def annotation_config(native):
    """Read the existing wave/prosody/duration layer under its actual schema."""
    values = native.to_dict()
    return Config(**{f.name: (80 if f.name == "n_mels" else values[f.name])
                     for f in fields(Config)})


def atomic_torch(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


class NativeDataset:
    """Join annotations with an independently hashed native100 target cache."""
    def __init__(self, manifest, config, targets):
        self.base = AnnotatedDataset(manifest, annotation_config(config), voiced_vowels=False)
        self.rows, self.lengths = self.base.rows, self.base.lengths
        self.fingerprint, self.annotation = self.base.fingerprint, self.base.annotation
        self.root = Path(targets)
        metadata = json.loads((self.root / "targets.json").read_text())
        if metadata.get("format") != CACHE_FORMAT or not metadata.get("complete"):
            raise ValueError("native target cache is missing, incompatible or incomplete")
        self.identity = metadata["identity"]
        if self.identity["acoustic_config"] != config.acoustic_config:
            raise ValueError("native target representation differs from model configuration")
        split = Path(manifest).stem
        if self.identity["annotations"].get(split) != self.fingerprint:
            raise ValueError("native targets belong to a different annotation manifest")
        index = [json.loads(line) for line in (self.root / (split + ".jsonl")).read_text().split("\n") if line]
        self.index = {r["id"]: r for r in index}
        if len(self.index) != len(index) or set(self.index) != {r["id"] for r in self.rows}:
            raise ValueError("native target IDs do not exactly cover annotations")
        self._cache = {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if index in self._cache:
            return self._cache[index]
        row = self.rows[index]
        entry = self.index[row["id"]]
        path = (self.root / entry["path"]).resolve()
        if not path.is_relative_to(self.root.resolve()) or file_hash(path) != entry["sha256"]:
            raise ValueError("native target path/hash mismatch: " + row["id"])
        if file_hash(self.base.root / row["path"]) != entry["source_sha256"]:
            raise ValueError("prepared source waveform file changed: " + row["id"])
        stored = torch.load(path, weights_only=True, map_location="cpu")
        mel = stored["mel"]
        if (stored["id"] != row["id"] or mel.shape != (100, row["frames"] + 1)
                or mel.dtype != torch.float32 or not torch.isfinite(mel).all()):
            raise ValueError("native target shape/identity mismatch: " + row["id"])
        item = {**self.base[index], "native_mel": mel[:, :row["frames"]].T.contiguous()}
        self._cache[index] = item
        return item

    def preload(self):
        for i in range(len(self)):
            self[i]


def collate_native(items, device="cpu"):
    batch = collate(items, device)
    batch["native_mel"] = pad_sequence([i["native_mel"] for i in items], batch_first=True).to(device)
    return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--feature-checkpoint", type=Path, required=True,
                        help="Pinned official vocos-mel-24khz pytorch_model.bin; read locally")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=("train", "validation", "test"), default=["train", "validation", "test"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if len(set(args.splits)) != len(args.splits):
        parser.error("--splits must not contain duplicates")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "cache.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cache(args)


def cache(args):
    torch.set_num_threads(4)
    if file_hash(args.feature_checkpoint) != UPSTREAM_SHA256:
        raise ValueError("feature checkpoint differs from the pinned official Vocos weights")
    source = torch.load(args.feature_checkpoint, weights_only=True, map_location="cpu")
    extractor = NativeMelFeatures(source["feature_extractor.mel_spec.mel_scale.fb"],
                                  source["feature_extractor.mel_spec.spectrogram.window"]).eval()
    if extractor.identity["filterbank_sha256"] != FILTERBANK_SHA256:
        raise ValueError("native filterbank differs from the model contract")
    del source
    config = NativeConfig()
    datasets = {s: AnnotatedDataset(args.annotations / (s + ".jsonl"), annotation_config(config),
                                    cache=False, voiced_vowels=False) for s in args.splits}
    identity = {"acoustic_config":config.acoustic_config, "extractor":extractor.identity,
                "upstream":"charactr/vocos-mel-24khz", "upstream_revision":UPSTREAM_REVISION,
                "upstream_sha256":UPSTREAM_SHA256,
                "annotations":{s: d.fingerprint for s, d in datasets.items()},
                "implementation_sha256":file_hash(Path(__file__)),
                "feature_implementation_sha256":file_hash(Path(__file__).with_name("neural_vocoder.py")),
                "torch_version":str(torch.__version__)}
    metadata = args.output / "targets.json"
    if metadata.exists():
        if not args.resume:
            raise FileExistsError("native cache exists; use --resume or a new directory")
        if json.loads(metadata.read_text())["identity"] != identity:
            raise ValueError("native cache identity changed; use a new directory")
    elif any(p.name != "cache.lock" for p in args.output.iterdir()):
        raise ValueError("nonempty cache has no matching identity; use a new directory")
    atomic_json(metadata, {"format":CACHE_FORMAT, "identity":identity, "complete":False})
    counts = {}
    with torch.inference_mode():
        for split, dataset in datasets.items():
            journal = args.output / (split + ".jsonl")
            entries = recover(journal)
            done = {r["id"]: r for r in entries}
            if len(done) != len(entries) or set(done) - {r["id"] for r in dataset.rows}:
                raise ValueError("native cache journal has unexpected/duplicate IDs")
            with journal.open("a", encoding="utf-8") as stream:
                for index, row in enumerate(dataset.rows):
                    source_hash = file_hash(dataset.root / row["path"])
                    if row["id"] in done:
                        entry = done[row["id"]]
                        path = (args.output / entry["path"]).resolve()
                        if (not path.is_relative_to(args.output.resolve()) or file_hash(path) != entry["sha256"]
                                or source_hash != entry["source_sha256"]):
                            raise ValueError("committed native cache/source changed: " + row["id"])
                        continue
                    wave = dataset[index]["wave"]
                    mel = extractor(wave[None])[0].contiguous()
                    if mel.shape != (100, row["frames"] + 1) or not torch.isfinite(mel).all():
                        raise ValueError("native mel dimensions/values are invalid")
                    name = file_hash_name(row["id"]) + ".pt"
                    path = args.output / name
                    atomic_torch(path, {"mel":mel, "id":row["id"]})
                    entry = {"id":row["id"], "path":name, "frames":mel.shape[-1],
                             "sha256":file_hash(path), "source_sha256":source_hash}
                    append(stream, entry)
                    done[row["id"]] = entry
                    if len(done) % 16 == 0:
                        print(json.dumps({"split":split, "cached":len(done), "total":len(dataset)}), flush=True)
            counts[split] = len(done)
    atomic_json(metadata, {"format":CACHE_FORMAT, "identity":identity, "complete":True, "counts":counts})
    print(json.dumps({"complete":True, "counts":counts, "output":str(args.output)}), flush=True)


def file_hash_name(value):
    import hashlib
    return hashlib.sha256(value.encode()).hexdigest()


if __name__ == "__main__":
    main()
