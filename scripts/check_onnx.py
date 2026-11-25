"""Compare an ONNX export with the PyTorch model and time it on the CPU.

    python check_onnx.py --checkpoint inference.pt --onnx test.onnx [--release tiny-broca.onnx]

``--onnx`` is an export made with ``--external-noise`` so the audio can be
compared sample by sample. ``--release`` is the normal export; it is timed and
its audio is written for listening. Both sides use the checkpoint's synthesis
settings (switched and mixed excitation). Native format5 exports are
deterministic and use the normal graph for exact comparison, without external noise.
"""

import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

from tiny_broca.export import make_exportable
from tiny_broca.infer import load_model, match_frontend
from tiny_broca.text import phonemize

SENTENCES = (
    "Olá! Eu sou a tiny broca.",
    "O tempo está bom hoje, e eu estou muito relaxada.",
    "Você pagou R$ 42,50 por isso em 3 de março de 2024?",
    "O rato roeu a roupa do rei de Roma, e o rei de Roma ficou muito irritado com o rato.",
    "Depois de uma longa e difícil viagem pelas montanhas, os viajantes finalmente chegaram à pequena vila, "
    "onde foram recebidos com comida quente, um lugar para dormir e muitas perguntas sobre a estrada atrás deles.",
)


def session(path, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def feeds(phones, voice, speed=1.0):
    one = lambda value: np.array([value], dtype=np.float32)
    return {"tokens": np.array([phones.ids], dtype=np.int64), "stress": np.array([phones.stress], dtype=np.int64),
            "voice": np.array([voice], dtype=np.int64), "speed": one(speed), "pitch_shift": one(0.0), "pitch_range": one(1.0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--release", type=Path)
    parser.add_argument("--output", type=Path, default=Path("onnx-check"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    match_frontend(args.checkpoint)
    model = load_model(args.checkpoint, "cpu")
    native = getattr(model.config, "feature_kind", "legacy") != "legacy"
    wrapper = make_exportable(model, external_noise=not native).eval()
    exact = session(args.onnx, args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    rate, hop = model.config.sample_rate, model.config.hop
    switched = getattr(model, "unvoiced_noise", False)
    names = () if native else (("noise", "voiced_noise") if model.vocoder.excitation is not None else ("noise",))
    rows = []
    for number, text in enumerate(SENTENCES):
        phones = phonemize(text)
        for voice, name in enumerate(model.config.speakers):
            tokens, stress = torch.tensor([phones.ids]), torch.tensor([phones.stress])
            reference, lengths, details = model.synthesize(tokens, stress, torch.tensor([len(phones)]), torch.tensor([voice]),
                                                           voiced_vowels=getattr(model, "voiced_vowels", True), unvoiced_noise=switched)
            reference = reference[0, :int(lengths[0])].numpy()
            stream = torch.Generator().manual_seed(0)       # the streams synthesize draws for seed 0
            noises = [torch.randn(len(reference), generator=stream)[None] for _ in names]
            one = lambda value: torch.tensor([value])
            with torch.no_grad():
                rewritten, durations = wrapper(tokens, stress, torch.tensor([voice]), one(1.0), one(0.0), one(1.0), *noises)
            feed = feeds(phones, voice)
            for stream_name, noise in zip(names, noises):
                padded = np.zeros((1, hop * model.config.max_frames), dtype=np.float32)
                padded[0, :noise.shape[1]] = noise[0].numpy()
                feed[stream_name] = padded
            exported, exported_durations = exact.run(None, feed)
            peak = float(np.abs(reference).max())
            rows.append({"sentence": number, "voice": name, "tokens": len(phones), "seconds": round(len(reference) / rate, 2),
                         "same_durations": bool((exported_durations == details["durations"].numpy()).all()),
                         "same_length": exported.shape[1] == len(reference),
                         "raw_peak": peak, "finite": bool(np.isfinite(reference).all() and np.isfinite(exported).all()),
                         "onnx_snr_db": float(10*np.log10(max(float(np.sum(reference**2)),1e-30)/max(float(np.sum((exported[0]-reference)**2)),1e-30))) if exported.shape[1] == len(reference) else None,
                         "rewrite_error": float(np.abs(rewritten[0].numpy() - reference).max() / peak),
                         "onnx_error": float(np.abs(exported[0, :len(reference)] - reference).max() / peak) if exported.shape[1] == len(reference) else None})
            sf.write(args.output / f"s{number}-{name}-torch.wav", reference, rate)
            sf.write(args.output / f"s{number}-{name}-onnx-exact.wav", exported[0], rate)
    for row in rows:
        print(json.dumps(row))
    if args.release:
        release = session(args.release, args.threads)
        text = SENTENCES[1]
        phones = phonemize(text)
        for voice, name in enumerate(model.config.speakers):
            feed = feeds(phones, voice)
            for _ in range(5):
                release.run(None, feed)
            times = []
            for _ in range(20):
                start = time.perf_counter()
                audio = release.run(None, feed)[0]
                times.append(time.perf_counter() - start)
            tokens, stress = torch.tensor([phones.ids]), torch.tensor([phones.stress])
            torch_times = []
            for run in range(25):
                start = time.perf_counter()
                model.synthesize(tokens, stress, torch.tensor([len(phones)]), torch.tensor([voice]), voiced_vowels=getattr(model, "voiced_vowels", True), unvoiced_noise=switched)
                if run >= 5:
                    torch_times.append(time.perf_counter() - start)
            seconds = audio.shape[1] / rate
            print(json.dumps({"voice": name, "threads": args.threads, "audio_seconds": round(seconds, 2),
                              "onnx_seconds": round(statistics.median(times), 4), "onnx_rtfx": round(seconds / statistics.median(times), 1),
                              "torch_seconds": round(statistics.median(torch_times), 4),
                              "torch_rtfx": round(seconds / statistics.median(torch_times), 1)}))
            for number, sentence in enumerate(SENTENCES):
                audio = release.run(None, feeds(phonemize(sentence), voice))[0]
                sf.write(args.output / f"s{number}-{name}-onnx.wav", audio[0], rate)
                print(json.dumps({"release_sentence": number, "voice": name, "seconds": round(audio.shape[1] / rate, 2),
                                  "peak": round(float(np.abs(audio).max()), 3), "finite": bool(np.isfinite(audio).all())}))


if __name__ == "__main__":
    main()
