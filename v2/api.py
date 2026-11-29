"""Faithful CPU inference for the tiny-broca v2 release bundle."""
import argparse
import hashlib
import importlib
import importlib.util
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BOUNDARY = re.compile(r'(?<=[.!?…])\s+(?=[\"\'(\[]?[A-ZÁÂÃÀÉÊÍÓÔÕÚÇ0-9])')


@lru_cache(maxsize=1)
def load_bundle():
    import torch
    manifest = json.loads((ROOT / 'integrity.json').read_text())
    for relative, expected in manifest['files'].items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError('Release integrity mismatch: ' + relative)
    package = '_tiny_broca_v2_faithful'
    init = ROOT / 'runtime/tiny_broca/__init__.py'
    if package in sys.modules:
        if Path(sys.modules[package].__file__).resolve() != init:
            raise RuntimeError('A different v2 runtime is already loaded')
    else:
        spec = importlib.util.spec_from_file_location(package, init,
            submodule_search_locations=[str(init.parent)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[package] = module
        spec.loader.exec_module(module)
    inference = importlib.import_module(package + '.infer')
    frontend = importlib.import_module(package + '.text')
    spec = importlib.util.spec_from_file_location('_tiny_broca_v2_pronunciation', ROOT/'pronunciation_profile.py')
    profile = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(profile)
    torch.set_num_threads(2)
    state = torch.load(ROOT/'model.pt', map_location='cpu', weights_only=True)
    if (state['step'] != 104000 or state['required_local_runtime']['oscillator_phase_precision'] != 'float64'
            or state['required_local_runtime']['model_sha256'] != manifest['files']['runtime/tiny_broca/model.py']):
        raise RuntimeError('Checkpoint/runtime mismatch')
    model = inference.load_model(ROOT/'model.pt', device='cpu')
    return model, inference, frontend, profile


def synthesize(text, voice='F1', seed=42):
    """Return (24000, float32 mono audio). Seed and defaults match the published eval."""
    import numpy as np
    import torch
    if voice not in ('F1', 'M1'):
        raise ValueError('voice must be F1 or M1')
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Enter some Portuguese text')
    model, inference, frontend, profile = load_bundle()
    prepared, _ = profile.prepare(text)
    prepared = re.sub(r'\s+', ' ', prepared).strip()
    if not re.search(r'[.!?…,;:][\"\'”’)\]»]*$', prepared):
        prepared += '.'
    pending = [x for x in BOUNDARY.split(prepared) if re.search(r'\w', x)]
    pieces = []
    while pending:
        sentence = pending.pop(0)
        phones = frontend.phonemize(sentence)
        if len(phones.ids) > 500:
            parts = re.split(r'(?<=[,;:])\s+', sentence)
            if len(parts) == 1:
                words = sentence.split()
                if len(words) < 2:
                    raise ValueError('Input cannot be split into short enough sentences')
                half = len(words)//2
                parts = [' '.join(words[:half]), ' '.join(words[half:])]
            pending = parts + pending
            continue
        with torch.inference_mode():
            wave = inference.speak(model, sentence, voice, seed=int(seed))[0].numpy()
        pieces.append(wave)
    if not pieces:
        raise ValueError('No pronounceable text')
    audio = np.concatenate(pieces).astype(np.float32)
    if not np.isfinite(audio).all():
        raise RuntimeError('Non-finite audio')
    peak = float(np.abs(audio).max())
    if peak > .99:
        audio *= .99/peak
    return model.config.sample_rate, audio


def main():
    import soundfile as sf
    parser = argparse.ArgumentParser(description='Generate Brazilian Portuguese speech with tiny-broca v2 on CPU.')
    parser.add_argument('--text', required=True)
    parser.add_argument('--voice', choices=['F1','M1'], default='F1')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new WAV path')
    rate, audio = synthesize(args.text, args.voice, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, audio, rate, subtype='PCM_16')
    print(json.dumps({'output':str(args.output.resolve()),'sample_rate':rate,'seconds':len(audio)/rate,
        'voice':args.voice,'seed':args.seed,'release':'v2'},ensure_ascii=False))


if __name__ == '__main__':
    main()
