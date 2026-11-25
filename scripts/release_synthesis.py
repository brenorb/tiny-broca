#!/usr/bin/env python
"""Write an inference checkpoint with new synthesis settings and the same weights.

    python scripts/release_synthesis.py --checkpoint runs/tiny-broca-v1/inference.pt \\
        --output releases/v1.2/tiny-broca.pt --voiced-noise-band 3500 5000 --pulse-dispersion 0.0015

v1.2 is v1 with a mixed voiced excitation: above the band the pulses fade into
noise, and an all-pass chirp spreads each pulse (``excitation_kernels`` in
model.py). The settings go under ``synthesis``, where ``load_model`` reads them;
the export and every script that loads the checkpoint then use them.
"""
import argparse
from pathlib import Path

import torch

from tiny_broca.train import atomic_save


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voiced-noise-band", type=float, nargs=2, metavar=("FROM_HZ", "TO_HZ"), required=True)
    parser.add_argument("--pulse-dispersion", type=float, required=True, help="seconds of chirp delay at 11 kHz")
    args = parser.parse_args()
    low, high = args.voiced_noise_band
    if not 0 < low < high or args.pulse_dispersion < 0:
        raise SystemExit("the band needs 0 < FROM_HZ < TO_HZ and the dispersion must not be negative")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state["synthesis"] = {**state.get("synthesis", {}), "voiced_noise_band": [low, high], "pulse_dispersion": args.pulse_dispersion}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(state, args.output)
    print(f"wrote {args.output}: step {state['step']}, synthesis {state['synthesis']}")


if __name__ == "__main__":
    main()
