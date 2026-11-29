# Frozen v2 training recipe

The published model is source-filter format 4, trained from scratch; the earlier native-neural
pilot in experiments/v2 is a separate, unpublished architecture. This folder freezes the actual
CPU-float64 source-filter runtime and local MPS/CPU compute adapter used by the released weights.
No pretrained neural vocoder is required by the release.

Download brenorb/tiny-broca-v2 (dataset), revision v2, and extract training/features.tar.gz.
From that dataset root, with Python dependencies from the project installed:

```bash
PYTHONPATH=/path/to/tiny-broca/v2/training/runtime-fp64/src python -m tiny_broca.train \
  --train training/annotations/train.jsonl --validation training/annotations/validation.jsonl \
  --output run-v2-cpu --device cpu --steps 104000 --batch-frames 9000 --max-batch 32 \
  --validation-size 52 --gan-start 8000 --gan-ratio .7 --gan-ramp 3000 \
  --teacher-hold 3000 --teacher-ramp 7000 --teacher-final 0 \
  --learning-rate .0003 --warmup 1000 --lr-half-life 100000 \
  --save-every 1000 --keep-every 2000 --log-every 50
```

For the original Apple hybrid backend, replace the Python module invocation with
`python /path/to/tiny-broca/v2/training/train_hybrid.py` and use `--device mps`.
The adapter routes waveform/FFT and required embedding/expansion operations to CPU,
leaving neural blocks and critics on Metal; objectives and parameter keys stay the same.
MPS operations are not bit-identical between separate processes, even when state restoration is exact.
The recipe is reproducible as a procedure, not a promise of identical new training weights.

recipe.json records the exact hyperparameters, annotation identities, and default seed.
The original 916 recordings and prepared feature tensors are retained; final40 is not included.
