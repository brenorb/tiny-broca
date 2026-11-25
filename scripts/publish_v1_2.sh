#!/usr/bin/env bash
# Publish tiny-broca v1.2: the v1 weights with the mixed voiced excitation.
#
#   bash scripts/publish_v1_2.sh [--dry-run]
#
# Builds what is missing in releases/v1.2 (the checkpoint with the synthesis
# settings, its ONNX export, the config) and in runs/samples-v1.2 (the card's
# audio), then:
# GitHub: pushes main with its commits as they are, then tags v1.2.
# Hugging Face: scripts/publish_hf.py uploads the model files, the samples and
# the card in three commits and tags the model repository v1.2. The dataset
# does not change.
# Web demo: fetches the new assets and deploys to Cloudflare Pages.
#
# Safe to re-run after an interruption: finished steps are skipped.
# Prerequisites: everything committed, `hf auth login` done, `wrangler` logged in.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export PYTHONPATH=src
DRY="${1:-}"
if [ "$DRY" != "--dry-run" ]; then
  [ "$(git branch --show-current)" = main ] || { echo "publish from main" >&2; exit 1; }
  [ -z "$(git status --porcelain)" ] || { echo "commit everything first: tag v1.2 must match what is published" >&2; exit 1; }
fi
RUN=runs/tiny-broca-v1
OUT=releases/v1.2
SAMPLES=runs/samples-v1.2

echo "== release files"
[ -f "$OUT/tiny-broca.pt" ] || "$PY" scripts/release_synthesis.py --checkpoint "$RUN/inference.pt" --output "$OUT/tiny-broca.pt" \
  --voiced-noise-band 3500 5000 --pulse-dispersion 0.0015
[ -f "$OUT/model.onnx" ] || "$PY" -m tiny_broca.export --checkpoint "$OUT/tiny-broca.pt" --output "$OUT/model.onnx"
"$PY" scripts/build_release_config.py --config "$RUN/config.json" --checkpoint "$OUT/tiny-broca.pt" --output "$OUT/config.json"
# The card's sentences in both voices, seed 0, as the v1 samples were made.
"$PY" - "$OUT/tiny-broca.pt" "$SAMPLES" <<'PYEOF'
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
from tiny_broca.infer import load_model, speak
checkpoint, out = sys.argv[1], Path(sys.argv[2])
rows = [line for line in Path("docs/model-card/README.md").read_text(encoding="utf-8").splitlines()
        if line.startswith("| ") and "samples/F1-" in line]
texts = [row.split(" | ")[0].removeprefix("| ").strip() for row in rows]
out.mkdir(parents=True, exist_ok=True)
model = None
for voice in ("F1", "M1"):
    for number, text in enumerate(texts):
        path = out / f"{voice}-{number}.wav"
        if path.exists():
            continue
        model = model or load_model(checkpoint)
        wave = speak(model, text, voice)[0].numpy()
        peak = float(np.abs(wave).max())
        sf.write(path, wave / peak if peak > 1 else wave, model.config.sample_rate, subtype="PCM_16")
print(f"{len(texts)} sentences, {len(list(out.glob('*.wav')))} samples in {out}")
PYEOF

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
MK="$STAGE/model"
mkdir -p "$MK/onnx" "$MK/samples"
cp "$OUT/tiny-broca.pt" "$MK/tiny-broca.pt"
cp "$OUT/model.onnx" "$MK/onnx/model.onnx"
cp "$OUT/config.json" "$MK/config.json"
cp "$SAMPLES"/*.wav "$MK/samples/"
cp docs/model-card/README.md "$MK/README.md"
find "$STAGE" -type f | sed "s|$STAGE/||" | sort

echo "== check the commit plan"
"$PY" scripts/publish_hf.py --release v1.2 --model "$MK" --dry-run
if [ "$DRY" = "--dry-run" ]; then
  echo "dry run: nothing uploaded"
  exit 0
fi

echo "== GitHub: the commits as they are"
git push origin main

echo "== Hugging Face: one commit per change"
"$PY" scripts/publish_hf.py --release v1.2 --model "$MK"

echo "== tag v1.2 on GitHub"
git rev-parse -q --verify refs/tags/v1.2 >/dev/null || git tag -a v1.2 -m "tiny-broca v1.2"
[ "$(git rev-parse 'v1.2^{commit}')" = "$(git rev-parse HEAD)" ] || { echo "tag v1.2 is not the published commit" >&2; exit 1; }
git push origin v1.2

echo "== web demo"
bash web/fetch_assets.sh "$PWD"
wrangler pages deploy web/public --project-name tiny-broca-demo

echo "published v1.2"
