# v2: Zonos voices, isolated pilot

Status: development experiment, not a published v2 release. Existing release
tags, weights, references and data are immutable. Development branch:
`v2-zonos-voices` (base `99f8771`).

## Approved source profiles

| Student label | Audition ID | Native source embedding | Controls |
|---|---|---|---|
| F1 | ZN05 | Leonor_pt_F_1 | age -0.5, husky 2.0, conversational 0.7 |
| M1 | ZN06 | Thiago_pt_M_1 | age 1.5, raspy 2.0, soft 1.0 |

The user selected these profiles after short and extended auditions. ZN03 was
perceived as masculine and is not the selected female voice. A source embedding
label does not establish the gender or accent of the generated waveform.

Teacher: `Zyphra/ZONOS3-Mini`, revision
`2921b8821772b0bd10a04456863d21abf9d2f283` (Apache-2.0 according to the pinned
model card). Official MLX runtime revision
`a50e14117d99181ba7f28047b451ba03ba1a09a9`; PTQ backbone, `keep2_plain`
decoder, embedding conditioning. `voices.json` includes hashes of all weights
and embeddings. These are the same settings auditioned, not an untested
replacement runtime. Full decoder and raw-reference conditioning remain
separate experiments, not claims about the current samples.

The teacher generates directly from the approved embeddings and controls.
No synthetic audition waveform is used as a new cloning reference. Teacher
normalization is disabled; the existing tiny-broca frontend produces and stores
the spoken form explicitly. Written and spoken forms are both retained.

## Pilot data and admission

`pilot-texts.jsonl` contains 64 hand-reviewed sentences in eight categories.
Each category assigns six to train, one to validation, and one to test. Both
voices read each text in the same split: 96 train, 16 validation, 16 test clips
before content QC. Identical text cannot cross splits.

`scripts/v2_generate_zonos.py` checks hashes, takes an exclusive generation
lock, commits a resumable journal, validates finite/non-silent audio and
duration, and retains stable text-plus-speaker IDs. It explicitly resamples
44.1 kHz to 24 kHz, applies global gain toward -22 dBFS with a .94 peak ceiling,
and stores PCM24 FLAC. No equalization, time stretching, or per-sample clipping.

ASR transcriptions are reviewed for content, including complete amounts and
dates. ASR and alignment admission do not certify accent, pleasantness, or the
absence of metallic timbre. Do not mask numbers to improve error rates.

## Training isolation

`--transfer-new-voices` starts a new step counter and schedule at zero. It
retains shared encoder/prosody/acoustic weights from a recorded training
checkpoint, but resets speaker embeddings, waveform/mel heads, optimizers and
critics. The source step and checkpoint hash remain in `recipe.json`. This is
transfer learning, not a claim of a new from-scratch model. `--resume` preserves
the exact recipe and state after this initialization.

The pilot compares recorded voicing with the legacy vowel-forcing assumption.
When recorded voicing is used, its inference policy is saved in the checkpoint
and respected by both PyTorch and the ONNX wrapper. Defaults preserve legacy
checkpoint behavior.

`--voiced-noise-band 3500 5000 --pulse-dispersion .0015` makes training and
inference use the same mixed excitation. The kernels add no learned inference
parameters. This differs from applying mixed excitation only after training.
The compact source-filter model remains 4,533,835 parameters.

Before a full corpus, compare direct teacher audio, per-utterance fitted
source-filter controls, a neural analysis/synthesis control, and the pilot
student on held-out sentences. Per-utterance fitted controls are diagnostics,
not a usable TTS model or a mathematically exact inverse. Vocos is a separate
pretrained control (13.5M additional parameters), not silently included in the
tiny model. Spectral loss improvements do not establish a perceptual fix.

No remote publication is part of this pilot. A concrete candidate, manifest,
evaluation, demo and listening samples must precede publication approval.


## Native neural synthesis experiment

The source-filter pilot improved timbre relative to v0/v1 but remained metallic,
more strongly in M1, according to the user. The full Vocos native-mel
reconstruction (control D) was heard without metallic timbre. A rank 128
projection of its hidden features (E) lost fluency and sounded chopped; it is
rejected, even though its median pitch was preserved.

The current compact prototype keeps all 512 decoder output coordinates and
reduces the inner ConvNeXt MLPs. Its waveform decoder has 1,986,050 parameters.
A one-acoustic-layer text/prosody/native-mel predictor has 2,938,793 parameters,
for 4,924,843 together. The original full Vocos decoder alone has 13,531,650.
This candidate uses transfer learning and pretrained/derived Vocos weights;
it does not retain the v1 claim of no pretrained weights.

`tiny_broca.neural_vocoder` contains the independently usable decoder and
native feature extraction building blocks. It needs PyTorch at runtime,
without importing Vocos, Encodec or torchaudio. Experimental format 5 checkpoints load through `tiny_broca.infer` and export
through `tiny_broca.export` with the existing six public inputs. Their synthesis
is deterministic and does not accept `--external-noise`. Legacy format 4
source-filter loading is unchanged. Training integration remains development
work.

Native targets must be extracted directly: 100 HTK mel bins, amplitude (power 1),
1024 FFT / 256 hop, 24 kHz, centered reflect padding and log floor 1e-7. They are not
the old 80-bin Slaney log-power auxiliary targets. Both filterbank and analysis
window are pinned and hashed; centered features have T+1 frames for T*256 samples.
The model's earlier 1e-5 output clamp was an implementation mismatch and is
corrected in a separate pilot checkpoint format. Training conditions these
harmonic native targets on recorded pitch; inference uses predicted pitch.

The real-operator inverse transform preserves the exact loaded synthesis
window. A historical PyTorch Hann window can differ by an ULP, so the fixed
Fourier kernels are rebuilt from the loaded values. Tests compare it against
`torch.istft` and compare native features to a pinned official reference
fixture made from a synthetic chirp, noise and silence. The MIT notice for
Vocos-derived code is retained in `LICENSES/MIT-vocos.txt`.

The development audit also compared all 126 admitted pilot feature files with
the official extractor (exact match), and all 16 held-out decoder outputs
(maximum absolute error below 1e-6). These numerical contracts do not certify
fluency, pleasantness or the absence of metallic timbre in the complete TTS.
The full compact student still requires listening evaluation before a full
corpus or release is selected. Earlier versions and original auditions remain
immutable; nothing has been published remotely.


Format 5 keeps the existing inference command:

```bash
python -m tiny_broca.infer --checkpoint /path/to/v2-pilot.pt \
  --voice M1 --text "Podemos conversar depois do almoço." --output sample.wav
python -m tiny_broca.export --checkpoint /path/to/v2-pilot.pt --output model.onnx
```

Export requires `onnx`; the validation script additionally uses `onnxruntime`.
`scripts/v2_pack_neural.py` merges the corrected experimental acoustic checkpoint
and an explicitly selected decoder into a new format 5 candidate. Its required
flags are `--acoustic-checkpoint`, `--decoder-checkpoint` and `--output`.
It rejects an existing output path rather than replacing an earlier candidate.
The decoder upstream license and both source hashes/recipes are retained.
