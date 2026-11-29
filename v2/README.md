---
language: [pt]
license: apache-2.0
pipeline_tag: text-to-speech
tags: [tiny-broca, tiny-voca, pytorch, brazilian-portuguese, source-filter]
datasets: [brenorb/tiny-broca-v2]
model-index:
- name: tiny-broca v2
  results: []
---
# tiny-broca v2

A 4,533,835-parameter, two-voice Brazilian Portuguese TTS model trained from scratch to 104,000 steps.
24 kHz mono; F1 (female, ZN05) and M1 (male, ZN06), distilled from new ZONOS3 synthetic voices.
The compact source-filter waveform generator is included in the parameter count; no pretrained neural vocoder is required.

[Listening demo](https://huggingface.co/spaces/brenorb/tiny-broca-v2) ·
[Source and recipe](https://github.com/brenorb/tiny-broca/tree/v2/v2) ·
[Training dataset](https://huggingface.co/datasets/brenorb/tiny-broca-v2) ·
[Previous releases](https://huggingface.co/brenorb/tiny-broca)

## Run on CPU

```bash
hf download brenorb/tiny-broca-v2 --revision v2 --local-dir tiny-broca-v2
pip install -r tiny-broca-v2/requirements.txt
python tiny-broca-v2/api.py --voice M1 --text "O conserto ficou pronto ontem." --output speech.wav
```

`api.synthesize(text, voice="F1", seed=42)` returns `(sample_rate, float32_audio)`.
The release verifies its weights and runtime files before loading. Use its bundled CPU runtime:
its oscillator accumulates phase in float64, matching training and evaluation. The v0/v1
float32 runtime or browser ONNX is not interchangeable with this bundle. The original CPU v2 tag is preserved. The additive browser export is documented in [browser runtime r01](https://github.com/brenorb/tiny-broca/tree/main/v2/browser).
The original hosted demo provided prerecorded samples; the new [browser demo](https://tiny-broca-demo.pages.dev/v2/) now generates arbitrary text with a validated float64-oscillator ONNX export. CPU inference remains available; [the previous browser demo](https://tiny-broca-demo.pages.dev) remains available.

The PT-BR frontend retains 1,079 loanword adaptations, number/date/currency handling and stress cues.
A small versioned profile uses the closed-e cue for explicit singular noun phrases such as “o conserto”.
Sentence splitting, seed 42 and a global peak limit of 0.99 match the evaluation adapter; no EQ or pitch filters are applied.

For arbitrary text with a web interface, run the [local Gradio demo](https://github.com/brenorb/tiny-broca/tree/main/v2/demo_cpu). Hosted CPU Gradio required a PRO subscription at publication time; the browser demo avoids that requirement. No subscription or paid compute was started.

## Matched local Open TTS protocol evaluation

All 100 Portuguese MiniMax and 82 clean ZTTS2 texts, both voices, each version (1,092 clips).
Qwen3-ASR-1.7B-hf at bcd2b5b7f32b480ab5790554cfa8347f246a14f3, bfloat16 on Apple MPS,
Portuguese hint, greedy decoding. Official normalizer/scorer at
2cc0ea1164a61019dca2b1cc18656ab3cc77c2ca; identical scorer results in all 12 groups.

|Version|Voice|MiniMax WER|ZTTS2 WER|Macro WER|
|---|---|---:|---:|---:|
|v0|F1|1.13%|2.62%|1.88%|
|v0|M1|1.04%|2.99%|2.02%|
|v1|F1|0.80%|2.68%|1.74%|
|v1|M1|0.71%|2.52%|1.61%|
|v2|F1|0.90%|2.78%|1.84%|
|v2|M1|0.80%|2.42%|1.61%|

v2 improves over the matched v0 control; v1 still has lower F1 WER, and M1 is tied at the displayed precision.
The public [Open TTS leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard)
published v0/F1 at 2.02% and sixth place on 28 November 2026. Its MiniMax result is 1.43%,
versus 1.13% locally; hardware/batching/ASR execution differs. These local numbers do not establish a new official rank.
See [full results and raw transcripts](https://huggingface.co/brenorb/tiny-broca-v2/tree/main/evaluation) for revisions, error counts and protocol details.
No exact canonical text overlap was found with the admitted v2 training/validation/development manifests.
The 40 separately reserved final texts remain unused.

## Training and limits

836 training clips, 52 validation clips, 28 development clips; both voices equally represented.
Teacher: Zyphra/ZONOS3-Mini at 2921b8821772b0bd10a04456863d21abf9d2f283, native
Leonor_pt_F_1 and Thiago_pt_M_1 embeddings with the pinned controls in the dataset voice profiles.
No clone of a synthetic audition was used. Architecture/recipe follow tiny-voca, with the original
float64 phase oscillator and adversarial refinement after 8k steps. Code includes the local MPS/CPU training adapter.

WER measures word recognition, not pleasantness, vowel quality, metallic timbre or question intonation.
This release does not claim that metallicity or prosody is fully solved. Foreign names, acronyms and
long/complex passages can still fail. The corpus is much smaller than v1's, so the evaluation has limited coverage.

Code and weights: Apache-2.0. Training data: CC BY 4.0, separately documented.
Based on [n4ze3m/tiny-voca](https://github.com/n4ze3m/tiny-voca); original architecture by Muhammed Nazeem.
