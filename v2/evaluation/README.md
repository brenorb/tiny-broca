# Evaluation records

All 1,092 raw transcripts are retained (three versions, two voices, 182 texts each).
The audio paths and timings of the local run are omitted; generated audio SHA256s are retained.
No samples were excluded. TTS generation had zero failures. No sample exceeded the ASR's 30s cap.
Dataset WER is pooled, capped at 100% per utterance, then macro-averaged over two datasets per voice.
The unmodified official scorer and the reporting adapter matched exactly in all 12 version/voice/dataset groups.
The source revision, ASR revision, dataset revisions, and local hardware differences are in metrics.json.

MiniMax original reference text is from https://huggingface.co/datasets/hf-audio/minimax_eval
(CC BY-SA 4.0; original https://huggingface.co/datasets/MiniMaxAI/TTS-Multilingual-Test-Set).
ZTTS2 reference text is from https://huggingface.co/datasets/hf-audio/ztts2_eval_mini
(clean/FLEURS-R, CC BY 4.0; original https://github.com/Zyphra/ZTTS2-Eval).
Those text licenses apply to the corresponding evaluation records, separately from the Apache-2.0 model/code license.
These are evaluation examples, not v2 training data.
