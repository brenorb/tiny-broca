# v2 browser runtime r01

Arbitrary-text synthesis runs locally in the browser, using ONNX Runtime Web1.31.1/WASM.
The checkpoint, voices and Portuguese frontend are unchanged. The oscillator keeps float64
interpolation, cumulative phase and trigonometry; the neural weights stay float32. WebGPU is not used.

The older Web1.20.1 build could not execute the double trigonometric operators; the newer runtime
was tested directly. No server, paid plan or new model training is required.

Validation: all 364 external test utterances, split into 430 sentences.429 had identical predicted
lengths/durations and at least52.87 dB waveform SNR against the released PyTorch CPU runtime.
One token in the remaining sentence differed by one 256-sample frame (10.67ms), a numerical
rounding difference. The browser export is not bit-exact to PyTorch; this does not establish
new WER, naturalness or absence of metallic timbre. Full results are in validation-summary.json.
The actual browser UI was tested with two new texts, F1 and M1, without automatic playback.

The fixed seed42 noise input is3.072 MB of generated data, not additional learned parameters.
The model remains 4,533,835 parameters; ONNX is 21.37 MB including Fourier/window constants.
The initial page downloads the model and pinned runtimes, then caches its assets.

To rebuild:

```bash
hf download brenorb/tiny-broca-v2 --revision v2 --local-dir v2-bundle
pip install onnx onnxscript
python v2/browser/export.py --bundle v2-bundle --output web/public/v2/assets
```

Serve web/public/v2 on HTTPS. Fetch the published binary assets from the new immutable
`v2-web-r01` revision, folder `browser-r01`, if not rebuilding. The original CPU v2 tag and
previous browser generator are preserved. Listening samples remain at /v2/samples/.
