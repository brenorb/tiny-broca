# Local CPU demo

Install `pip install -r v2/demo_cpu/requirements.txt`, then run `python v2/demo_cpu/app.py`. The app downloads the immutable v2 model and provides arbitrary-text CPU generation in your browser. No paid inference API is used. Public HF CPU Gradio hosting requires a PRO plan as of this release; the hosted public listening demo is static and prerecorded.

To fetch the public listening-demo audio into a source checkout for static deployment:

```bash
hf download brenorb/tiny-broca-v2 --repo-type space --revision v2 --include "audio/*" --local-dir web/public/v2
```
