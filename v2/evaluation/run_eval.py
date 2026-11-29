"""tiny-broca v2 backend for the official Open TTS generation stage.

Clone huggingface/open-tts-leaderboard at the revision in evaluation/metrics.json.
Run with PYTHONPATH=/path/to/open-tts-leaderboard/scripts, then use its unmodified
transformers/transcribe.py and scripts/score_model.py for stages 2 and 4.
"""
import argparse
import importlib.util
import time
from pathlib import Path

import soundfile as sf
from huggingface_hub import snapshot_download
from run_eval_utils import add_common_args, load_tts_dataset, output_paths, manifest_entry, write_entry, wav_rel_path


def main(args):
    root=Path(snapshot_download(args.model_id,revision='v2',allow_patterns=[
        'model.pt','runtime/**','api.py','pronunciation_profile.py','integrity.json']))
    spec=importlib.util.spec_from_file_location('tiny_broca_v2_api',root/'api.py')
    api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api);api.load_bundle()
    paths=output_paths(args,'' if args.voice=='F1' else '_m1')
    dataset=load_tts_dataset(args)
    for row in list(dataset)[:args.warmup_steps]:api.synthesize(row[args.text_column],args.voice,args.seed)
    manifest=Path(paths.manifest_path)
    if manifest.exists():raise RuntimeError('Manifest already exists; preserve it or choose another results directory')
    with manifest.open('w') as stream:
        for row in dataset:
            started=time.perf_counter()
            sr,wave=api.synthesize(row[args.text_column],args.voice,args.seed)
            elapsed=time.perf_counter()-started
            relative=wav_rel_path(paths.dataset_dir_name,row['id'])
            path=Path(paths.model_dir)/relative
            path.parent.mkdir(parents=True,exist_ok=True)
            sf.write(path,wave,sr,subtype='PCM_16')
            write_entry(stream,manifest_entry(relative,len(wave)/sr,elapsed,row[args.text_column]))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument('--model_id',default='brenorb/tiny-broca-v2')
    parser.add_argument('--voice',choices=['F1','M1'],default='F1')
    parser.set_defaults(device='cpu')
    main(parser.parse_args())
