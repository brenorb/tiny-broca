"""Pack the fixed-floor pilot and compact decoder as a standalone format5 model."""
from pathlib import Path
import argparse,hashlib,json,torch
from tiny_broca.neural_tts import NativeConfig,NativeTinyBroca

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--acoustic-checkpoint',type=Path,required=True)
ap.add_argument('--decoder-checkpoint',type=Path,required=True)
ap.add_argument('--output',type=Path,required=True)
args=ap.parse_args();torch.set_num_threads(4)
if args.output.exists():raise FileExistsError('Use a new candidate path: '+str(args.output))
a=torch.load(args.acoustic_checkpoint,weights_only=True,map_location='cpu');d=torch.load(args.decoder_checkpoint,weights_only=True,map_location='cpu')
assert a['format']=='tiny-broca-experimental-harmonic-native100-v3','only the corrected native floor is accepted'
assert d['format'].startswith('compact-vocos-wide512-mlp128')
config=NativeConfig.from_dict({**a['config'],'n_mels':100})
weights={**a['model'],**{'vocoder.'+k:v for k,v in d['model'].items()}}
model=NativeTinyBroca(config,weights['harmonic_filters']);model.load_native_weights(weights)
count=sum(p.numel() for p in model.parameters());assert count==4924843
state={'format_version':5,'architecture':'native-harmonic-neural','status':'pilot, not a completed v2 release','config':config.to_dict(),'model':model.state_dict(),'frontend':a['frontend'],'step':a['step'],'synthesis':{'voiced_vowels':False,'unvoiced_noise':False,'native_prior_strength':.5,'native_log_floor':1e-7},'provenance':{'acoustic_sha256':sha(args.acoustic_checkpoint),'decoder_sha256':sha(args.decoder_checkpoint),'acoustic_recipe':a['recipe'],'decoder_recipe':d['recipe'],'pretrained_decoder':True,'decoder_upstream':'charactr/vocos-mel-24khz','decoder_upstream_revision':'0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21','decoder_upstream_license':'MIT; see LICENSES/MIT-vocos.txt','text_weights':'transfer from legacy v1 through separately recorded new-voice pilot stages','pack_script_sha256':sha(Path(__file__))}}
args.output.parent.mkdir(parents=True,exist_ok=True);temp=args.output.with_suffix('.tmp');torch.save(state,temp);temp.replace(args.output)
meta={k:v for k,v in state.items() if k!='model'};meta.update(parameters=count,bytes=args.output.stat().st_size,sha256=sha(args.output));args.output.with_suffix('.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2));print(json.dumps({k:meta[k] for k in ['parameters','bytes','sha256','status']}))
