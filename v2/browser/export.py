"""Export immutable v2 weights for ONNX Runtime Web1.31.1/WASM with float64 phase."""
import ast
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parent
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--bundle',type=Path,required=True,help='Downloaded v2 CPU bundle.')
parser.add_argument('--output',type=Path,required=True,help='New browser asset directory.')
args=parser.parse_args()
PROJECT=ROOT.parent.parent
BUNDLE=args.bundle.resolve()
OUTPUT=args.output.resolve();OUTPUT.mkdir(parents=True,exist_ok=True)
spec=importlib.util.spec_from_file_location('v2api',BUNDLE/'api.py')
api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)
model,inference,frontend,profile=api.load_bundle()
def export_expm1(graph,value):
    # Evaluate in double before rounding back, avoiding cancellation in float32 exp(x)-1.
    return graph.op('Cast',graph.op('Sub',graph.op('Exp',graph.op('Cast',value,to_i=11)),
        graph.op('Constant',value_t=torch.tensor(1.,dtype=torch.float64))),to_i=1)
torch.onnx.register_custom_op_symbolic('aten::expm1',export_expm1,17)
package=model.__module__.rsplit('.',1)[0]
base_path=PROJECT/'v2/training/runtime-fp64/src/tiny_broca/export.py'
spec=importlib.util.spec_from_file_location(package+'.export',base_path)
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
runtime_model=sys.modules[model.__module__]

# Use the existing, tested ONNX algebra except for the three numerically material details.
tree=ast.parse(base_path.read_text())
cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Exportable')
function=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='forward')
source=ast.get_source_segment(base_path.read_text(),function)
source=source.replace('(torch.exp(output[..., 0].clamp(0, math.log1p(400))) - 1)',
                      'torch.expm1(output[..., 0].clamp(0, math.log1p(400)))')
source=source.replace('mean + (prosody[..., 0] - mean) * pitch_range',
                      'prosody[..., 0] + (prosody[..., 0] - mean) * (pitch_range - 1)')
namespace=dict(vars(base));exec(source,namespace)


class FaithfulExport(base.Exportable):
    forward=namespace['forward']

    def _pulses(self,f0):
        c=self.model.config
        return runtime_model.pulse_train(f0,c.sample_rate,c.hop,c.harmonic_limit)


wrapper=FaithfulExport(model,external_noise=True).eval()
text='O resultado foi 3,75, acima do valor esperado.'
prepared,_=profile.prepare(text);phones=frontend.phonemize(prepared)
tokens=torch.tensor([phones.ids]);stress=torch.tensor([phones.stress]);voice=torch.tensor([1])
one=lambda n:torch.tensor([n],dtype=torch.float32)
inputs=(tokens,stress,voice,one(1),one(0),one(1),torch.randn(1,model.config.max_frames*model.config.hop,generator=torch.Generator().manual_seed(42)))
path=OUTPUT/'model.onnx'
axes={'tokens':{1:'tokens'},'stress':{1:'tokens'},'noise':{1:'noise_samples'},'audio':{1:'samples'},'durations':{1:'tokens'}}
torch.onnx.export(wrapper,inputs,path,input_names=[*base.INPUTS,'noise'],output_names=['audio','durations'],dynamic_axes=axes,opset_version=17,do_constant_folding=True,dynamo=False)

import shutil
shutil.copy2(BUNDLE/'runtime/tiny_broca/text.py',OUTPUT/'text.py')
shutil.copy2(BUNDLE/'pronunciation_profile.py',OUTPUT/'pronunciation_profile.py')
shutil.copy2(ROOT/'frontend_bridge.py',OUTPUT/'frontend_bridge.py')
noise=torch.randn(model.config.max_frames*model.config.hop,generator=torch.Generator().manual_seed(42)).numpy().astype('<f4')
noise.tofile(OUTPUT/'noise-seed42.f32')
config={'release':'v2-browser-r01','checkpoint_sha256':hashlib.sha256((BUNDLE/'model.pt').read_bytes()).hexdigest(),
    'parameters':sum(p.numel() for p in model.parameters()),'sample_rate':24000,'hop':256,'max_frames':3000,'max_tokens':512,
    'voices':['F1','M1'],'model':model.config.to_dict(),'oscillator_phase_precision':'float64','default_seed':42,
    'ort_web_version':'1.31.1','browser_version':'v2-web-r01-'+hashlib.sha256((ROOT/'worker.js').read_bytes()).hexdigest()[:12],
    'files':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in OUTPUT.iterdir() if f.name in ['model.onnx','noise-seed42.f32','text.py','pronunciation_profile.py','frontend_bridge.py']}}
(OUTPUT/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
(OUTPUT/'version.txt').write_text(config['browser_version']+'\n')
print(json.dumps({'output':str(OUTPUT),'model_bytes':path.stat().st_size,'checkpoint_sha256':config['checkpoint_sha256']}))
