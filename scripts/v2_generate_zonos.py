"""Generate a resumable, isolated Zonos corpus with approved native embeddings.

No playback or training. Inputs already contain written and spoken forms.
"""
import argparse,os,sys,json,time,hashlib,fcntl,subprocess
from importlib.metadata import version
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(path,value):
 t=path.with_suffix(path.suffix+'.tmp');t.write_text(json.dumps(value,ensure_ascii=False,indent=2));os.replace(t,path)
def main():
 ap=argparse.ArgumentParser(description=__doc__)
 for k in ['runtime','weights','voices','texts','output']:ap.add_argument('--'+k,type=Path,required=True)
 args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
 lock=(args.output/'generation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 import torch,numpy as np,soundfile as sf
 from scipy.signal import resample_poly
 sys.path[:0]=[str(args.runtime/'model/src'),str(args.runtime/'servers/mlx/src')]
 from zonos3_mlx.engine import Engine
 from zonos3_mlx.scheduler import Scheduler
 from zonos3.tts.plan import Speaker
 config=json.loads(args.voices.read_text());voices=config['voices']
 sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
 from tiny_broca.journal import recover
 runtime_revision=subprocess.check_output(['git','-C',str(args.runtime),'rev-parse','HEAD'],text=True).strip()
 assert all(v['runtime_revision']==runtime_revision for v in voices.values()),'Runtime revision differs from approved profiles'
 packages={name:version(name) for name in ['torch','mlx','numpy','soundfile','gguf','transformers','tokenizers']}
 identity={'voices_sha256':sha(args.voices),'texts_sha256':sha(args.texts),'output_rate':24000,'gain_policy':'rms -22dBFS, peak .94, global gain only','script_sha256':sha(__file__)}
 for p,info in next(iter(voices.values()))['weights'].items():
  assert sha(args.weights/p)==info['sha256'],'Teacher weight changed: '+p
 state=args.output/'generation.json'
 if state.exists() and json.loads(state.read_text())['identity']!=identity:raise ValueError('Generation identity changed; use a new directory')
 atomic(state,{'identity':identity,'complete':False,'voices':voices})
 done={}
 journal=args.output/'generated.jsonl'
 for r in recover(journal):
  assert sha(args.output/r['audio'])==r['audio_sha256'],'Committed WAV changed';done[r['id']]=r
 torch.set_num_threads(4)
 engine=Engine.load(args.weights/'backbone-ptq.gguf',zac=[str(args.weights/'zac-keep2.gguf')],max_frames=850)
 scheduler=Scheduler(engine,batch=1);scheduler.start(warmup=False)
 speakers={}
 for label,v in voices.items():
  p=args.runtime/('assets/default_voices/Portuguese/'+v['source_voice']+'.embedding.npy')
  assert sha(p)==v['source_embedding_sha256'],'Embedding changed'
  speakers[label]=Speaker(mode='embedding',embedding=torch.from_numpy(np.load(p).astype(np.float32)))
 texts=[json.loads(l) for l in args.texts.read_text().split('\n') if l]
 try:
  with journal.open('a') as stream:
   for text in texts:
    for label,v in voices.items():
     cid=text['id']+'_'+label
     if cid in done:continue
     req={'text':text['spoken_form'],'language':'pt_br','text_normalization':False,'stream':False,'speaker_mode':'embedding','seed':v['seed'],'max_tokens':720,'controls':v['controls']}
     t=time.time();result=scheduler.synthesize(req,speaker=speakers[label]);a=np.asarray(result.pcm,dtype=np.float32)
     assert a.ndim==1 and a.size and np.isfinite(a).all(),'Non-finite/empty teacher audio'
     a=resample_poly(a,80,147).astype(np.float32)
     rms=float(np.sqrt(np.mean(a*a)));peak=float(np.max(np.abs(a)))
     if not 1<len(a)/24000<32 or rms<1e-5:raise ValueError('Teacher duration/silence gate failed for '+cid)
     gain=min(10**(-22/20)/rms,.94/max(peak,1e-9));a*=gain
     rel=Path('audio')/(cid+'.flac');p=args.output/rel;p.parent.mkdir(exist_ok=True)
     sf.write(p,a,24000,subtype='PCM_24')
     r={**text,'id':cid,'text_id':text['id'],'voice':label,'candidate':v['candidate'],'audio':str(rel),'text':text['spoken_form'],'written_form':text['text'],'request':req,'actual_seed':result.seed,'seconds':len(a)/24000,'generation_seconds':time.time()-t,'gain':gain,'audio_sha256':sha(p),'teacher_model':config['teacher'],'teacher_revision':v['hf_revision'],'source_license':text.get('text_source_license','project-own'),'teacher_model_license':'Apache-2.0 (pinned teacher card)','runtime_revision':runtime_revision,'runtime_packages':packages,'teacher_mode':'direct embedding; no clone of clone'}
     stream.write(json.dumps(r,ensure_ascii=False)+'\n');stream.flush();os.fsync(stream.fileno());done[cid]=r
     print(json.dumps({'generated':len(done),'total':2*len(texts),'id':cid,'seconds':r['seconds']}),flush=True)
 finally:scheduler.stop()
 atomic(state,{'identity':identity,'complete':len(done)==len(texts)*len(voices),'clips':len(done),'voices':voices})
 for split in ['train','validation','test']:
  (args.output/(split+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in done.values() if r['split']==split))
if __name__=='__main__':main()
