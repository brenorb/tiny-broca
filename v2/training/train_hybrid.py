"""Run the original trainer through the validated local MPS/CPU adapter.

Preserves CPU and MPS RNG state plus adapter identity in training checkpoints.
This starts a separate experiment; it does not resume a CPU-only run.
"""
import hashlib
import json
import sys
from pathlib import Path
import torch
from hybrid_backend import ROOT, install


def main():
    if '--device' not in sys.argv or sys.argv[sys.argv.index('--device')+1] != 'mps':
        raise ValueError('hybrid adapter requires explicit --device mps')
    if not torch.backends.mps.is_available():
        raise RuntimeError('local Metal device unavailable')
    torch.use_deterministic_algorithms(True)
    train=install()
    identity={'name':'mps-transformers-critics/cpu-fp64-sourcefilter-fft-embeddings-expansion-crops',
              'deterministic_algorithms':True,
              'adapter_sha256':hashlib.sha256((ROOT/'hybrid_backend.py').read_bytes()).hexdigest(),
              'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'model_sha256':hashlib.sha256((ROOT/'runtime-fp64/src/tiny_broca/model.py').read_bytes()).hexdigest()}
    save=train.atomic_save
    load=torch.load
    resume_path=None
    resumed_state=None
    checked_resume=False
    if '--resume' in sys.argv:
        resume_path=Path(sys.argv[sys.argv.index('--resume')+1]).resolve()

    def checkpoint_save(value,path):
        if 'torch_rng' in value:
            value['mps_rng']=torch.mps.get_rng_state().cpu()
            value['compute_backend']=identity
        save(value,path)

    def checkpoint_load(path,*args,**kwargs):
        nonlocal resumed_state
        value=load(path,*args,**kwargs)
        if resume_path is not None and Path(path).resolve()==resume_path:
            if value.get('compute_backend')!=identity or 'mps_rng' not in value:
                raise ValueError('cannot exactly resume: hybrid runtime identity or MPS RNG missing/different')
            torch.mps.set_rng_state(value['mps_rng'].cpu())
            resumed_state=value
        return value

    optimize=train.optimize_step
    def checked_optimize(system,critics,optimizer,critic_optimizer,batch,step,recipe):
        nonlocal checked_resume
        if resumed_state is not None and not checked_resume:
            count=0
            def same(a,b,path):
                nonlocal count
                if isinstance(a,torch.Tensor):
                    assert torch.equal(a.cpu(),b.cpu()),path
                    count+=1
                elif isinstance(a,dict):
                    assert a.keys()==b.keys(),path
                    for key in a:same(a[key],b[key],path+'.'+str(key))
                elif isinstance(a,(tuple,list)):
                    assert len(a)==len(b),path
                    for i,(x,y) in enumerate(zip(a,b)):same(x,y,path+'.'+str(i))
                else:assert a==b,(path,a,b)
            same(system.state_dict(),resumed_state['system'],'system')
            same(critics.state_dict(),resumed_state['critics'],'critics')
            same(optimizer.state_dict(),resumed_state['optimizer'],'optimizer')
            same(critic_optimizer.state_dict(),resumed_state['critic_optimizer'],'critic_optimizer')
            same(torch.get_rng_state(),resumed_state['torch_rng'],'CPU RNG')
            same(torch.mps.get_rng_state(),resumed_state['mps_rng'],'MPS RNG')
            assert step==resumed_state['step']
            report={'step_before_first_resumed_update':step,'tensor_count':count,
                    'all_model_critic_optimizer_and_RNG_values_restored_bit_exact':True}
            output=Path(sys.argv[sys.argv.index('--output')+1])
            (output/'resume-entry-check.json').write_text(json.dumps(report,indent=2)+'\n')
            checked_resume=True
        return optimize(system,critics,optimizer,critic_optimizer,batch,step,recipe)

    train.atomic_save=checkpoint_save
    train.optimize_step=checked_optimize
    torch.load=checkpoint_load
    train.main()


if __name__=='__main__':main()
