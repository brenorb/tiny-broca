"""Experimental MPS compute adapter; original oscillator and FFT stay on CPU.

No changes to objectives, loss weights, schedules or checkpoint parameter keys.
This module is NOT used by the running CPU training experiment.
"""
import sys
import types
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'runtime-fp64/src'))


def install():
    from tiny_broca import losses, model, train
    if getattr(train,'hybrid_installed',False):
        return train
    train.hybrid_installed=True
    original_source=model.SourceFilter
    original_spectral=train.SpectralLoss
    original_system=train.TrainingSystem
    original_magnitude=losses.magnitude
    original_expand=model.TinyBroca.expand
    original_crops=train.crops

    def cpu(x):
        return x.to('cpu') if isinstance(x,torch.Tensor) else x

    class CPUBackedSourceFilter(original_source):
        def forward(self, hidden, f0, lengths, noise=None, phase=None, voicing=None, voiced_noise=None):
            device=hidden.device
            result=super().forward(cpu(hidden),cpu(f0),cpu(lengths),noise=cpu(noise),phase=cpu(phase),
                                   voicing=cpu(voicing),voiced_noise=cpu(voiced_noise))
            return result.to(device)

    class CPUBackedSpectralLoss(original_spectral):
        def forward(self, predicted, target, lengths):
            device=predicted.device
            result=super().forward(cpu(predicted),cpu(target),cpu(lengths))
            return tuple(x.to(device) for x in result)

    class CPUBackedEmbedding(torch.nn.Embedding):
        def forward(self, indices):
            return super().forward(indices.cpu()).to(indices.device)

    def expand_on_cpu(self, hidden, durations, token_mask, speakers):
        device=hidden.device
        values=original_expand(self,hidden.cpu(),durations.cpu(),token_mask.cpu(),speakers.cpu())
        return tuple(x.to(device) for x in values)

    class HybridSystem(original_system):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            for name in ('tokens','stress','voices','frame_voices'):
                getattr(self.model,name).__class__=CPUBackedEmbedding
            self.model.expand=types.MethodType(expand_on_cpu,self.model)

        def to(self,*args,**kwargs):
            result=super().to(*args,**kwargs)
            if next(self.model.parameters()).device.type=='mps':
                self.model.vocoder.cpu()
                self.spectral.cpu()
                for name in ('tokens','stress','voices','frame_voices','frame_position'):
                    getattr(self.model,name).cpu()
            return result

    def magnitude(wave,fft,hop,window):
        if wave.device.type=='mps':
            return original_magnitude(wave.cpu(),fft,hop,window.cpu()).to(wave.device)
        return original_magnitude(wave,fft,hop,window)

    def crops(fake,real,lengths,size,count):
        device=fake.device
        values=original_crops(fake.cpu(),real.cpu(),lengths.cpu(),size,count)
        return tuple(x.to(device) for x in values)

    model.SourceFilter=CPUBackedSourceFilter
    train.SpectralLoss=CPUBackedSpectralLoss
    train.TrainingSystem=HybridSystem
    losses.magnitude=magnitude
    train.crops=crops
    return train


if __name__=='__main__':
    raise SystemExit('Compute adapter only. Validate with benchmark_hybrid.py before any training use.')
