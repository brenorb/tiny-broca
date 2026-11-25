import unittest
import torch
from helpers import small_config
from tiny_broca.train import TrainingSystem, transfer_new_voices

class NewVoiceTransferTests(unittest.TestCase):
    def test_shared_weights_transfer_without_old_identity_or_waveform_heads(self):
        torch.set_num_threads(1)
        source=TrainingSystem(small_config())
        with torch.no_grad():
            for p in source.parameters(): p.fill_(.123)
        target=TrainingSystem(small_config())
        before={k:v.clone() for k,v in target.state_dict().items()}
        snapshot={k:v.clone() for k,v in source.state_dict().items()}
        result=transfer_new_voices(target,{"system":snapshot})
        reset=tuple(result["reset_prefixes"])
        transferred=0
        for k,v in target.state_dict().items():
            torch.testing.assert_close(v, before[k] if k.startswith(reset) else snapshot[k])
            if not k.startswith(reset): transferred+=1
        self.assertGreater(transferred,10)
        self.assertTrue(any(k.startswith('model.vocoder.') for k in result['new']))
        for k,v in source.state_dict().items(): torch.testing.assert_close(v,snapshot[k])

    def test_mixed_excitation_training_has_finite_loss_and_waveform_gradients(self):
        from tiny_broca.data import collate
        from helpers import sample
        c=small_config(); system=TrainingSystem(c)
        system.switched_excitation=True
        system.model.vocoder.mix_excitation((3500,5000),.0015)
        loss,terms,_=system.objective(collate([sample(c)]),teacher_probability=1.)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for head in (system.model.vocoder.harmonic,system.model.vocoder.noise):
            self.assertTrue(torch.isfinite(head.weight.grad).all())
            self.assertGreater(float(head.weight.grad.abs().sum()),0)

    def test_recorded_voicing_setting_roundtrips_and_matches_export_wrapper(self):
        import tempfile,math
        from pathlib import Path
        from helpers import sample
        from tiny_broca.train import export_model
        from tiny_broca.infer import load_model
        from tiny_broca.export import Exportable
        c=small_config(); model=TrainingSystem(c).model.eval()
        with torch.no_grad():
            model.duration.out.weight.zero_();model.duration.out.bias.fill_(math.log1p(3))
            model.prosody_head.weight.zero_();model.prosody_head.bias[1]=-3.
            for head in (model.vocoder.harmonic,model.vocoder.noise):head.weight.normal_(std=.02)
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'inference.pt'
            export_model(model,p,0,synthesis={"unvoiced_noise":True,"voiced_vowels":False})
            loaded=load_model(p);self.assertFalse(loaded.voiced_vowels)
            x=sample(c);tokens=x['tokens'][None];stress=x['stress'][None];voice=torch.tensor([0])
            wave,ns,_=loaded.synthesize(tokens,stress,torch.tensor([tokens.shape[1]]),voice,voiced_vowels=False,unvoiced_noise=True)
            noise=torch.randn(int(ns[0]),generator=torch.Generator().manual_seed(0))[None]
            with torch.no_grad():actual,_=Exportable(loaded,external_noise=True)(tokens,stress,voice,torch.tensor([1.]),torch.tensor([0.]),torch.tensor([1.]),noise)
            torch.testing.assert_close(actual,wave,atol=5e-4,rtol=1e-3)
