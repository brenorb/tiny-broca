from pathlib import Path
import math
import numpy as np
import pytest
import torch

from tiny_broca.config import Config
from tiny_broca.neural_tts import NativeConfig, NativeTinyBroca
from tiny_broca.infer import load_model
from tiny_broca.export import export, make_exportable
from tiny_broca.prepare import extract
from tiny_broca.text import frontend_fingerprint


def tiny_native():
    with np.load(Path(__file__).parent / 'fixtures/native-mel100.npz') as z:
        filters = torch.from_numpy(z['filters'])
    c = NativeConfig(channels=32, heads=4, feedforward=64, predictor_channels=16,
                     encoder_layers=1, prosody_layers=1, dropout=0,
                     decoder_width=32, decoder_inner=16, decoder_layers=2)
    model = NativeTinyBroca(c, filters).eval()
    with torch.no_grad():
        model.duration.out.weight.zero_()
        model.duration.out.bias.copy_(torch.tensor([math.log1p(3), 1.]))
    return model


def test_native_config_cannot_enter_legacy_feature_pipeline():
    assert Config().n_mels == 80 and NativeConfig().n_mels == 100
    assert Config().acoustic_fingerprint != NativeConfig().acoustic_fingerprint
    with pytest.raises(ValueError, match='NativeMelFeatures'):
        extract(np.zeros(24000, dtype=np.float32), NativeConfig())
    with pytest.raises(ValueError, match='filterbank'):
        NativeTinyBroca(NativeConfig(), torch.zeros(513,100))


def test_native_checkpoint_roundtrip_and_padding_preserve_audio(tmp_path):
    model = tiny_native()
    tokens = torch.tensor([[1,18,19,20,21,22,23,2], [1,24,25,26,2,0,0,0]])
    stress = torch.zeros_like(tokens); lengths = torch.tensor([8,5]); voices = torch.tensor([0,1])
    path = tmp_path/'native.pt'
    torch.save({'format_version':5, 'architecture':'native-harmonic-neural',
                'config':model.config.to_dict(), 'model':model.state_dict(),
                'frontend':{'fingerprint':frontend_fingerprint()}}, path)
    loaded = load_model(path)
    bad = torch.load(path, map_location='cpu', weights_only=True)
    bad['synthesis'] = {'unvoiced_noise': True}
    bad_path = tmp_path/'incompatible-policy.pt'
    torch.save(bad, bad_path)
    with pytest.raises(ValueError, match='source-filter synthesis'):
        load_model(bad_path)
    both, sizes, _ = loaded.synthesize(tokens,stress,lengths,voices)
    for row, n in enumerate(lengths.tolist()):
        single, size, _ = model.synthesize(tokens[row:row+1,:n],stress[row:row+1,:n],lengths[row:row+1],voices[row:row+1])
        assert int(size[0]) == int(sizes[row])
        torch.testing.assert_close(both[row,:int(size[0])],single[0],atol=2e-5,rtol=1e-5)
    with pytest.raises(ValueError, match='external noise'):
        make_exportable(loaded, external_noise=True)


def test_native_onnx_public_inputs_work_at_other_lengths_and_pitch(tmp_path):
    ort = pytest.importorskip('onnxruntime')
    pytest.importorskip('onnx')
    model = tiny_native(); path = tmp_path/'native.onnx';export(model,path)
    opts=ort.SessionOptions();opts.intra_op_num_threads=2
    session=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
    for ids,voice,speed,shift,range_ in [([1,18,19,20,2],0,1.,0.,1.),([1,21,22,23,24,25,26,2],1,1.1,.05,.8)]:
        tokens=torch.tensor([ids]);stress=torch.zeros_like(tokens);voices=torch.tensor([voice])
        ref,sizes,details=model.synthesize(tokens,stress,torch.tensor([len(ids)]),voices,speed,shift,pitch_range=range_)
        feed={'tokens':tokens.numpy(),'stress':stress.numpy(),'voice':voices.numpy(),
              'speed':np.array([speed],np.float32),'pitch_shift':np.array([shift],np.float32),'pitch_range':np.array([range_],np.float32)}
        actual,durations=session.run(None,feed)
        assert np.array_equal(durations,details['durations'].numpy())
        assert actual.shape[1] == int(sizes[0])
        np.testing.assert_allclose(actual,ref.numpy(),atol=3e-5,rtol=1e-4)
