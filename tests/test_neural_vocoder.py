"""Native representation and real-iSTFT contracts independent of release weights."""
from pathlib import Path
import numpy as np
import pytest
import torch
from tiny_broca.neural_vocoder import NativeMelFeatures, RealISTFT, NeuralDecoder


def test_native_features_match_pinned_official_fixture():
    fixture = Path(__file__).parent / 'fixtures' / 'native-mel100.npz'
    with np.load(fixture) as z:
        features = NativeMelFeatures(torch.from_numpy(z['filters']), torch.from_numpy(z['window']))
        actual = features(torch.from_numpy(z['wave'])[None])[0]
        expected = torch.from_numpy(z['mel'])
    torch.testing.assert_close(actual, expected, atol=5e-5, rtol=1e-6)
    assert features.identity['log_floor'] == 1e-7
    assert actual.shape[0] == 100


def test_real_istft_matches_torch_at_multiple_lengths_and_has_finite_gradients():
    synth = RealISTFT()
    generator = torch.Generator().manual_seed(44)
    for frames in [3, 53, 351]:
        params = torch.randn(2, frames, 1026, generator=generator)
        mag, phase = params.chunk(2, -1)
        expected = torch.istft(torch.polar(mag.exp().clamp(max=100), phase).transpose(1, 2),
                               1024, 256, window=synth.window, center=True)
        torch.testing.assert_close(synth(params), expected, atol=2e-6, rtol=1e-5)
    params = torch.randn(1, 12, 1026, generator=generator, requires_grad=True)
    synth(params).square().mean().backward()
    assert torch.isfinite(params.grad).all()


def test_decoder_preserves_loaded_window_and_rejects_incompatible_window():
    decoder = NeuralDecoder(width=32, inner=16, layers=2)
    state = decoder.state_dict()
    # A supported historical torch window differs by an ULP. Load it exactly
    # and rebuild fixed kernels, rather than replacing it with today's window.
    window = state['head.istft.window'].clone()
    window[300] = torch.nextafter(window[300], torch.tensor(float('inf')))
    state['head.istft.window'] = window
    decoder.load_decoder_state(state)
    assert torch.equal(decoder.head.istft.window, window)
    torch.testing.assert_close(decoder.head.istft.window_sq.flatten(), window.square(), atol=0, rtol=0)
    state['head.istft.window'] = window + .01
    with pytest.raises(ValueError, match='window'):
        decoder.load_decoder_state(state)
