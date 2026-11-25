# SPDX-License-Identifier: MIT
"""Native mel features and portable neural vocoder for tiny-broca v2.

ConvNeXt topology follows Vocos (Copyright (c) 2023 Charactr Inc., MIT).
See LICENSES/MIT-vocos.txt. The real inverse transform has no learned parameters.
No Vocos, Encodec or torchaudio import is needed to run the decoder.
"""
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F


class NativeMelFeatures(nn.Module):
    """Exact control-D feature representation, separate from legacy mel80.

    ``filters`` is the pinned native HTK amplitude filterbank [513,100].
    Prepared audio has T*256 samples and produces T+1 centered mel frames.
    """

    def __init__(self, filters, window):
        super().__init__()
        if filters.shape != (513, 100) or not torch.isfinite(filters).all():
            raise ValueError("expected a finite native filterbank[513,100]")
        if window.shape != (1024,) or not torch.allclose(window.cpu(), torch.hann_window(1024), atol=1e-6, rtol=0):
            raise ValueError("expected a pinned periodicHann1024 analysis window")
        self.register_buffer("filters", filters.detach().clone())
        self.register_buffer("window", window.detach().clone())

    @property
    def identity(self):
        return {"kind": "vocos-htk-amplitude100", "version": 1,
                "sample_rate": 24000, "n_fft": 1024, "hop": 256,
                "center": True, "padding": "reflect", "power": 1,
                "log_floor": 1e-7,
                "filterbank_sha256": hashlib.sha256(
                    self.filters.detach().cpu().numpy().tobytes()).hexdigest(),
                "analysis_window_sha256": hashlib.sha256(
                    self.window.detach().cpu().numpy().tobytes()).hexdigest()}

    def forward(self, wave):
        spectrum = torch.stft(wave, 1024, 256, win_length=1024,
                              window=self.window, center=True,
                              pad_mode="reflect", normalized=False,
                              onesided=True, return_complex=True)
        mel = self.filters.T @ spectrum.abs()
        return mel.clamp_min(1e-7).log()


class ConvNeXtBlock(nn.Module):
    def __init__(self, width, inner, layers):
        super().__init__()
        self.dwconv = nn.Conv1d(width, width, 7, padding=3, groups=width)
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.pwconv1 = nn.Linear(width, inner)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(inner, width)
        self.gamma = nn.Parameter(torch.ones(width) / layers)

    def forward(self, x):
        y = self.dwconv(x).transpose(1, 2)
        y = self.pwconv2(self.act(self.pwconv1(self.norm(y))))
        return x + (self.gamma * y).transpose(1, 2)


class Backbone(nn.Module):
    def __init__(self, width=512, inner=128, layers=8):
        super().__init__()
        self.embed = nn.Conv1d(100, width, 7, padding=3)
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.convnext = nn.ModuleList(ConvNeXtBlock(width, inner, layers)
                                     for _ in range(layers))
        self.final_layer_norm = nn.LayerNorm(width, eps=1e-6)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Conv1d, nn.Linear)):
            nn.init.trunc_normal_(module.weight, std=.02)
            nn.init.zeros_(module.bias)

    def forward(self, mel):
        x = self.norm(self.embed(mel).transpose(1, 2)).transpose(1, 2)
        for block in self.convnext:
            x = block(x)
        return self.final_layer_norm(x.transpose(1, 2))


class RealISTFT(nn.Module):
    """Centered1024/256 inverse transform using real portable operators."""
    def __init__(self):
        super().__init__()
        window = torch.hann_window(1024)
        self.register_buffer("window", window)
        self.rebuild_kernels()

    def rebuild_kernels(self):
        # Preserve the exact checkpoint window. Hann implementations can differ
        # by an ULP between PyTorch versions; do not silently replace its values.
        window = self.window.detach().cpu()
        device = self.window.device
        angle = (2 * math.pi * torch.arange(513, dtype=torch.float64)[:, None]
                 * torch.arange(1024, dtype=torch.float64)[None] / 1024)
        weights = torch.full((513, 1), 2 / 1024, dtype=torch.float64)
        weights[0] = weights[-1] = 1 / 1024
        self.register_buffer("cosine", (angle.cos() * weights * window.double()).float().to(device), persistent=False)
        self.register_buffer("sine", (-angle.sin() * weights * window.double()).float().to(device), persistent=False)
        self.register_buffer("window_sq", window.square().reshape(4, 256).to(device), persistent=False)

    def forward(self, params):
        logmag, phase = params.chunk(2, -1)
        mag = logmag.exp().clamp(max=100)
        frames = (mag * phase.cos()) @ self.cosine + (mag * phase.sin()) @ self.sine
        quarters = frames.reshape(frames.shape[0], frames.shape[1], 4, 256)
        wave = sum(F.pad(quarters[:, :, j], (0, 0, j, 3-j)) for j in range(4))
        ones = torch.ones_like(frames[:, :, :256])
        envelope = sum(F.pad(ones * self.window_sq[j], (0, 0, j, 3-j)) for j in range(4))
        return wave.flatten(1)[:, 512:-512] / envelope.flatten(1)[:, 512:-512].clamp_min(1e-8)


class FourierHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.out = nn.Linear(width, 1026)
        self.istft = RealISTFT()

    def forward(self, hidden):
        return self.istft(self.out(hidden))


class NeuralDecoder(nn.Module):
    def __init__(self, width=512, inner=128, layers=8):
        super().__init__()
        self.backbone = Backbone(width, inner, layers)
        self.head = FourierHead(width)

    def load_decoder_state(self, state):
        window = state.get("head.istft.window")
        if window is None or window.shape != (1024,) or not torch.allclose(window.cpu(), torch.hann_window(1024), atol=1e-6, rtol=0):
            raise ValueError("unsupported synthesis window; expected periodicHann1024")
        self.load_state_dict(state, strict=True)
        self.head.istft.rebuild_kernels()

    def forward(self, mel):
        return self.head(self.backbone(mel))
