"""Native harmonic mel + neural waveform synthesis, checkpoint format5.

Legacy source-filter checkpoints keep their Config and format4 implementation.
Format5 is experimental until the full v2 listening/data gates are complete.
"""
from dataclasses import dataclass
import hashlib
import math

import torch
from torch import nn

from .config import Config
from .model import TinyBroca
from .neural_vocoder import NeuralDecoder
from .text import frontend_fingerprint

NEURAL_CHECKPOINT_FORMAT = 5
FEATURE_KIND = "vocos-htk-amplitude100"
FILTERBANK_SHA256 = "0c5a2da8929b314bc7e8459a8dd3eeace290e0fc0076649b540a6b4b77ad73f4"


@dataclass(frozen=True)
class NativeConfig(Config):
    n_mels: int = 100
    acoustic_layers: int = 1
    feature_kind: str = FEATURE_KIND
    decoder_width: int = 512
    decoder_inner: int = 128
    decoder_layers: int = 8

    def __post_init__(self):
        super().__post_init__()
        if (self.sample_rate, self.hop, self.n_fft, self.n_mels) != (24000, 256, 1024, 100):
            raise ValueError("native decoder requires24kHz/1024FFT/256hop/100mel")
        if self.feature_kind != FEATURE_KIND or self.pitch_reference_hz != 200:
            raise ValueError("unsupported native acoustic representation")
        if min(self.decoder_width, self.decoder_inner, self.decoder_layers) < 1:
            raise ValueError("decoder dimensions must be positive")

    @property
    def acoustic_config(self):
        return {"feature_kind": FEATURE_KIND, "feature_version": 1,
                "sample_rate": 24000, "n_fft": 1024, "hop": 256, "n_mels": 100,
                "mel_scale": "htk", "power": 1, "center": True,
                "padding": "reflect", "log_floor": 1e-7,
                "filterbank_sha256": FILTERBANK_SHA256}

    @property
    def legacy_feature_fingerprint(self):
        raise ValueError("native mel targets are separate from legacy acoustic features")


def harmonic_ripple(log_f0, voiced, filters):
    f0 = (200 * log_f0.exp()).clamp(50, 600)[..., None]
    frequency = torch.arange(513, device=f0.device, dtype=f0.dtype) * 24000 / 1024
    nearest = (frequency / f0).round().clamp_min(1)
    comb = torch.full_like(frequency + f0, .02)
    for offset in (-2, -1, 0, 1, 2):
        k = nearest + offset
        distance = frequency - k * f0
        comb = comb + torch.exp(-.5 * (distance / (.85 * 24000 / 1024)).square()) * (k >= 1)
    ripple = ((comb @ filters).clamp_min(1e-6) / filters.sum(0).clamp_min(1e-6)).log()
    return (ripple - ripple.mean(-1, keepdim=True)) * voiced[..., None]


class NativeTinyBroca(TinyBroca):
    def __init__(self, config, filters):
        if not isinstance(config, NativeConfig):
            raise ValueError("native synthesis requires NativeConfig")
        if filters.shape != (513, 100) or not torch.isfinite(filters).all():
            raise ValueError("expected native filterbank[513,100]")
        digest = hashlib.sha256(filters.detach().cpu().numpy().tobytes()).hexdigest()
        if digest != FILTERBANK_SHA256:
            raise ValueError("filterbank differs from the pinned native representation")
        super().__init__(config)
        self.vocoder = NeuralDecoder(config.decoder_width, config.decoder_inner, config.decoder_layers)
        self.native_mel = nn.Linear(config.channels, 100)
        self.register_buffer("harmonic_filters", filters.detach().clone())
        self.voiced_vowels = False
        self.unvoiced_noise = False

    def load_native_weights(self, weights):
        self.load_state_dict(weights, strict=True)
        self.vocoder.load_decoder_state({k.removeprefix("vocoder."): v
                                        for k, v in weights.items() if k.startswith("vocoder.")})

    def conditioned_mel(self, acoustic, condition):
        raw = self.native_mel(acoustic) * self.config.mel_scale + self.config.mel_mean
        return (raw + .5 * harmonic_ripple(condition[..., 0], condition[..., 1],
                                         self.harmonic_filters)).clamp_min(math.log(1e-7))

    @torch.inference_mode()
    def synthesize(self, tokens, stress, lengths, speakers, speed=1., pitch_shift=0.,
                   seed=0, pitch_range=1., pitch_jitter=0., voiced_vowels=False,
                   unvoiced_noise=False):
        # Seed is accepted by the common interface; this decoder is deterministic.
        if not math.isfinite(speed) or not .25 <= speed <= 4 or not math.isfinite(pitch_shift) or not 0 <= pitch_range <= 3:
            raise ValueError("invalid speed, pitch_shift or pitch_range")
        if pitch_jitter or voiced_vowels or unvoiced_noise:
            raise ValueError("source-filter excitation/voicing overrides are unsupported for native synthesis")
        hidden, token_mask = self.encode(tokens, stress, lengths, speakers)
        durations = self.predict_durations(hidden, token_mask, tokens, speed)
        frames, frame_mask, frame_lengths = self.expand(hidden, durations, token_mask, speakers)
        prosody_hidden, prosody = self.predict_prosody(frames, frame_mask)
        prosody = self.widen_pitch(prosody, frame_mask, pitch_range)
        prosody = torch.cat((prosody[..., :1] + pitch_shift, prosody[..., 1:]), -1)
        condition = self.hard_prosody(prosody)
        mel = self.conditioned_mel(self.decode(prosody_hidden, condition, frame_mask), condition)
        # Decode each row at its own length: padded mel must not enter the
        # noncausal waveform decoder and change another row's boundary audio.
        waves = []
        for row, size in enumerate(frame_lengths.tolist()):
            native = mel[row:row+1, :size]
            native = torch.cat((native, native[:, -1:]), 1).transpose(1, 2)
            waves.append(self.vocoder(native)[0])
        audio = nn.utils.rnn.pad_sequence(waves, batch_first=True)
        return audio, frame_lengths * self.config.hop, {"durations": durations,
                "prosody": prosody, "frame_mask": frame_mask}


def load_native_state(state, device="cpu", check_frontend=True):
    if state.get("format_version") != NEURAL_CHECKPOINT_FORMAT or state.get("architecture") != "native-harmonic-neural":
        raise ValueError("unsupported native checkpoint format/architecture")
    if check_frontend and state["frontend"]["fingerprint"] != frontend_fingerprint():
        raise ValueError("checkpoint was trained with a different phoneme inventory/front end")
    synthesis = state.get("synthesis", {})
    if (synthesis.get("voiced_vowels") or synthesis.get("unvoiced_noise")
            or synthesis.get("voiced_noise_band") or synthesis.get("pulse_dispersion", 0)):
        raise ValueError("native checkpoints cannot use source-filter synthesis settings")
    if synthesis.get("native_prior_strength", .5) != .5 or synthesis.get("native_log_floor", 1e-7) != 1e-7:
        raise ValueError("native synthesis settings differ from this checkpoint architecture")
    model = NativeTinyBroca(NativeConfig.from_dict(state["config"]), state["model"]["harmonic_filters"])
    model.load_native_weights(state["model"])
    return model.to(device).eval()


class NativeExportable(nn.Module):
    """Single-utterance portable graph with the existing six public inputs."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens, stress, voice, speed, pitch_shift, pitch_range):
        m = self.model
        mask = torch.ones_like(tokens, dtype=torch.bool)
        hidden = m.encoder(m.tokens(tokens) + m.stress(stress) + m.voices(voice)[:, None], mask)
        output = m.duration(hidden, mask)
        frames = torch.round((output[..., 0].clamp(0, math.log1p(400)).exp() - 1) / speed).long().clamp_min(1)
        present = m.phone_tokens[tokens] | (output[..., 1] > 0)
        durations = torch.where(present, frames, torch.zeros_like(frames))
        ends = durations.cumsum(1)
        frame = torch.arange(ends[0, -1], device=tokens.device)[None]
        index = (ends[:, None, :] <= frame[:, :, None]).sum(-1)
        owned = durations.gather(1, index).clamp_min(1)
        offset = frame - (ends.gather(1, index) - durations.gather(1, index))
        relative = (offset.to(hidden.dtype) + .5) / owned
        position = torch.stack((relative, 1-relative, torch.log1p(owned.to(hidden.dtype)) / 4), -1)
        expanded = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1]))
        expanded = expanded + m.frame_position(position) + m.frame_voices(voice)[:, None]
        frame_mask = torch.ones_like(frame, dtype=torch.bool)
        prosody_hidden, prosody = m.predict_prosody(expanded, frame_mask)
        voiced = (prosody[..., 1] > 0).to(prosody.dtype)
        mean = (prosody[..., 0] * voiced).sum(1, keepdim=True) / voiced.sum(1, keepdim=True).clamp_min(1)
        widened = mean + (prosody[..., 0] - mean) * pitch_range
        pitch = torch.where(pitch_range == 1, prosody[..., 0], widened) + pitch_shift
        prosody = torch.cat((pitch[..., None], prosody[..., 1:]), -1)
        condition = m.hard_prosody(prosody)
        mel = m.conditioned_mel(m.decode(prosody_hidden, condition, frame_mask), condition)
        native = torch.cat((mel, mel[:, -1:]), 1).transpose(1, 2)
        return m.vocoder(native), durations
