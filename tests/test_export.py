import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tiny_broca.config import Config
from tiny_broca.export import Exportable, export
from tiny_broca.model import TinyBroca
from tiny_broca.text import PHONE_IDS


def small_model():
    torch.manual_seed(0)
    model = TinyBroca(Config()).eval()
    # A fresh model predicts arbitrary durations; pin them to a few frames per token.
    torch.nn.init.zeros_(model.duration.out.weight)
    model.duration.out.bias.data[:] = torch.tensor([1.5, 1.0])
    torch.nn.init.normal_(model.vocoder.harmonic.weight, std=0.05)
    torch.nn.init.normal_(model.vocoder.noise.weight, std=0.05)
    return model


def utterance(length=12):
    phones = sorted(PHONE_IDS)
    tokens = torch.tensor([[phones[(7 * i) % len(phones)] for i in range(length)]])
    return tokens, (torch.arange(length)[None] % 3)


class ExportTest(unittest.TestCase):
    def test_rewrite_matches_synthesize(self):
        model = small_model()
        tokens, stress = utterance()
        for voice, switched, mixed in ((0, False, False), (1, False, False), (0, True, False), (1, True, False), (0, True, True), (1, True, True)):
            # switched: noise instead of pulses in unvoiced frames (v1 checkpoints);
            # mixed: dispersed pulses below the crossover and noise above (v1.2)
            model.unvoiced_noise = switched
            model.vocoder.mix_excitation((3500, 5000) if mixed else None, 0.0015)
            reference, lengths, details = model.synthesize(tokens, stress, torch.tensor([tokens.shape[1]]), torch.tensor([voice]),
                                                           speed=1.25, pitch_shift=0.1, pitch_range=1.3, unvoiced_noise=switched)
            stream = torch.Generator().manual_seed(0)       # the streams synthesize draws for seed 0
            noises = [torch.randn(int(lengths[0]), generator=stream)[None] for _ in range(1 + mixed)]
            one = lambda value: torch.tensor([value])
            with torch.no_grad():
                audio, durations = Exportable(model, external_noise=True)(tokens, stress, torch.tensor([voice]), one(1.25), one(0.1), one(1.3), *noises)
            self.assertTrue(torch.equal(durations, details["durations"]))
            self.assertEqual(audio.shape, reference.shape)
            # A relative tolerance: a random (untrained) model can overflow the
            # harmonic ceiling (exp is clamped at 6), so an absolute bound tied
            # to the peak amplitude is alphabet-lottery flaky.
            self.assertLess(float((audio - reference).abs().max()), 2e-2 * float(reference.abs().max()))

    def test_onnx_runs_at_other_lengths(self):
        try:
            import onnxruntime as ort
        except ImportError:
            self.skipTest("onnxruntime is not installed")
        model = small_model()
        with tempfile.TemporaryDirectory() as directory:
            for mixed in (False, True):
                model.vocoder.mix_excitation((3500, 5000) if mixed else None, 0.0015)
                path = export(model, Path(directory) / f"model-{mixed}.onnx", external_noise=True)
                session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
                streams = ("noise", "voiced_noise") if mixed else ("noise",)
                self.assertEqual([i.name for i in session.get_inputs()][-len(streams):], list(streams))
                for length in (5, 40):
                    tokens, stress = utterance(length)
                    reference, lengths, _ = model.synthesize(tokens, stress, torch.tensor([length]), torch.tensor([1]))
                    one = lambda value: np.array([value], dtype=np.float32)
                    feed = {"tokens": tokens.numpy(), "stress": stress.numpy(), "voice": np.array([1]),
                            "speed": one(1.0), "pitch_shift": one(0.0), "pitch_range": one(1.0)}
                    stream = torch.Generator().manual_seed(0)
                    for name in streams:
                        noise = np.zeros((1, model.config.hop * model.config.max_frames), dtype=np.float32)
                        noise[0, :int(lengths[0])] = torch.randn(int(lengths[0]), generator=stream).numpy()
                        feed[name] = noise
                    audio, _ = session.run(None, feed)
                    self.assertEqual(audio.shape, tuple(reference.shape))
                    self.assertLess(float(np.abs(audio - reference.numpy()).max()), 2e-2 * float(reference.abs().max()))


if __name__ == "__main__":
    unittest.main()
