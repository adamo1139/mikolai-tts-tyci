from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from tiny_voca.audio import convert_wave
from tiny_voca.compact import load_features
from tiny_voca.config import Config
from tiny_voca.data import finish_batch, pad_batch
from helpers import sample


class FusedResampleTest(unittest.TestCase):
    def setUp(self):
        self.config = Config()
        rng = np.random.default_rng(42)
        self.items, self.reference = [], []
        for length in (1, 2, 513, 1024, 2463):
            pcm = rng.integers(-32768, 32768, length, dtype=np.int16)
            pcm[0] = -32768
            frames = (length + 511) // 512
            item = sample(self.config, durations=(frames,))
            item["tokens"] = item["tokens"][:1]
            item["stress"] = item["stress"][:1]
            item.pop("mel")
            wave = convert_wave(pcm.astype(np.float32) / 32768, 48000, self.config)
            item["wave"] = torch.nn.functional.pad(torch.from_numpy(wave), (0, frames * 256 - len(wave)))
            item["mel_config"] = self.config
            self.reference.append(item)
            raw_item = dict(item, pcm48=torch.from_numpy(pcm))
            del raw_item["wave"]
            self.items.append(raw_item)

    def test_compact_clip_length_and_stereo_fallback(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "prosody.npy"
            np.save(path, np.zeros((2, 3), dtype=np.float16))
            row = {"frames": 2, "audio_path": "clip.ogg"}
            mono = np.ones((513, 1), dtype=np.int16)
            raw = load_features(path, row, self.config, mono, defer_resample=True)
            self.assertEqual(raw["pcm48"].numel(), 513)
            mono.fill(0)
            self.assertTrue(raw["pcm48"].all())  # group storage is independent
            stereo = np.repeat(mono, 2, axis=1)
            stored = load_features(path, row, self.config, stereo, defer_resample=True)
            self.assertEqual(stored["wave"].numel(), 512)
            with self.assertRaisesRegex(ValueError, "source audio length changed"):
                load_features(path, row, self.config, mono[:512], defer_resample=True)

    def test_mixed_fallback_batch(self):
        mixed = self.items[:-1] + self.reference[-1:]
        actual, _ = pad_batch(mixed)
        expected, _ = pad_batch(self.reference)
        torch.testing.assert_close(actual["wave"], expected["wave"], rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires NVIDIA GPU")
    def test_fused_wave_and_mel(self):
        actual = finish_batch(pad_batch(self.items), "cuda")
        expected = finish_batch(pad_batch(self.reference), "cuda")
        torch.testing.assert_close(actual["wave"], expected["wave"], rtol=0, atol=5e-7)
        torch.testing.assert_close(actual["mel"], expected["mel"], rtol=1e-5, atol=2e-5)
