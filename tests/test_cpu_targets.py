from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from helpers import small_config, write_annotations
from tiny_voca.audio import OpusFallbackCache
from tiny_voca.compact import load_prosody
from tiny_voca.data import (AnnotatedDataset, PreparedClipCache, VOWEL_IDS,
                            compact_targets, continuous_pitch)
from tiny_voca.resident_opus import PCMView
from tiny_voca.train import prepared_opus_stream


class TargetTests(TestCase):
    def test_compact_targets_match_torch(self):
        config = small_config()
        vowel = next(iter(VOWEL_IDS))
        generator = torch.Generator().manual_seed(7)
        for size in (1, 2, 3, 7, 40, 840, 3000):
            row = {"tokens": [vowel, 1], "durations": [size // 2, size - size // 2]}
            for probability in (0, 0.1, 0.7, 1):
                raw = torch.randn(size, 3, generator=generator).half().float()
                raw[:, 1] = torch.rand(size, generator=generator) < probability
                pitch, mask = continuous_pitch(raw[:, 0], raw[:, 1])
                for force in (False, True):
                    expected = raw.clone()
                    expected[:, 0] = pitch
                    if force:
                        expected[:size // 2, 1] = 1
                    expected[:, 2] = (raw[:, 2] - config.energy_mean) / config.energy_scale
                    result, trusted = compact_targets(raw.clone(), row, config, force)
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)
                    torch.testing.assert_close(trusted, mask, rtol=0, atol=0)

    def test_target_hits_use_fresh_audio_and_never_own_the_group(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = small_config()

            def compact(row):
                row.update(path=row["id"] + ".npy", audio_path=str(root / (row["id"] + ".ogg")))
                np.save(root / "features" / row["path"], np.zeros((row["frames"], 3), dtype=np.float16))

            manifest = write_annotations(root, config, "train", count=1, edit=compact)
            data = AnnotatedDataset(manifest, config, cache=False, fused_opus_resample=True)
            samples = data.lengths[0] * config.hop * 2
            clips = iter([PCMView(object(), 23, samples), np.ones((samples, 1), dtype=np.int16),
                          PCMView(object(), 11, samples), PCMView(object(), 3, samples + 1)])

            def decode(device, requests, *args):
                for dest, path in requests:
                    dest[path] = next(clips)
                    yield

            cache = PreparedClipCache(data, 1 << 20, targets_only=True)
            fallback = OpusFallbackCache(data.root, config)
            with ThreadPoolExecutor(2) as workers, patch("tiny_voca.audio.stream_opus", decode), \
                    patch("tiny_voca.compact.load_prosody", wraps=load_prosody) as load:
                def batch(pool=workers):
                    stream = prepared_opus_stream(data, lambda: ([0, 0], 5), 1, pool, cache, 0, fallback, 1024, 1)
                    (items, state), = list(stream)
                    self.assertEqual(state, 5)
                    self.assertIs(items[0], items[1])
                    return items[0]

                first = batch()
                self.assertEqual(first["pcm48"].start, 23)
                self.assertNotIn("pcm48", cache.lookup(0))
                self.assertEqual(cache.stats()["target_cache_hit_fraction"], 0.5)
                self.assertEqual(cache.stats()["clip_cache_hit_fraction"], 0)
                self.assertTrue(torch.is_tensor(batch(None)["pcm48"]))
                self.assertEqual(batch()["pcm48"].start, 11)
                with self.assertRaisesRegex(ValueError, "source audio length changed"):
                    batch()
                self.assertEqual(load.call_count, 1)
