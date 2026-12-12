from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np
import torch

from helpers import small_config, write_annotations
from tiny_voca.compact import _compact_raw
from tiny_voca.config import Config
from tiny_voca.data import AnnotatedDataset, compact_targets, pad_batch


class CompactInputTests(TestCase):
    def test_header_and_fallback(self):
        with TemporaryDirectory() as directory:
            p = Path(directory) / "features.npy"
            a = np.arange(60, dtype=np.float16).reshape(20, 3)
            np.save(p, a)
            torch.testing.assert_close(_compact_raw(p, 20), torch.from_numpy(a))
            with p.open("r+b") as f:
                f.truncate(p.stat().st_size - 1)
            with self.assertRaisesRegex(ValueError, "truncated"):
                _compact_raw(p, 20)
            for other in (np.asfortranarray(a), a.astype(np.float32), a.reshape(3, 20)):
                np.save(p, other)
                torch.testing.assert_close(_compact_raw(p, 20), torch.from_numpy(other).float())

    def test_raw_padding_preserves_precision_and_rejects_nan(self):
        with TemporaryDirectory() as directory:
            config = small_config()
            root = Path(directory)

            def compact(row):
                row.update(path=row["id"] + ".npy", audio_path="test.ogg")
                np.save(root / "features" / row["path"], np.zeros((row["frames"], 3), dtype=np.float16))

            path = write_annotations(root, config, "train", count=1, edit=compact)
            data = AnnotatedDataset(path, config, cache=False, fused_opus_resample=True, cuda_prosody=True)
            pcm = np.zeros(data.lengths[0] * 2 * config.hop, dtype=np.int16)
            item = data.prepare_item(0, pcm)
            self.assertNotIn("pitch_trusted", item)
            self.assertEqual(item["prosody"].dtype, torch.float16)
            f = root / "features" / data.rows[0]["path"]
            raw = np.full((data.lengths[0], 3), 0.123456, dtype=np.float32)
            np.save(f, raw)
            batch, _ = pad_batch([item, data.prepare_item(0, pcm)])
            torch.testing.assert_close(batch["prosody"][1], torch.from_numpy(raw), atol=0, rtol=0)
            raw[0, 0] = np.nan
            np.save(f, raw.astype(np.float16))
            with self.assertRaisesRegex(ValueError, "non-finite"):
                data.prepare_item(0, pcm)


@skipUnless(torch.cuda.is_available(), "requires CUDA")
class CudaProsodyTests(TestCase):
    def test_voicing_masks_median_interpolation_and_padding(self):
        from tiny_voca.prosody_cuda import cuda_targets
        rng = torch.Generator().manual_seed(134)
        config = Config()
        for width in (1, 23, 840, 3000):
            lengths = [width, 1, min(2, width), width, width, max(1, width - 7)]
            raw = torch.zeros(len(lengths), width, 3, dtype=torch.float16)
            tokens = [1, 48, 2, 55, 1]
            rows = []
            for i, size in enumerate(lengths):
                raw[i, :size] = torch.randn(size, 3, generator=rng)
                raw[i, :size, 1] = torch.rand(size, generator=rng) < 0.6
                rows.append([0, size // 3, 0, size - size // 3, 0])
            raw[0, :, 1] = 0
            raw[1:4, :, 1] = 1
            if width >= 2:
                raw[1, 1:, 1] = 0
                raw[2, 2:, 1] = 0
            batch = {"prosody": raw.cuda(), "tokens": torch.tensor([tokens] * len(lengths), device="cuda"),
                     "frame_lengths": torch.tensor(lengths, device="cuda"), "durations": torch.tensor(rows, device="cuda")}
            for force in (False, True):
                expected = torch.zeros_like(raw, dtype=torch.float32)
                mask = torch.zeros_like(expected[:, :, 0])
                for i, size in enumerate(lengths):
                    row = {"tokens": tokens, "durations": rows[i]}
                    expected[i, :size], mask[i, :size] = compact_targets(raw[i, :size].float(), row, config, force)
                targets, trusted = cuda_targets(batch, config, force)
                torch.testing.assert_close(targets.cpu(), expected, rtol=0, atol=0)
                torch.testing.assert_close(trusted.cpu(), mask, rtol=0, atol=0)
