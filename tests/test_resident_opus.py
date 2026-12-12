from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
import gc
import importlib.util
import numpy as np
import torch

from helpers import sample, small_config, write_annotations
from tiny_voca.audio import OpusFallbackCache, stream_opus
from tiny_voca.data import AnnotatedDataset, pad_batch, finish_batch, PreparedClipCache
from tiny_voca.train import prepared_opus_stream
from tiny_voca.resident_opus import ResidentQueue, GroupReader, PCMView


@skipUnless(torch.cuda.is_available() and importlib.util.find_spec("cupy"), "requires CUDA and CuPy")
class DeviceDecodeTest(TestCase):
    def test_batch_across_groups_and_host_fallback(self):
        import cupy
        config = small_config()
        paths = [Path(f"clip-{i}.ogg") for i in range(3)]
        pcm = np.random.default_rng(42).integers(-32000, 32001, 2048, dtype=np.int16)
        def decode(paths, *, output, **kwargs):
            self.assertEqual(output, "cupy")
            # Two real CuPy allocations created on the nonblocking decode stream.
            first, second, third = paths
            group = cupy.asarray(pcm)
            yield first, group[13:526].reshape(-1, 1)
            yield second, group[600:1112].reshape(-1, 1)
            yield third, cupy.asarray(pcm)[19:596].reshape(-1, 1)

        def item(key, audio, n):
            x = sample(config, durations=(n,))
            x["tokens"], x["stress"] = x["tokens"][:1], x["stress"][:1]
            del x["wave"], x["mel"]
            x.update(mel_config=config)
            x[key] = audio
            return x

        found = {}
        def read():
            with closing(stream_opus(0, ((found, p) for p in paths), None, None, 1024, 4, pool)) as decoder:
                list(decoder)

        pool = ResidentQueue(1 << 20)
        with patch("opus_gpu.decode_many", side_effect=decode), ThreadPoolExecutor(1) as decoder:
            decoder.submit(read).result()
        a, b, c = (found[p] for p in paths)
        self.assertIs(a.group, b.group)
        self.assertIsNot(b.group, c.group)
        self.assertEqual((a.start, a.length, b.start, b.length), (13, 513, 600, 512))
        cache = PreparedClipCache(None, 1 << 20)
        x = item("pcm48", a, 2)
        cache.store(3, x)
        self.assertIsNone(cache.lookup(3))
        host = item("wave", torch.zeros(256), 1)
        raw = torch.from_numpy(pcm[2:896].copy())
        items = [item("pcm48", c, 2), x, host, item("pcm48", b, 1), item("pcm48", raw, 2), x]
        ref = list(items)
        for i, samples in ((0, pcm[19:596]), (1, pcm[13:526]), (3, pcm[600:1112]), (5, pcm[13:526])):
            ref[i] = dict(ref[i], pcm48=torch.from_numpy(samples.copy()))
        try:
            actual = finish_batch(pad_batch(items), "cuda")
            expected = finish_batch(pad_batch(ref), "cuda")
            torch.testing.assert_close(actual["wave"], expected["wave"], atol=5e-7, rtol=0)
            torch.testing.assert_close(actual["mel"], expected["mel"], atol=2e-5, rtol=1e-5)
        finally:
            pool.close()

    def test_training_iterator_with_compact_manifest(self):
        import cupy
        config = small_config()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            def compact(row):
                row.update(path=row["id"] + ".npy", audio_path=str(root / (row["id"] + ".ogg")))
                np.save(root / "features" / row["path"], np.zeros((row["frames"], 3), dtype=np.float16))
            manifest = write_annotations(root, config, "train", count=4, edit=compact)
            train = AnnotatedDataset(manifest, config, cache=False, fused_opus_resample=True, cuda_prosody=True)
            sizes = {Path(row["audio_path"]): row["frames"] * 2 * config.hop for row in train.rows}

            def decode(paths, **kwargs):
                paths = list(paths)
                storage = cupy.ones(sum(sizes[p] for p in paths), dtype=cupy.int16)
                pos = 0
                for path in paths:
                    end = pos + sizes[path]
                    yield path, storage[pos:end, None]
                    pos = end

            fallback = OpusFallbackCache(train.root, config)
            resident = ResidentQueue(1 << 20)
            samples = iter([([2, 0], 1), ([0, 3], 2), ([1], 3)])
            try:
                with patch("opus_gpu.decode_many", side_effect=decode), ThreadPoolExecutor(2) as workers, ThreadPoolExecutor(1) as decoder:
                    batches = prepared_opus_stream(train, samples.__next__, 3, workers, None, 0, fallback, 1024, 1, resident)
                    try:
                        for wanted in (1, 2, 3):
                            items, state = decoder.submit(next, batches).result()
                            self.assertEqual(state, wanted)
                            self.assertTrue(all(isinstance(x["pcm48"], PCMView) for x in items))
                            batch = finish_batch(pad_batch(items), "cuda")
                            self.assertTrue(batch["mel"].isfinite().all())
                            self.assertEqual(batch["prosody"].dtype, torch.float32)
                            self.assertEqual(batch["pitch_trusted"].count_nonzero().item(), 0)
                    finally:
                        decoder.submit(batches.close).result()
                self.assertEqual(resident.spilled_clips, 0)
            finally:
                resident.close()

    def test_spilled_launch_can_return_to_device_between_chunks(self):
        import cupy
        with cupy.cuda.Stream(non_blocking=True):
            first = cupy.arange(2048, dtype=cupy.int16)
            second = cupy.arange(2048, dtype=cupy.int16)
            pool = ResidentQueue(first.data.mem.size)
            reader = GroupReader(pool)
            reader.host_chunk_bytes = 128
            hold = reader.take(first[:32, None])
            self.assertIsInstance(hold, PCMView)
            spilled = reader.take(second[10:20, None])
            np.testing.assert_array_equal(spilled.ravel(), np.arange(10, 20))
            del hold
            view = reader.take(second[100:120, None])
            self.assertIsInstance(view, PCMView)
            self.assertEqual((view.start, view.length), (100, 20))
            self.assertLessEqual(pool.peak_bytes, pool.budget)
            self.assertEqual((pool.resident_clips, pool.spilled_clips), (2, 1))
            pool.close()

    def test_byte_budget_spill_and_reuse(self):
        import cupy
        with cupy.cuda.Stream(non_blocking=True):
            group = cupy.arange(2048, dtype=cupy.int16)
            pool = ResidentQueue(group.data.mem.size)
            reader = GroupReader(pool)
            hold = reader.take(group[:10, None])
            self.assertIsInstance(hold, PCMView)
            spill = reader.take((group + 5)[1:12, None])
            np.testing.assert_array_equal(spill.ravel(), np.arange(6, 17))
            self.assertEqual(pool.spilled_clips, 1)
            del hold
            gc.collect()
            self.assertIsInstance(reader.take(group[10:20, None]), PCMView)
            self.assertLessEqual(pool.peak_bytes, pool.budget)
            pool.close()
