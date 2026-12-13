from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tiny_voca.train import prepared_opus_stream


class StreamingDecodeTest(unittest.TestCase):
    def test_release_consumed_views_and_reuse_duplicate_index_and_path(self):
        import weakref

        class View:
            pass

        files = [Path(name) for name in ("once.ogg", "shared.ogg", "shared.ogg", "last.ogg")]
        train = SimpleNamespace(rows=[{"path": "clip.npy", "audio_path": str(p)} for p in files],
                                prepare_item=lambda i, pcm, *, row: pcm)
        cache = SimpleNamespace(connect=lambda: SimpleNamespace(close=lambda: None), lookup=lambda db, paths: {})
        source = iter([([0, 1, 0], 1), ([1, 2], 2), ([3], 3)])
        views = []

        def decode(device, requests, *args):
            for dest, path in requests:
                dest[path] = View()
                views.append(weakref.ref(dest[path]))
                yield

        with patch("tiny_voca.audio.stream_opus", decode):
            stream = prepared_opus_stream(train, source.__next__, 3, None, None, 0, cache, 16, 1)
            first, _ = next(stream)
            self.assertIs(first[0], first[2])
            del first
            second, _ = next(stream)
            self.assertIsNone(views[0]())
            self.assertIs(second[0], second[1])
            del second
            next(stream)
            self.assertIsNone(views[1]())
            self.assertEqual(len(views), 3)
            stream.close()

    def run_stream(self, bad=None, recovered=(), start=0, batch_size=8, total=31):
        calls = []
        groups = []

        def decode(paths, **kwargs):
            calls.append(kwargs)
            size = kwargs["batch_size"]
            group = list(islice(paths, size))
            while group:
                following = list(islice(paths, size))
                groups.append(len(group))
                if bad in group:
                    raise ValueError(f"{bad}: invalid Ogg page header")
                for path in group:
                    yield path, path
                group = following

        files = [Path(f"{i}.ogg") for i in range(total)]
        train = SimpleNamespace(rows=[{"path": "clip.npy", "audio_path": str(p)} for p in files],
                                prepare_item=lambda i, pcm, *, row: (i, pcm))
        cache = SimpleNamespace(connect=lambda: SimpleNamespace(close=lambda: None),
                                lookup=lambda db, paths: {p: p for p in paths if p in recovered}, recover=lambda db, path, error: path)
        batches = [[i, i] for i in range(start, len(files))]
        source = iter(zip(batches, range(start, len(files))))
        with ThreadPoolExecutor(2) as workers, patch.dict("sys.modules", {
            "cupy": SimpleNamespace(cuda=SimpleNamespace(Device=lambda d: nullcontext())),
            "opus_gpu": SimpleNamespace(decode_many=decode),
        }), patch("tiny_voca.audio._opus_stream", return_value=nullcontext()):
            results = list(prepared_opus_stream(train, source.__next__, len(batches), workers, None, 0, cache, batch_size, 4))
        self.assertEqual(results, [([(i, p), (i, p)], i) for i, p in enumerate(files) if i >= start])
        self.assertTrue(all(call == dict(backend="cuda", output="numpy", workers=4, batch_size=batch_size) for call in calls))
        return calls, groups

    def test_one_call_across_groups_and_final_tail(self):
        calls, groups = self.run_stream()
        self.assertEqual(len(calls), 1)
        self.assertEqual(groups, [8, 8, 8, 7])

    def test_invalid_ogg_retains_prefetched_paths_and_order(self):
        calls, _ = self.run_stream(Path("11.ogg"))
        self.assertEqual(len(calls), 2)

    def test_resume_from_consumed_state_with_fallback_cache(self):
        self.run_stream(start=7, recovered={Path(f"{i}.ogg") for i in range(7, 24)})

    def test_benchmark_batch_size_and_reader_count(self):
        calls, groups = self.run_stream(batch_size=1024, total=2067)
        self.assertEqual(len(calls), 1)
        self.assertEqual(groups, [1024, 1024, 19])

    def test_prefetch_continues_after_metrics_write(self):
        import json
        import sys
        import tempfile
        from threading import Event, get_ident, local
        from helpers import small_config, write_annotations
        from tiny_voca import train

        # Use CPU fixtures through the real Opus worker and SQLite lifecycle.
        # Only device selection is bypassed; predecoded fixtures need no GPU.
        run = train.train_run
        stream = train.prepared_opus_stream
        current = local()
        main_thread = get_ident()
        closed = []

        def bind(device):
            self.assertNotEqual(get_ident(), main_thread)
            current.device = device

        def check_device(*args):
            self.assertEqual(current.device, 3)
            try:
                yield from stream(*args)
            finally:
                closed.append(current.device)

        pad = train.pad_batch
        optimize = train.optimize_step
        fifth_padded = Event()
        padded_count = 0

        def watch_padding(items):
            nonlocal padded_count
            result = pad(items)
            padded_count += 1
            if padded_count == 5:
                fifth_padded.set()
            return result

        def check_lookahead(*args, **kwargs):
            # With step 1 consumed, the worker can already pad steps 2–5.
            if args[5] == 0:
                self.assertTrue(fifth_padded.wait(timeout=5))
                self.assertEqual(padded_count, 5)
            return optimize(*args, **kwargs)

        def cpu_run(args, world, rank, resources):
            args.opus_cuda = True
            return run(args, world, rank, resources)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = small_config()
            (root / "config.json").write_text(json.dumps(config.to_dict()))
            argv = ["train", "--device", "cpu", "--config", str(root / "config.json"),
                    "--output", str(root / "out"), "--no-cache", "--prefetch-collate",
                    "--loader-workers", "1", "--prefetch-batches", "6", "--log-every", "1",
                    "--steps", "7", "--batch-frames", "200", "--max-batch", "2"]
            for split in ("train", "validation"):
                argv.extend(["--" + split, str(write_annotations(root, config, split))])
            with (patch.object(sys, "argv", argv), patch.object(train, "train_run", cpu_run),
                  patch.object(train, "pad_batch", watch_padding), patch.object(train, "optimize_step", check_lookahead),
                  patch.object(train, "prepared_opus_stream", check_device),
                  patch("torch.cuda.current_device", return_value=3), patch("torch.cuda.set_device", bind)):
                train.main()
            self.assertEqual(closed, [3])
            reports = [json.loads(r) for r in (root / "out/metrics.jsonl").read_text().splitlines()]
            self.assertEqual([r["step"] for r in reports], list(range(1, 8)))
            self.assertEqual(padded_count, 7)
            self.assertTrue(all(r["cpu_seconds_per_1000_audio"] > 0 for r in reports))
            self.assertGreater(reports[0]["prefill_seconds"], 0)
            self.assertLessEqual(reports[0]["prefill_seconds"], reports[0]["elapsed_seconds"])
            self.assertTrue(all("prefill_seconds" not in r for r in reports[1:]))
            self.assertTrue(all(r["padded_batch_ready_fraction"] == 1 for r in reports[:5]))

    def test_prepare_preserves_order_on_invalid_ogg(self):
        from tiny_voca.audio import decode_opus

        files = [Path(name) for name in ("ok.ogg", "bad.ogg", "other.ogg", "ok.ogg")]

        def decode(paths, **kwargs):
            group = list(paths)
            if files[1] in group:
                raise ValueError(f"{files[1]}: invalid Ogg page header")
            yield from ((path, path.name) for path in group)

        with patch.dict("sys.modules", {
            "cupy": SimpleNamespace(cuda=SimpleNamespace(Device=lambda d: nullcontext())),
            "opus_gpu": SimpleNamespace(decode_many=decode),
        }), patch("tiny_voca.audio._opus_stream", return_value=nullcontext()):
            decoded = decode_opus(0, files, 1024)
        self.assertEqual(decoded, [(p, None if p == files[1] else p.name) for p in files])
