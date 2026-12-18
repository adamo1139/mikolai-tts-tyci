import argparse
import json
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from helpers import small_config, write_annotations
from tiny_voca import train
from tiny_voca.losses import Discriminators


class ScheduleTests(unittest.TestCase):
    def test_precomputed_crop_bound_preserves_draws(self):
        wave = torch.arange(64).view(2, 32)
        lengths = torch.tensor([29, 17])
        for size in (12, 24):
            state = torch.get_rng_state()
            expected = train.crops(wave, -wave, lengths, size, 2)
            torch.set_rng_state(state)
            with patch.object(torch.Tensor, "min", side_effect=AssertionError("unexpected device reduction")):
                actual = train.crops(wave, -wave, lengths, size, 2, shortest=17)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_completed_step_boundaries(self):
        phases = train.parse_gan_schedule("400000:0.1,410000:0.5,420000:1,430000:2,450000:5")
        recipe = dict(gan_start=400000, gan_ratio=0.1, gan_schedule=phases)
        for start, end, ratio in [(0, 400000, None), (400000, 410000, 0.1), (410000, 420000, 0.5),
                                  (420000, 430000, 1), (430000, 450000, 2), (450000, 500000, 5)]:
            for i in (start, end - 1):
                self.assertEqual(train.gan_ratio_at(recipe, i), ratio)
        old = dict(gan_start=8000, gan_ratio=0.7, gan_change_step=60000, gan_late_ratio=6)
        self.assertEqual(train.gan_ratio_at(old, 59999), 0.7)
        self.assertEqual(train.gan_ratio_at(old, 60000), 6)

    def test_invalid_schedules(self):
        for spec in ("", "1:0.2,", "-1:2", "1:1,1:2", "9:2,5:4", "1:-1", "2:nan", "0:inf", "1.5:1"):
            with self.subTest(spec=spec), self.assertRaises(argparse.ArgumentTypeError):
                train.parse_gan_schedule(spec)

    def test_real_updates_and_resume(self):
        c = small_config()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(c.to_dict()))
            argv = ["train", "--train", str(write_annotations(root, c, "train")),
                    "--validation", str(write_annotations(root, c, "validation")),
                    "--config", str(root / "config.json"), "--device", "cpu", "--save-every", "1",
                    "--batch-frames", "200", "--max-batch", "2", "--crop-samples", "2048", "--crops", "1"]

            def run(name, steps, *options, resume=False):
                out = root / name
                last = out / "last.pt"
                args = argv + ["--output", str(out), "--steps", str(steps), *options]
                if resume:
                    args += ["--resume", str(last)]
                with patch.object(sys, "argv", args), patch.object(
                    train, "Discriminators", lambda **kw: Discriminators(periods=(2,), resolutions=(), **kw)
                ):
                    train.main()
                return torch.load(last, weights_only=True)

            schedule = ["--gan-schedule", "2:0.1,3:0.5,4:1,5:2,7:5"]
            run("early", 1, "--no-gan")
            result = run("early", 8, *schedule, resume=True)
            rows = [json.loads(row) for row in (root / "early/metrics.jsonl").read_text().splitlines()]
            self.assertEqual([round(row.get("gan_ratio", -1), 2) for row in rows],
                             [-1, -1, 0.1, 0.5, 1, 2, 2, 5])
            self.assertEqual(result["recipe"]["gan_ramp"], 1)
            self.assertTrue(result["critic_optimizer"]["state"])
            self.assertTrue((root / "early/step-00000002.pt").is_file())

            run("boundary", 2, "--no-gan")
            with self.assertRaisesRegex(ValueError, "already reached"):
                run("boundary", 4, "--gan-schedule", "1:1", resume=True)
            with self.assertRaisesRegex(ValueError, "recipe or dataset mismatch"):
                run("boundary", 4, *schedule, "--learning-rate", "0.1", resume=True)
            run("boundary", 5, *schedule, "--loader-workers", "1", "--prefetch-collate", resume=True)
            with self.assertRaisesRegex(ValueError, "recipe or dataset mismatch"):
                run("boundary", 8, "--gan-schedule", "2:2", resume=True)
            continued = run("boundary", 8, *schedule, resume=True)
            for key in ("system", "optimizer", "critics", "critic_optimizer", "sampler", "torch_rng"):
                torch.testing.assert_close(result[key], continued[key], rtol=0, atol=0)

            # Changing how chunks execute must keep the original training recipe.
            eager = run("boundary", 9, *schedule, "--critic-eager-crops", "1", resume=True)
            self.assertEqual(eager["recipe"], continued["recipe"])
            self.assertEqual(eager["step"], 9)
            row = json.loads((root / "boundary/metrics.jsonl").read_text().splitlines()[-1])
            self.assertEqual(row["critic_graph_replay_fraction"], 0)
            self.assertEqual(row["gan_ratio"], 5)

            # A previously cancelled phase may have preserved critic weights.
            original = run("saved", 1, "--gan-start", "10")
            run("saved", 2, "--no-gan", resume=True)
            before = run("saved", 3, "--gan-schedule", "3:1", resume=True)
            for key in ("critics", "critic_optimizer"):
                torch.testing.assert_close(before[key], original[key], rtol=0, atol=0)
