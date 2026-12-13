from pathlib import Path
import tempfile
import unittest

import torch

from helpers import small_config
from tiny_voca.config import CHECKPOINT_FORMAT
from tiny_voca.recover_inference import recover
from tiny_voca.infer import load_model
from tiny_voca.text import frontend_fingerprint
from tiny_voca.train import TrainingSystem, export_model


class RecoveryTest(unittest.TestCase):
    def test_exact_step_only_and_never_replaces_training_files(self):
        c = small_config()
        system = TrainingSystem(c)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            export_model(system.model, root / "inference.pt", 500000)
            (root / "last.pt").write_bytes(b"broken")
            state = dict(step=501000, system=system.state_dict(), config=c.to_dict(),
                         format_version=CHECKPOINT_FORMAT, frontend=frontend_fingerprint())
            torch.save(state, root / "last.pt.tmp")
            originals = {p: p.read_bytes() for p in root.iterdir()}
            path = recover(root, 501000)
            self.assertEqual(recover(root, 501000), path)
            torch.testing.assert_close(load_model(path).state_dict(), system.model.state_dict())
            for f, data in originals.items():
                self.assertEqual(data, f.read_bytes())
            with self.assertRaises(FileNotFoundError):
                recover(root, 502000)

    def test_inference_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            export_model(TrainingSystem(small_config()).model, root / "inference.pt", 501000)
            self.assertTrue(recover(root, 501000).exists())
